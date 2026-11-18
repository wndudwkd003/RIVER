import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from river.common import load_torch, save_torch, seed_everything
from river.data import collate_clip
from river.evidence import evidence_step, residual_step, rich_rows
from river.fusion import shared_source_split
from river.metrics import evaluate_rows
from river.models import AdaptiveGate, PredicateRanker, RelationEvidenceHead, RichResidual, adaptive_features, ranking_loss
from river.qwen import class_logits, predicate_spans, user_text
from river.sampling import PredicateRankingBatchSampler
from river.training import fit, import_weights


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config():
    return SimpleNamespace(aitr_dim=8,aitr_ffn_dim=16,aitr_heads=[1,2],aitr_dropout=0.,
                           relation_dim=8,queries=2,attention_heads=2,pair_topk=2,aux_dropout=0.)


def test_predicate_query_gradients_and_frozen_baseline():
    model = PredicateRanker(config())
    items = [{'features':torch.randn(16),'label':torch.tensor(i),'image_group':torch.tensor(0),'text_group':torch.tensor(i),
              **{f'aux_{s}':torch.randn(2,8) for s in ('image','text','joint')}} for i in (0,1)]
    batch = collate_clip(items)
    model.eval()
    logits,_ = model(batch)
    assert torch.equal(logits,model.aitr(batch['features']))
    model.train()
    logits,score = model(batch)
    (torch.nn.functional.binary_cross_entropy_with_logits(logits,batch['label'].float())+ranking_loss(score,batch)).backward()
    assert model.query.grad.abs().sum()>0
    assert all(p.grad is None for p in model.aitr.parameters())


def test_all_missing_predicates_preserve_baseline():
    model=PredicateRanker(config()).eval()
    with torch.no_grad():
        model.logit_head.bias.fill_(5)
    items=[{'features':torch.randn(16),'label':torch.tensor(0),'image_group':torch.tensor(0),'text_group':torch.tensor(0),
            **{f'aux_{s}':torch.empty(0,8) for s in ('image','text','joint')}}]
    batch=collate_clip(items)
    assert torch.equal(model(batch)[0],model.aitr(batch['features']))


def test_sampler_covers_every_observed_comparison():
    rows=[{'image':'a','text':str(i),'label':int(i>0)} for i in range(5)]
    sampler=PredicateRankingBatchSampler(rows,3,True,42,all_pairs=True)
    batches=list(sampler)
    assert all(any(0 in b and i in b for b in batches) for i in range(1,5))
    assert all(len(b)==len(set(b)) for b in batches)


def test_gate_group_split_keeps_connected_sources_together():
    rows=[{'id':str(i),'image_id':str(i//2),'caption_id':str(i)} for i in range(12)]
    fitting,selection=shared_source_split(rows,42)
    assert not {rows[i]['image_id'] for i in fitting}&{rows[i]['image_id'] for i in selection}
    assert set(fitting)|set(selection)==set(range(12))


def test_exact_predicate_spans_and_label_free_prompt():
    row={'id':'a','caption':'carries(staff, patient)','scene':'hospital','objects':['staff'],
         'image_predicates':['carries(staff, patient)'],'caption_predicates':['carries(patient, staff)'],'label':0}
    text=user_text(row)
    assert user_text({**row,'label':1})==text
    class Tokenizer:
        def decode(self,tokens,**kwargs):
            return ''.join(chr(t) for t in tokens)
    ids=torch.tensor([[ord(c) for c in text]])
    image,caption,spans=predicate_spans(ids,torch.ones_like(ids),[row],Tokenizer())[0]
    assert [Tokenizer().decode(ids[0,a:b]) for a,b in spans]==list(image+caption)


def test_tiny_qwen_vision_and_language_forward():
    from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig,Qwen3VLVisionConfig
    text=Qwen3VLTextConfig(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=2,head_dim=8,max_position_embeddings=256,
        rope_parameters={'rope_type':'default','rope_theta':10000.,'mrope_section':[1,1,2]})
    vision=Qwen3VLVisionConfig(depth=1,hidden_size=16,intermediate_size=32,num_heads=2,out_hidden_size=16,
        patch_size=2,spatial_merge_size=1,temporal_patch_size=1,deepstack_visual_indexes=[])
    model=Qwen3VLForConditionalGeneration(Qwen3VLConfig(text_config=text.to_dict(),vision_config=vision.to_dict(),
        image_token_id=59,video_token_id=60,vision_start_token_id=58,vision_end_token_id=61))
    batch={'input_ids':torch.tensor([[58,59,59,59,59,61,3,4]]),'attention_mask':torch.ones(1,8,dtype=torch.long),
        'mm_token_type_ids':torch.tensor([[0,1,1,1,1,0,0,0]]),'pixel_values':torch.randn(4,12),
        'image_grid_thw':torch.tensor([[1,2,2]])}
    output=model(**batch,output_hidden_states=True,use_cache=False)
    logits=class_logits(output,batch,[0,1])
    torch.nn.functional.cross_entropy(logits,torch.tensor([1])).backward()
    assert logits.shape==(1,2) and output.hidden_states[-1].shape==(1,8,16)


def test_small_head_pipeline_training_reuse_and_serialization(tmp_path):
    seed_everything(7)
    rows=[{'id':str(i),'label':i%2,'image_hidden':torch.randn(2,6),
           'caption_hidden':torch.randn(3,6),'base_logits':torch.randn(2)} for i in range(10)]
    policy={'epochs':2,'patience':3,'batch_size':4,'learning_rate':.001,'weight_decay':.0001,'selection':'macro_f1'}
    head=fit(RelationEvidenceHead(6,dimension=4,hidden=8,dropout=0.),rows[:6],rows[6:],evidence_step,
             tmp_path/'head',policy,7,'cpu','head-v1')
    rich=rich_rows(head,rows,'cpu')
    assert rich[0]['rich'].shape==(16,)
    residual=fit(RichResidual(16,8,0.),rich[:6],rich[6:],residual_step,tmp_path/'residual',policy,7,'cpu','residual-v1')
    before=(tmp_path/'residual/best.pt').stat().st_mtime_ns
    again=fit(RichResidual(16,8,0.),rich[:6],rich[6:],residual_step,tmp_path/'residual',policy,7,'cpu','residual-v1')
    assert before==(tmp_path/'residual/best.pt').stat().st_mtime_ns
    assert torch.equal(residual_step(residual,rich,'cpu')[1],residual_step(again,rich,'cpu')[1])
    left=torch.linspace(.1,.9,10);right=residual_step(residual,rich,'cpu')[1].softmax(-1)[:,1].detach()
    gate=AdaptiveGate()
    assert torch.allclose(gate(adaptive_features(left,right),left,right),(left+right)/2)
    assert all(torch.isfinite(p).all() for p in head.parameters())


def test_resume_optimizer_rng_matches_uninterrupted_training(tmp_path):
    from torch import nn
    seed_everything(19)
    initial=nn.Linear(2,2).state_dict()
    rows=[{'x':torch.randn(2),'label':i%2} for i in range(12)]
    def step(model,batch,device):
        logits=model(torch.stack([r['x'] for r in batch]));labels=torch.tensor([r['label'] for r in batch])
        return torch.nn.functional.cross_entropy(logits,labels),logits,labels
    def model():
        m=nn.Linear(2,2);m.load_state_dict(initial);return m
    policy={'epochs':2,'patience':10,'batch_size':4,'learning_rate':.001,'weight_decay':0.}
    full=fit(model(),rows,rows,step,tmp_path/'full',policy,19,'cpu','same')
    fit(model(),rows,rows,step,tmp_path/'resumed',{**policy,'epochs':1},19,'cpu','same')
    (tmp_path/'resumed/complete.json').unlink()
    resumed=fit(model(),rows,rows,step,tmp_path/'resumed',policy,19,'cpu','same')
    assert all(torch.equal(a,b) for a,b in zip(full.parameters(),resumed.parameters()))


def test_imported_weights_must_match_seed(tmp_path):
    model=torch.nn.Linear(2,2);path=tmp_path/'best.pt'
    save_torch(path,{'model':model.state_dict(),'config':{'seed':42}})
    with pytest.raises(ValueError,match='seed'):
        import_weights(model,path,9876)


def test_verite_scopes_and_strict_half_threshold():
    rows=[{'label':0,'category':'true'},{'label':1,'category':'out-of-context'},{'label':1,'category':'miscaptioned'}]
    result=evaluate_rows(rows,[.5,.9,.1])
    assert result['ooc']['accuracy']==1
    assert result['miscaptioned']['accuracy']==.5
    assert result['samples']==3
