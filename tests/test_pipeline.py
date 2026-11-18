"""The complete stage chain with a real tiny Qwen/LoRA and synthetic frozen CLIP vectors."""
import json
from pathlib import Path

import torch

from river import pipeline,qwen
from river.common import save_torch,write_jsonl


class CharacterTokenizer:
    def decode(self,tokens,**kwargs):
        return ''.join(chr(int(t)) for t in tokens)


class TinyProcessor:
    tokenizer=CharacterTokenizer()
    def apply_chat_template(self,messages,**kwargs):
        text=messages[-1]['content'][-1]['text']
        # A short deterministic multimodal template keeps this CPU test cheap.
        text=text.split('\n\nBefore deciding,')[0]
        return ''.join(map(chr,[500,501,501,501,501,502]))+text

    def __call__(self,text,images,**kwargs):
        size=max(map(len,text))
        ids=torch.tensor([[ord(c) for c in value]+[0]*(size-len(value)) for value in text])
        return {'input_ids':ids,'attention_mask':ids.ne(0).long(),'mm_token_type_ids':ids.eq(501).long(),
                'pixel_values':torch.zeros(4*len(text),12),'image_grid_thw':torch.tensor([[1,2,2]]*len(text))}

    def save_pretrained(self,path):
        Path(path).mkdir(parents=True,exist_ok=True)


def tiny_model(settings,device,adapter=None,training=False):
    from peft import LoraConfig,PeftModel,get_peft_model
    from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig,Qwen3VLVisionConfig
    torch.manual_seed(123)
    text=Qwen3VLTextConfig(vocab_size=512,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096,
        rope_parameters={'rope_type':'default','rope_theta':10000.,'mrope_section':[1,1,2]})
    vision=Qwen3VLVisionConfig(depth=1,hidden_size=16,intermediate_size=32,num_heads=2,out_hidden_size=16,
        patch_size=2,spatial_merge_size=1,temporal_patch_size=1,deepstack_visual_indexes=[])
    base=Qwen3VLForConditionalGeneration(Qwen3VLConfig(text_config=text.to_dict(),vision_config=vision.to_dict(),
        image_token_id=501,video_token_id=503,vision_start_token_id=500,vision_end_token_id=502))
    model=PeftModel.from_pretrained(base,str(adapter)) if adapter else get_peft_model(base,LoraConfig(
        r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    return model.to(device) if training else model.to(device).requires_grad_(False).eval()


def test_all_stages_reuse_and_evaluation_without_training(tmp_path,monkeypatch):
    from PIL import Image
    torch.set_num_threads(1)
    config=json.loads((Path(__file__).parents[1]/'configs/default.json').read_text())
    images=[]
    for i in range(2):
        image=tmp_path/f'image-{i}.png';Image.new('RGB',(4,4),color=(i*80,0,0)).save(image);images.append(image)
    manifests={}
    for split,count in [('train',4),('val',4),('test',4),('verite',3),('fivepils',2)]:
        rows=[]
        for i in range(count):
            category=['true','out-of-context','miscaptioned'][i] if split=='verite' else None
            rows.append({'id':f'{split}-{i}','image':str(images[i//2]),'caption':f'caption-{i}',
                'image_id':f'{split}-image-{i//2}','caption_id':f'{split}-text-{i}',
                'label':int(category!='true') if category else i%2,
                **({'category':category} if category else {}),
                'clip_predicates':{s:['on(a,b)'] for s in ('image','text','joint')},
                'image_predicates':['on(a,b)'],'caption_predicates':['on(a,b)'],'scene':'scene','objects':['a']})
        path=tmp_path/(split+'.jsonl');write_jsonl(path,rows);manifests[split]=str(path)
    config.update(manifests=manifests,output=str(tmp_path/'outputs'),cache=str(tmp_path/'cache'))
    config['clip']['architecture'].update(aitr_dim=8,aitr_ffn_dim=16,aitr_heads=[1,2],relation_dim=8,attention_heads=2,aux_dropout=0.)
    for policy in [config['clip']['baseline'],config['clip']['query'],config['heads']['evidence'],config['heads']['residual'],config['gate']]:
        policy.update(epochs=1,patience=2,batch_size=2,schedule=None)
    config['heads']['dimension']=4
    config['qwen'].update(batch_size=2,eval_batch_size=2,gradient_accumulation=1,cache_batch_size=2)
    def caches(config,data,device):
        out={}
        for split,rows in data.items():
            path=tmp_path/f'features-{split}.pt'
            if not path.exists():
                save_torch(path,{'rows':rows,'features':torch.randn(len(rows),16),'predicates':torch.randn(1,8),
                                'predicate_ids':[{s:[0] for s in ('image','text','joint')} for _ in rows]})
            out[split]=path
        return out
    monkeypatch.setattr(pipeline,'clip_caches',caches)
    monkeypatch.setattr(qwen,'make_processor',lambda s:(TinyProcessor(),[0,1]))
    monkeypatch.setattr(qwen,'load_model',tiny_model)
    run=pipeline.run_seed(config,42,'cpu',0)
    assert json.loads((run/'qwen_stage1/complete.json').read_text())['epochs']==3
    assert (run/'gate/best.pt').exists() and (run/'evaluation/metrics.json').exists()
    stats=json.loads((run/'evaluation/metrics.json').read_text())
    assert stats['verite']['samples']==3 and stats['fivepils']['samples']==2
    assert stats['verite']['ooc']['samples']==2
    assert stats['test']['branches']['cprl']['samples']==4
    assert stats['test']['branches']['kgpr']['samples']==4
    record=json.loads((run/'evaluation/test.jsonl').read_text().splitlines()[0])
    assert {'cprl_probability','kgpr_probability','ooc_probability'} <= record.keys()
    stamp=(run/'query/best.pt').stat().st_mtime_ns
    assert pipeline.run_seed(config,42,'cpu',0)==run
    assert (run/'query/best.pt').stat().st_mtime_ns==stamp
    monkeypatch.setattr(qwen,'train_stage1',lambda *a,**k:(_ for _ in ()).throw(AssertionError('evaluation must not train')))
    evaluated=pipeline.evaluate(config,run,['verite','fivepils'],'cpu',0)
    assert evaluated['fivepils']['samples']==2
    # A separate run can import every completed branch module without training
    # AITR/Qwen/heads or extracting any train-set hidden states again.
    import river.clip_branch as clip_branch
    import river.evidence as evidence
    def forbidden(*args,**kwargs):
        raise AssertionError('imported branch weights must not be trained')
    monkeypatch.setattr(pipeline,'train_stage1',forbidden)
    monkeypatch.setattr(clip_branch,'fit',forbidden)
    monkeypatch.setattr(evidence,'fit',forbidden)
    config['reuse']={'42':{'query':str(run/'query/best.pt'),'qwen_adapter':str(run/'qwen_stage1/best_adapter'),
                           'evidence':str(run/'evidence/best.pt'),'residual':str(run/'residual/best.pt')}}
    imported=pipeline.run_seed(config,42,'cpu',0)
    assert imported!=run
    assert (imported/'gate/best.pt').exists()
    assert not list((imported/'hidden').glob('*/train'))
