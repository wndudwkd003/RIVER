"""Three-epoch Qwen predicate-input LoRA and reusable exact predicate-state shards."""
import json
import math
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import load_torch, release_cuda, save_json, save_torch, seed_everything
from .metrics import binary_metrics


SYSTEM_PROMPT = ('You are an out-of-context image-caption detector. Decide whether the '
                 'caption is inconsistent with the event context represented by the input. '
                 'Reply with exactly one digit: 0 for Non-OOC (consistent), or 1 for OOC '
                 '(inconsistent). Do not output any explanation.')


def sample_predicates(row):
    return tuple(row['image_predicates']) or ('NoRelation()',), tuple(row['caption_predicates']) or ('NoRelation()',)


def relation_context(row):
    image, caption = sample_predicates(row)
    objects = '\n'.join('- '+value for value in row['objects']) or '- No object descriptions.'
    image = '\n'.join('- '+p for p in image)
    caption = '\n'.join('- '+p for p in caption)
    return (f"[Generated Image Scene Summary]\n{row['scene'] or 'No scene summary.'}\n\n"
            f'[Generated Image Object Descriptions]\n{objects}\n\n'
            f'[Generated Image Relations]\n{image}\n\n[Generated Caption Relations]\n{caption}')


def user_text(row):
    return (f"[Original News Caption]\n{row['caption']}\n\n{relation_context(row)}\n\n"
            'Before deciding, reason internally in this order: '
            '(1) verify the generated object descriptions and image relations '
            'against the actual image; (2) identify the central event and preserve '
            'subject, relation, object, and direction; (3) compare every relevant image '
            'relation with the caption relations; (4) under the REAL hypothesis, work out '
            'how the entities, actions, roles, and relations can consistently correspond; '
            '(5) under the OOC hypothesis, work out which relations would conflict, including '
            'subject-object reversal and role/action/location/state/count contradictions; '
            '(6) treat semantic paraphrases as matches and visually unverifiable claims as '
            'unsupported rather than direct contradictions; (7) compare the evidence for both '
            'hypotheses and internally estimate REAL and OOC probabilities that sum to one; '
            'then choose the more supported class. Reply with exactly one digit: 0 for REAL/'
            'consistent or 1 for OOC/inconsistent. Do not output the reasoning.')


class QwenCollator:
    def __init__(self, processor, max_length=4096):
        self.processor, self.max_length = processor, max_length

    def __call__(self, rows):
        images, texts = [], []
        try:
            for row in rows:
                with Image.open(row['image']) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB')
                images.append([image])
                messages = [{'role': 'system', 'content': [{'type':'text', 'text':SYSTEM_PROMPT}]},
                            {'role':'user', 'content':[{'type':'image','image':image}, {'type':'text','text':user_text(row)}]}]
                texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            batch = dict(self.processor(text=texts, images=images, padding=True, truncation=False, return_tensors='pt'))
        finally:
            for values in images:
                values[0].close()
        if batch['input_ids'].shape[1] > self.max_length:
            raise ValueError('Multimodal input exceeds max_length; increase the limit or reduce max_pixels. No sample was truncated.')
        batch['class_labels'] = torch.tensor([r['label'] for r in rows])
        return batch


def class_logits(output, batch, class_ids):
    last = batch['attention_mask'].sum(1)-1
    return output.logits[torch.arange(len(last), device=last.device), last][:, class_ids].float()


def make_processor(settings):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(settings['model'])
    processor.tokenizer.padding_side = 'right'
    processor.image_processor.size['longest_edge'] = settings['max_pixels']
    ids = [processor.tokenizer.encode(str(i), add_special_tokens=False) for i in (0,1)]
    if any(len(value) != 1 for value in ids):
        raise ValueError('Binary labels must each be a single Qwen token')
    return processor, [value[0] for value in ids]


def load_model(settings, device, adapter=None, training=False):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen3VLForConditionalGeneration
    dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(settings['model'], dtype=dtype)
    model.config.use_cache = False
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, bias='none',
                                               target_modules=['q_proj','v_proj'], task_type='CAUSAL_LM'))
    if any(p.requires_grad and ('visual' in n or 'vision' in n) for n,p in model.named_parameters()):
        raise RuntimeError('Only language q/v LoRA should be trainable')
    model.to(device)
    return model if training else model.requires_grad_(False).eval()


def train_stage1(data, output, settings, seed, device, workers, identity):
    from transformers import Trainer, TrainingArguments
    output = Path(output)
    if (output/'complete.json').exists() and (output/'best_adapter/adapter_config.json').exists():
        if json.loads((output/'complete.json').read_text())['identity'] == identity:
            return output/'best_adapter'
    processor, ids = make_processor(settings)
    seed_everything(seed)
    model = load_model(settings, device, training=True)
    save_json(output/'config.json', {'seed':seed,'epochs':3,'no_early_stopping':True,**settings})

    class BinaryTokenTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop('class_labels')
            logits = class_logits(model(**inputs, use_cache=False), inputs, ids)
            loss = F.cross_entropy(logits, labels)
            return (loss, {'logits':logits}) if return_outputs else loss

    args = TrainingArguments(output_dir=str(output), num_train_epochs=3,
        per_device_train_batch_size=settings['batch_size'], per_device_eval_batch_size=settings['eval_batch_size'],
        gradient_accumulation_steps=settings['gradient_accumulation'], learning_rate=2e-4, weight_decay=.01,
        warmup_steps=math.ceil(math.ceil(len(data['train'])/(settings['batch_size']*settings['gradient_accumulation']))*3*.03),
        lr_scheduler_type='cosine', bf16=device.startswith('cuda'), tf32=device.startswith('cuda'), use_cpu=device=='cpu',
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        eval_strategy='epoch', save_strategy='epoch', logging_steps=20, load_best_model_at_end=True,
        metric_for_best_model='macro_f1', greater_is_better=True, save_total_limit=2,
        dataloader_num_workers=workers, remove_unused_columns=False, label_names=['class_labels'],
        report_to=[], seed=seed, data_seed=seed)
    trainer = BinaryTokenTrainer(model=model, args=args, train_dataset=data['train'], eval_dataset=data['val'],
        data_collator=QwenCollator(processor, settings['max_length']),
        compute_metrics=lambda p: binary_metrics(p.label_ids, torch.as_tensor(p.predictions).softmax(-1)[:,1].numpy()))
    checkpoints = sorted((p for p in output.glob('checkpoint-*') if (p/'optimizer.pt').exists()), key=lambda p:int(p.name.split('-')[-1]))
    latest = checkpoints[-1] if checkpoints else None
    state = json.loads((latest/'trainer_state.json').read_text()) if latest else {}
    if state.get('epoch', 0) >= 3:
        from peft import set_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights
        best = state['best_model_checkpoint']
        set_peft_model_state_dict(model,load_peft_weights(best,device=device))
        model.save_pretrained(output/'best_adapter')
    else:
        trainer.train(resume_from_checkpoint=str(latest) if latest else None)
        model.save_pretrained(output/'best_adapter')
    processor.save_pretrained(output/'best_adapter')
    save_json(output/'complete.json', {'identity':identity,'seed':seed,'epochs':3,'early_stopping':False})
    del trainer, model, processor
    release_cuda()
    return output/'best_adapter'


def read_cache(directory):
    directory = Path(directory)
    info = json.loads((directory/'complete.json').read_text())
    return [r for name in info['shards'] for r in load_torch(directory/name)]


@torch.inference_mode()
def cache_hidden(data, output, settings, adapter, device, workers, identity):
    output = Path(output)
    processor = model = None
    for split, rows in data.items():
        directory = output/split
        marker = directory/'complete.json'
        if marker.exists() and json.loads(marker.read_text())['identity'] == identity:
            continue
        if model is None:
            processor, ids = make_processor(settings)
            model = load_model(settings, device, adapter=adapter)
        directory.mkdir(parents=True, exist_ok=True)
        # Each shard is complete on disk before advancing. Resume without repeating earlier forwards.
        names = sorted(p.name for p in directory.glob('shard_*.pt'))
        offset = sum(len(load_torch(directory/name)) for name in names)
        collator = QwenCollator(processor, settings['max_length'])
        loader = DataLoader(rows[offset:], batch_size=settings['cache_batch_size'], collate_fn=list, num_workers=workers)
        for samples in tqdm(loader, desc=f'Qwen predicate states: {split}'):
            batch = collator(samples)
            batch.pop('class_labels')
            spans = predicate_spans(batch['input_ids'], batch['attention_mask'], samples, processor.tokenizer)
            batch = {k:v.to(device) for k,v in batch.items()}
            result = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
            logits = class_logits(result, batch, ids)
            records = []
            for i, (row,(image,caption,positions)) in enumerate(zip(samples,spans)):
                pooled = torch.stack([result.hidden_states[-1][i,start:end].float().mean(0).to(torch.bfloat16).cpu() for start,end in positions])
                records.append({'id':row['id'],'label':row['label'],'image_hidden':pooled[:len(image)],
                                'caption_hidden':pooled[len(image):], 'base_logits':logits[i].cpu()})
            name = f'shard_{len(names):06d}.pt'
            save_torch(directory/name, records)
            names.append(name)
        save_json(marker, {'identity':identity,'shards':names,'samples':len(rows)})
    del model, processor
    release_cuda()
    return {split:output/split for split in data}


def predicate_spans(ids, mask, samples, tokenizer):
    def boundary(tokens, lengths, character, *, start):
        # Start at the token covering the first predicate character; end just
        # after the token covering the last character. A BPE token can straddle
        # a text boundary, so using ceil for both ends drops the first token.
        low, high = 0, len(tokens)
        while low < high:
            middle = (low + high) // 2
            if middle not in lengths:
                lengths[middle] = len(tokenizer.decode(tokens[:middle], skip_special_tokens=False))
            length = lengths[middle]
            if length < character or (start and length == character):
                low = middle + 1
            else:
                high = middle
        return max(0, low - 1) if start else low
    recovered = []
    for tokens, valid, sample in zip(ids, mask, samples, strict=True):
        tokens = tokens[:int(valid.sum())].tolist()
        decoded = tokenizer.decode(tokens, skip_special_tokens=False)
        lengths = {0: 0, len(tokens): len(decoded)}
        image, caption = sample_predicates(sample)
        spans = []
        for marker, predicates in (("[Generated Image Relations]", image),
                                   ("[Generated Caption Relations]", caption)):
            cursor = decoded.index(marker) + len(marker)
            for predicate in predicates:
                begin = decoded.find(predicate, cursor)
                if begin < 0:
                    raise ValueError(f"{sample['id']}: 술어 absent from exact Stage-1 input: {predicate}")
                end = begin + len(predicate)
                spans.append((boundary(tokens, lengths, begin, start=True),
                              boundary(tokens, lengths, end, start=False)))
                cursor = end
        recovered.append((image, caption, spans))
    return recovered
