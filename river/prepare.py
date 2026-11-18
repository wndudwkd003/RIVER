"""Convert dataset annotations and prepared predicate/context inputs."""
import csv
import json
from hashlib import sha256
from pathlib import Path

import torch

from .common import read_jsonl, write_jsonl


TYPE_NAMES = ('predicate','object','scene','action','who','what','when','where','why','how')
NEWS_ROOTS = {
    'image':('data/scene_logic/image/sam3-symbolic-results','data/scene_logic/remaining/image'),
    'text':('data/scene_logic/text/two-pass-rows-v4-results','data/scene_logic/remaining/text'),
    'joint':('data/scene_logic/image-text/joint-1024-results','data/scene_logic/remaining/image-text')}


def predicate_lines(value):
    return list(dict.fromkeys(line.strip() for line in value.splitlines() if line.strip()))


def selected_predicates(fields):
    # Allocate the 64-token budget across semantic types, then retain predicates.
    return [text for kind,text in budgeted_tokens(fields,TYPE_NAMES,64) if kind=='predicate']


def scene_record(root, sample_id):
    directory = root/sample_id
    if (directory/'result.json').exists():
        result = json.loads((directory/'result.json').read_text())
    elif (directory/'logic_semantic.json').exists():
        result = json.loads((directory/'scene.json').read_text()) if (directory/'scene.json').exists() else {}
        for name in ('objects','relations','facts'):
            if (directory/(name+'.json')).exists():
                result[name] = json.loads((directory/(name+'.json')).read_text())
        result['logic'] = {'semantic':json.loads((directory/'logic_semantic.json').read_text())}
    else:
        raise FileNotFoundError(f'Missing label-blind extraction: {directory}')
    if result.get('label_context') is not None:
        raise ValueError(f'Expected label-blind extraction: {directory}')
    if result.get('status','completed') != 'completed':
        raise ValueError(f'Incomplete source extraction: {directory}')
    return result


def compact_predicates(project, dataset):
    path = project/f'data/muse_aitr/semantic_auxiliary/{dataset}_sam3_v2.jsonl'
    if not path.exists():
        return {}
    values = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            values[row['id']] = {side:selected_predicates(row['modalities'][side]) for side in ('image','text','joint')}
    return values


def clip_predicates(project, dataset, row, compact):
    if row['id'] in compact:
        return compact[row['id']]
    result = {}
    for side in ('image','text','joint'):
        roots = [project/p for p in NEWS_ROOTS[side]] if dataset=='news' else [project/f'data/scene_logic/{dataset}'/('image-text' if side=='joint' else side)]
        root = next((p for p in reversed(roots) if (p/row['id']).exists()),None)
        fields = fields_from_result(scene_record(root,row['id'])) if root is not None else empty_fields()
        if dataset=='news' and not fields['predicate']:
            fields['predicate'] = predicate_lines(row.get('predicate_'+side,''))
        if root is None and dataset!='news':
            raise FileNotFoundError(f'Missing {side} source extraction for {row["id"]}')
        result[side] = selected_predicates(fields)
    return result


def image_context(scene):
    summary = str(scene.get('regenerated_scene_summary') or scene.get('original_scene_summary') or
                  scene.get('objects_only') or scene.get('scene_summary') or scene.get('scene_inventory') or 'No scene summary.').strip()
    objects = []
    for item in scene.get('objects',[]):
        name = str(item.get('semantic_name') or item.get('name') or 'object').strip()
        description = str(item.get('initial_description') or item.get('description') or '').strip()
        objects.append(f'{name}: {description}' if description else name)
    return summary,objects


def export_project(project, output, limit=None):
    project, output = Path(project).resolve(), Path(output).resolve()
    compact = compact_predicates(project,'news')
    samples = read_jsonl(project/'data/sol_data/samples.jsonl')
    for split in ('train','val','test'):
        annotations = json.loads((project/f'data/news_clippings/data/merged_balanced/{split}.json').read_text())['annotations']
        values = torch.load(project/f'data/sen/predicate_cross_attention/full_grounded_sequences/{split}.pt',map_location='cpu',weights_only=False)
        sequences = {r['sample_id']:r for r in values}
        rows = [r for r in samples if r['split']==split]
        rows = rows[:limit] if limit else rows
        result = []
        for row in rows:
            index = int(row['id'].rsplit('_',1)[1])
            annotation, seq = annotations[index], sequences[row['id']]
            if int(annotation['falsified']) != row['label'] or seq['label'] != row['label']:
                raise ValueError(f'Annotation mismatch: {row["id"]}')
            scene = json.loads((project/f'data/sen/graph_ooc/scene_summaries_strict/{row["id"]}.json').read_text())
            summary, objects = image_context(scene)
            image = Path(row['image'])
            if not image.is_file():
                image = project/'data'/str(image).split('/data/',1)[1]
            result.append({'id':row['id'],'image':str(image),'caption':row['text'],'label':int(row['label']),
                'image_id':str(annotation['image_id']),'caption_id':str(annotation['id']),
                'clip_predicates':clip_predicates(project,'news',row,compact),
                'image_predicates':list(seq['image_predicates']),'caption_predicates':list(seq['caption_predicates']),
                'scene':summary,'objects':objects})
        write_jsonl(output/(split+'.jsonl'),result)
        print(f'{split}: {len(result)} input records',flush=True)
    del samples, compact, sequences, values
    for dataset in ('verite','5pils_ooc'):
        root = project/('data/verite' if dataset=='verite' else 'data/5pils_ooc')
        if dataset=='verite':
            with (root/'VERITE.csv').open(encoding='utf-8-sig',newline='') as handle:
                native = list(csv.DictReader(handle))
            rows = [{'id':f'VERITE_test_{i:08d}','image':str(root/r['image_path']),'text':r['caption'],
                     'category':r['label'],'label':int(r['label']!='true')} for i,r in enumerate(native)]
        else:
            native = json.loads((root/'test_available.json').read_text())
            rows = [{'id':f'5pils_ooc_test_{int(r["id"]):08d}','image':str(root/r['image_path']),
                     'text':r['caption'],'label':int(r['label'])} for r in native]
        rows = rows[:limit] if limit else rows
        compact = compact_predicates(project,'verite' if dataset=='verite' else 'fivepils')
        result = []
        for row in rows:
            scene_root = project/f'data/scene_logic/{dataset}'
            scene = json.loads((scene_root/'image'/row['id']/'scene.json').read_text())
            summary, objects = image_context(scene)
            predicates = {}
            for side in ('image','text'):
                logic = json.loads((scene_root/side/row['id']/'logic_semantic.json').read_text())
                predicates[side] = predicate_lines(logic.get('embedding_text',''))
            result.append({'id':row['id'],'image':row['image'],'caption':row['text'],'label':row['label'],
                **({'category':row['category']} if 'category' in row else {}),
                'image_id':row['image'],'caption_id':sha256(row['text'].encode()).hexdigest(),
                'clip_predicates':clip_predicates(project,dataset,row,compact),
                'image_predicates':predicates['image'],'caption_predicates':predicates['text'],
                'scene':summary,'objects':objects})
        name = 'fivepils' if dataset=='5pils_ooc' else dataset
        write_jsonl(output/(name+'.jsonl'),result)
        print(f'{name}: {len(result)} input records',flush=True)


def unique_strings(values):
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))

def empty_fields():
    return {name: [] for name in TYPE_NAMES}

def fields_from_result(result):
    """Reuse explicit source descriptions; unobserved time/reason slots stay empty.

    Source-derived slots are a deterministic organization of existing extraction,
    distinct from the optional direct VLM 5W1H extractor.
    """
    fields = empty_fields()
    semantic = result.get("logic", {}).get("semantic", {})
    fields["predicate"] = predicate_lines(semantic.get("embedding_text", ""))
    fields["scene"] = unique_strings([result.get("scene_summary", ""), result.get("scene_inventory", "")])
    objects = result.get("objects", [])
    names = {obj.get("object_id", ""): obj.get("semantic_name", obj.get("name", "")) for obj in objects}
    for obj in objects:
        name = obj.get("semantic_name", obj.get("name", ""))
        description = obj.get("description", "")
        fields["object"].append(name)
        if description:
            fields["action"].append(f"{name}: {description}")
    for event in result.get("events", []):
        fields["action"].extend(event.get(key, "") for key in ("description", "summary", "action"))
        fields["what"].extend(event.get(key, "") for key in ("description", "summary", "name", "action"))
        for slot, keys in {"when": ("time", "date"), "where": ("location", "place"),
                           "why": ("reason", "cause", "purpose"), "how": ("means", "method")}.items():
            fields[slot].extend(event[key] for key in keys if isinstance(event.get(key), str))
    atoms = result.get("relations", []) + result.get("facts", [])
    for atom in atoms:
        predicate = atom.get("predicate", "").casefold()
        arguments = [names.get(value, value) for value in atom.get("arguments", [])]
        if not arguments:
            continue
        if predicate in {"agent", "patient", "actor", "person", "people", "human"}:
            fields["who"].append(arguments[-1])
        if predicate in {"ondate", "attime", "date", "time", "when", "during", "year"}:
            fields["when"].append(arguments[-1])
        if predicate in {"place", "location", "inlocation", "atlocation", "locatedin", "eventlocation"}:
            fields["where"].append(arguments[-1])
        if predicate in {"cause", "reason", "purpose", "goal", "because", "causedby"}:
            fields["why"].append(arguments[-1])
        if predicate in {"instrument", "means", "method", "using", "bymeansof"}:
            fields["how"].append(arguments[-1])
    fields["what"].extend(fields["scene"])
    return {name: unique_strings(values) for name, values in fields.items()}

def budgeted_tokens(values, fields, limit):
    """Round-robin fields so long predicate lists retain object/slot evidence."""
    tokens = []
    for position in range(max((len(values.get(name, [])) for name in fields), default=0)):
        for name in fields:
            rows = values.get(name, [])
            if position < len(rows) and len(tokens) < limit:
                tokens.append((name, rows[position]))
        if len(tokens) == limit:
            break
    return tokens
