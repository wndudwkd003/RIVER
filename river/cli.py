"""Prepare data, train/evaluate RIVER, and compare matched-seed accuracies."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    prepare = commands.add_parser('prepare',help='Convert original project input annotations and label-blind extractions')
    prepare.add_argument('--project-root',type=Path,required=True)
    prepare.add_argument('--output',type=Path,default=Path('data/manifests'))
    prepare.add_argument('--limit-per-split',type=int,help='Export up to this many samples per split')
    statistics = commands.add_parser('statistics', help='Four matched-seed NewsCLIPpings comparisons')
    inputs = statistics.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--scores', type=Path, help='Local CSV/JSON with method, seed, accuracy in percent')
    inputs.add_argument('--predictions', type=Path, help='Local CSV mapping method, seed, path, probability_column')
    statistics.add_argument('--seeds', type=int, nargs='+', help='One matched seed set for all four comparisons')
    statistics.add_argument('--output', type=Path, default=Path('outputs/statistics'))
    statistics.add_argument('--bootstrap-resamples', type=int, default=100000)
    statistics.add_argument('--random-seed', type=int, default=0)
    statistics.add_argument('--plot', action='store_true', help='Also save a forest plot (analysis extra)')
    for command in ('check','run','evaluate'):
        p = commands.add_parser(command)
        p.add_argument('--config',type=Path,default=Path('configs/default.json'))
        if command!='check':
            p.add_argument('--device',default='cuda:0')
            p.add_argument('--num-workers',type=int,default=8)
        if command=='run':
            p.add_argument('--seeds',type=int,nargs='+',required=True)
            p.add_argument('--reuse',type=Path,help='Seed -> existing checkpoint paths (see configs/reuse.example.json)')
        if command=='evaluate':
            p.add_argument('--checkpoint',type=Path,required=True)
            p.add_argument('--datasets',nargs='+',default=['test','verite','fivepils'])
    args = parser.parse_args()
    if args.command=='prepare':
        from .prepare import export_project
        export_project(args.project_root,args.output,args.limit_per_split)
        return
    if args.command=='statistics':
        from .statistics import compare, read_scores, save_report, scores_from_predictions
        scores = read_scores(args.scores) if args.scores else scores_from_predictions(args.predictions)
        report = compare(scores, args.seeds, args.bootstrap_resamples, args.random_seed)
        save_report(report, args.output, args.plot)
        for row in report['comparisons']:
            low, high = row['bootstrap_95_ci_pp']
            print(f"{row['comparison']}: {row['delta_pp']:+.2f} pp; "
                  f"Holm p={row['p_holm']:.4g}; 95% bootstrap CI [{low:.2f}, {high:.2f}] pp")
        print(f'Report: {args.output}')
        return
    # Trainer and all direct forwards use the same requested physical GPU.
    if getattr(args,'device','cpu').startswith('cuda:'):
        index = int(args.device.split(':')[1])
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = visible.split(',')[index] if visible else str(index)
        args.device = 'cuda:0'
    from .pipeline import evaluate, input_data, read_config, run_seed
    config = read_config(args.config)
    if args.command=='check':
        data = input_data(config)
        for split,rows in data.items():
            missing = [r['id'] for r in rows if not Path(r['image']).is_file()]
            if missing:
                raise FileNotFoundError(f'{split}: {len(missing)} missing images; first ID: {missing[0]}')
            print(f'{split}: {len(rows)} pairs; label and input schema valid; all image paths exist')
    elif args.command=='run':
        if args.reuse:
            config['reuse'] = json.loads(args.reuse.read_text())
        if not {'train','val','test'} <= set(config['manifests']):
            raise ValueError('Training requires train, val and test manifests')
        for seed in dict.fromkeys(args.seeds):
            run_seed(config,seed,args.device,args.num_workers)
    else:
        evaluate(config,args.checkpoint,args.datasets,args.device,args.num_workers)
