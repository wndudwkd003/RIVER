"""Matched-seed NewsCLIPpings comparisons used in the paper."""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel


COMPARISONS = (
    ('CPRL vs AITR + Pred.', 'cprl', 'aux_predicate'),
    ('KGPR vs Qwen + Pred.', 'kgpr', 'stage1'),
    ('RIVER vs CLIP-FT + Qwen (Fixed)', 'river', 'simple_fusion'),
    ('RIVER vs CLIP-FT + Qwen (Gate)', 'river', 'full_clip_raw_gate'),
)


def holm(p_values):
    order = np.argsort(p_values, kind='stable')
    adjusted = np.empty(len(p_values))
    previous = 0.
    for rank, index in enumerate(order):
        previous = max(previous, (len(p_values)-rank)*p_values[index])
        adjusted[index] = min(1., previous)
    return adjusted.tolist()


def count_vectors(total, length):
    if length == 1:
        yield (total,)
    else:
        for first in range(total+1):
            for tail in count_vectors(total-first, length-1):
                yield (first, *tail)


def bootstrap_interval(differences, samples=None, resamples=100000, random_seed=0):
    """Individual percentile CI; enumerate all paired resamples for small n.

    Integer correct-count differences preserve discrete ties when sample counts
    are available. Seven seeds use the exact multinomial-weighted distribution.
    Larger seed sets use a reproducible Monte Carlo bootstrap.
    """
    values = np.asarray(differences, dtype=float)
    n = len(values)
    if math.comb(2*n-1, n-1) <= 100000:
        units, scale = values, 1.
        if samples is not None:
            counts = np.rint(values*samples/100)
            if not np.allclose(counts*100/samples, values, atol=1e-9, rtol=0):
                raise ValueError('Accuracy differences disagree with the sample count')
            units, scale = counts.astype(np.int64), 100/samples
        masses = {}
        factorial = math.factorial(n)
        for counts in count_vectors(n, n):
            weight = factorial//math.prod(math.factorial(c) for c in counts)
            value = round(float(np.dot(units, counts)), 12)
            masses[value] = masses.get(value, 0)+weight
        cumulative, bounds = 0, []
        targets = [.025*n**n, .975*n**n]
        for value, weight in sorted(masses.items()):
            cumulative += weight
            while len(bounds) < 2 and cumulative >= targets[len(bounds)]:
                bounds.append(value/n*scale)
        return bounds, 'exact percentile over all ordered paired seed resamples'
    rng = np.random.default_rng(random_seed)
    means = np.concatenate([
        values[rng.integers(n, size=(min(10000, resamples-start), n))].mean(1)
        for start in range(0, resamples, 10000)
    ])
    return np.quantile(means, [.025, .975]).tolist(), f'percentile, {resamples} paired seed resamples'


def read_scores(path, scope='test'):
    """Read CSV or JSON rows: method, seed, accuracy (percent), optional samples/scope."""
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(newline='', encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError('Scores must be a list of per-method, per-seed rows')
    output, seen = [], set()
    for row in rows:
        if row.get('scope', 'test') != scope:
            continue
        key = str(row['method']), int(row['seed'])
        if key in seen:
            raise ValueError(f'Duplicate method/seed: {key}')
        seen.add(key)
        accuracy = float(row['accuracy'])
        if not np.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError(f'Accuracy must be a finite percentage: {key}')
        samples = int(row['samples']) if row.get('samples') else None
        if samples is not None and samples <= 0:
            raise ValueError(f'Invalid sample count: {key}')
        output.append(dict(method=key[0], seed=key[1], accuracy=accuracy, samples=samples))
    if not output:
        raise ValueError(f'No scores for scope {scope}')
    return output


def scores_from_predictions(manifest):
    """Read local CSV mappings: method, seed, path, optional probability_column.

    Paths are relative to the mapping CSV. Sample IDs and labels must agree
    across every input. Each JSONL contains id, label and an OOC probability.
    """
    manifest = Path(manifest).resolve()
    with manifest.open(newline='', encoding='utf-8-sig') as handle:
        entries = list(csv.DictReader(handle))
    output, reference, seen = [], None, set()
    for entry in entries:
        key = entry['method'], int(entry['seed'])
        if key in seen:
            raise ValueError(f'Duplicate method/seed: {key}')
        seen.add(key)
        path = Path(entry['path'])
        if not path.is_absolute():
            path = manifest.parent/path
        column = entry.get('probability_column') or 'ooc_probability'
        labels, correct = {}, 0
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_id, label = str(row['id']), row['label']
                probability = float(row[column])
                if sample_id in labels or label not in (0, 1):
                    raise ValueError(f'Duplicate ID or invalid label in {path}: {sample_id}')
                if not np.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError(f'Invalid OOC probability in {path}: {sample_id}')
                labels[sample_id] = label
                correct += int(int(probability > .5) == label)
        if not labels:
            raise ValueError(f'Empty predictions: {path}')
        if reference is None:
            reference = labels
        elif labels != reference:
            raise ValueError(f'Sample IDs or labels differ: {path}')
        output.append(dict(method=key[0], seed=key[1], accuracy=100*correct/len(labels), samples=len(labels)))
    if not output:
        raise ValueError('Prediction mapping is empty')
    return output


def compare(scores, seeds=None, bootstrap_resamples=100000, random_seed=0):
    indexed = {}
    for row in scores:
        key = row['method'], row['seed']
        if key in indexed:
            raise ValueError(f'Duplicate method/seed: {key}')
        indexed[key] = row
    required = {m for _, proposed, baseline in COMPARISONS for m in (proposed, baseline)}
    available = {m: {s for method, s in indexed if method == m} for m in required}
    if seeds is None:
        sets = list(available.values())
        if not sets[0] or any(s != sets[0] for s in sets):
            raise ValueError('The four comparisons require the same complete seed set; use --seeds to specify it')
        seeds = sorted(sets[0])
    else:
        seeds = list(dict.fromkeys(seeds))
    if len(seeds) < 2:
        raise ValueError('Paired tests need at least two seeds')
    for method in required:
        if not set(seeds) <= available[method]:
            raise ValueError(f'Missing seeds for {method}: {sorted(set(seeds)-available[method])}')
    if bootstrap_resamples < 1:
        raise ValueError('Bootstrap resamples must be positive')

    def comparison(name, proposed, baseline):
        a, b = ([indexed[(method, s)]['accuracy'] for s in seeds] for method in (proposed, baseline))
        delta = np.asarray(a)-np.asarray(b)
        sample_counts = [indexed[(method, s)].get('samples') for method in (proposed, baseline) for s in seeds]
        known = {v for v in sample_counts if v is not None}
        if len(known) > 1:
            raise ValueError(f'Sample counts differ for {name}')
        samples = next(iter(known)) if known and all(v is not None for v in sample_counts) else None
        if np.all(delta == delta[0]):
            p = 1. if delta[0] == 0 else 0.
        else:
            p = float(ttest_rel(a, b).pvalue)
        interval, method = bootstrap_interval(delta, samples, bootstrap_resamples, random_seed)
        return dict(comparison=name, proposed=proposed, baseline=baseline, seeds=seeds,
                    proposed_mean=float(np.mean(a)), baseline_mean=float(np.mean(b)),
                    delta_pp=float(delta.mean()), paired_differences_pp=delta.tolist(),
                    p_two_sided=p, bootstrap_95_ci_pp=interval, bootstrap_method=method,
                    wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()))

    results = [comparison(*entry) for entry in COMPARISONS]
    for row, p in zip(results, holm([r['p_two_sided'] for r in results])):
        row.update(p_holm=p, significant=p < .05)
    additional = []
    if all(('aitr_raw_gate', s) in indexed for s in seeds):
        additional.append(comparison('RIVER vs AITR + Qwen (Gate)', 'river', 'aitr_raw_gate'))
    methods = []
    for method in sorted({m for m, _ in indexed}):
        if all((method, s) in indexed for s in seeds):
            values = [indexed[(method, s)]['accuracy'] for s in seeds]
            methods.append(dict(method=method, n=len(seeds), mean=float(np.mean(values)), std=float(np.std(values, ddof=1))))
    return dict(dataset='NewsCLIPpings test', metric='Accuracy (%)', seeds=seeds,
                protocol=dict(test='two-sided paired t-test', holm_family_size=4,
                              bootstrap='individual 95% paired seed percentile intervals',
                              additional_comparisons='unadjusted paired t-tests',
                              bootstrap_resamples=bootstrap_resamples, random_seed=random_seed),
                methods=methods, comparisons=results, additional_comparisons=additional)


def save_report(report, output, plot=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'statistics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (output/'comparisons.csv').open('w', newline='') as handle:
        fields = ('comparison', 'delta_pp', 'p_two_sided', 'p_holm', 'bootstrap_low_pp', 'bootstrap_high_pp')
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report['comparisons']:
            writer.writerow({**{k: row[k] for k in fields[:4]},
                             'bootstrap_low_pp': row['bootstrap_95_ci_pp'][0],
                             'bootstrap_high_pp': row['bootstrap_95_ci_pp'][1]})
    if plot:
        plot_comparisons(report, output)


def plot_comparisons(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['CPRL vs AITR\n+ Pred.', 'KGPR vs Qwen\n+ Pred.',
              'RIVER vs CLIP-FT\n+ Qwen (Fixed)', 'RIVER vs CLIP-FT\n+ Qwen (Gate)']
    with plt.rc_context({'font.size': 7.2, 'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(3.5, 2.45))
        fig.subplots_adjust(left=.46, right=.84, bottom=.22, top=.87)
        ax.axvline(0, color='#777777', linestyle='--', linewidth=.8)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e7e7e7', linewidth=.5)
        for y, row, color in zip(range(3, -1, -1), report['comparisons'], ['#0072B2', '#D55E00', '#009E73', '#CC79A7']):
            low, high = row['bootstrap_95_ci_pp']
            mean = row['delta_pp']
            ax.hlines(y, low, high, color=color, linewidth=1.2)
            ax.vlines([low, high], y-.06, y+.06, color=color, linewidth=1)
            ax.plot(mean, y, 'o', color=color, markersize=3.6)
            ax.annotate(f'{mean:+.2f}', (mean, y), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=6.8)
            ax.text(1.08, y, f"{row['p_holm']:.3f}", transform=ax.get_yaxis_transform(), va='center', fontsize=7)
        ax.text(1.08, .91, 'Holm p', transform=ax.transAxes, va='bottom', fontsize=7)
        ax.set_yticks(range(3, -1, -1), labels)
        ax.tick_params(axis='y', length=0, pad=7)
        ax.set_ylim(-.55, 3.65)
        ax.set_xlabel('Accuracy gain (percentage points)', labelpad=6)
        for spine in ('top', 'left', 'right'):
            ax.spines[spine].set_visible(False)
        for suffix in ('pdf', 'png', 'svg'):
            fig.savefig(Path(output)/f'news_significance_forest.{suffix}', dpi=400, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
