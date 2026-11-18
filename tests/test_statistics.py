"""Verify matched-seed inference, exact intervals, and local prediction loading."""
import csv
import itertools
import json

import numpy as np
import pytest
from scipy.stats import ttest_rel

from river.statistics import COMPARISONS, bootstrap_interval, compare, holm, read_scores, save_report, scores_from_predictions


def scores():
    methods = {m for _, a, b in COMPARISONS for m in (a, b)}
    return [dict(method=m, seed=seed, accuracy=80+i+(i%2)*.2+(1 if m=='river' else 0), samples=None)
            for m in methods for i, seed in enumerate([11, 22, 33, 44])]


def test_holm_restores_input_order_and_monotonicity():
    assert holm([.03, .001, .04, .01]) == pytest.approx([.06, .004, .06, .03])


def test_exact_bootstrap_matches_all_ordered_resamples():
    differences = [-2., 1., 3., 5.]
    means = np.sort([np.mean(x) for x in itertools.product(differences, repeat=4)])
    expected = [means[int(np.ceil(q*len(means)))-1] for q in [.025, .975]]
    interval, method = bootstrap_interval(differences, samples=100)
    assert interval == pytest.approx(expected)
    assert method.startswith('exact')
    with pytest.raises(ValueError, match='sample count'):
        bootstrap_interval([.1, .2], samples=100)


def test_four_tests_use_one_seed_set_and_one_holm_family(tmp_path):
    rows = scores()
    # Change one method's per-seed outcomes to create a nonconstant paired delta.
    for i, row in enumerate(r for r in rows if r['method']=='cprl'):
        row['accuracy'] += [.1, .4, -.1, .2][i]
    report = compare(rows)
    assert report['seeds'] == [11, 22, 33, 44]
    expected = ttest_rel([r['accuracy'] for r in rows if r['method']=='cprl'],
                        [r['accuracy'] for r in rows if r['method']=='aux_predicate']).pvalue
    assert report['comparisons'][0]['p_two_sided'] == pytest.approx(expected)
    assert [r['p_holm'] for r in report['comparisons']] == pytest.approx(
        holm([r['p_two_sided'] for r in report['comparisons']]))
    assert report['comparisons'][1]['p_two_sided'] == 1
    save_report(report, tmp_path)
    assert json.loads((tmp_path/'statistics.json').read_text())['protocol']['holm_family_size'] == 4
    with pytest.raises(ValueError, match='complete seed set'):
        compare(rows[:-1])
    with pytest.raises(ValueError, match='Missing seeds'):
        compare(rows, seeds=[11, 99])
    with pytest.raises(ValueError, match='Duplicate'):
        compare(rows+[rows[0]])


def test_local_prediction_mapping_aligns_ids_labels_and_threshold(tmp_path):
    entries = []
    for name, rows in [('first', [{'id':'a','label':0,'ooc_probability':.5},
                                {'id':'b','label':1,'ooc_probability':.8}]),
                       ('second', [{'id':'b','label':1,'branch':.2},
                                   {'id':'a','label':0,'branch':.3}])]:
        (tmp_path/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        entries.append(dict(method=name, seed=11, path=f'{name}.jsonl',
                            probability_column='branch' if name=='second' else ''))
    mapping = tmp_path/'paths.csv'
    with mapping.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader(); writer.writerows(entries)
    result = scores_from_predictions(mapping)
    assert [r['accuracy'] for r in result] == [100, 50]
    assert [r['samples'] for r in result] == [2, 2]
    (tmp_path/'second.jsonl').write_text(json.dumps({'id':'c','label':1,'branch':.2})+'\n')
    with pytest.raises(ValueError, match='IDs or labels differ'):
        scores_from_predictions(mapping)


def test_csv_scope_and_cli_report(tmp_path, monkeypatch, capsys):
    from river.cli import main
    path = tmp_path/'scores.csv'
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['method','seed','accuracy','samples','scope'])
        writer.writeheader()
        writer.writerows({**r, 'scope':'test'} for r in scores())
        writer.writerow(dict(method='river', seed=11, accuracy=1, samples=100, scope='verite_full'))
    assert len(read_scores(path)) == len(scores())
    monkeypatch.setattr('sys.argv', ['river','statistics','--scores',str(path),'--output',str(tmp_path/'report')])
    main()
    assert 'Holm p=' in capsys.readouterr().out
    assert (tmp_path/'report/comparisons.csv').exists()


def test_optional_plot(tmp_path):
    pytest.importorskip('matplotlib')
    save_report(compare(scores()), tmp_path, plot=True)
    assert all((tmp_path/f'news_significance_forest.{suffix}').stat().st_size > 0 for suffix in ('pdf','png','svg'))
