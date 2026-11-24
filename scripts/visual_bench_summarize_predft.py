"""Stand-alone `summarize` for visual_bench runs whose frozen rows come from a reference run (predft / joint / predft_lowlr).

Identical to `rswm.visual_bench.summarize` (same protocol hash check, same results.json / summary.txt / comparison.png /
verification.json / DONE) except that the reference run's tasks.json is compared with
`rswm.visual_bench_compare.tasks_equivalent` (task definition exact, derived float metrics atol 1e-6) instead of `==`,
and `results.json['baseline_reference']` records the comparison report. Written 2026-11-24 because visual_bench.py is
hash-locked by the running protocols and the reference file differs in one derived float's last digit (see the module).

    python scripts/visual_bench_summarize_predft.py --config configs/experiment/visual_bench_predft_s0.yaml
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from rswm.pilot import save_json
from rswm.visual_bench import checked, envs, settings
from rswm.visual_bench_compare import tasks_equivalent


def summarize(c, root):
    checked(c, root)
    active = envs(c)
    assert all((root/'pusht'/f'DONE_{i}').exists() for i in range(2)) and ('wall' not in active or (root/'wall/DONE').exists())
    push = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    w = json.loads((root/'wall/controls.json').read_text()) if 'wall' in active else []
    groups = {env: {} for env in active}
    assert 'baseline' not in c['arms'], 'this script is only for runs that take frozen rows from a reference run'
    ref = Path(c['baseline_reference'])
    ours = json.loads((root/'pusht/tasks.json').read_text()); theirs = json.loads((ref/'pusht/tasks.json').read_text())
    comparison = tasks_equivalent(ours, theirs)
    assert json.loads((root/'pusht/layouts.json').read_text()) == json.loads((ref/'pusht/layouts.json').read_text())
    ref_rows = [r for r in sum([json.loads((ref/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], []) if r['arm'] == 'baseline']
    assert {r['precision'] for r in ref_rows} == {r['precision'] for r in push}
    push_all = push + [r for r in ref_rows if r['condition'] in c['pusht_conditions']]
    reference = {'path': str(ref), 'baseline_controls': len(ref_rows), 'tasks_identical': comparison['exact'],
                 'tasks_equivalent': comparison, 'layouts_identical': True, 'summarize_script': 'scripts/visual_bench_summarize_predft.py'}
    lines = ['Visual challenge suite v1 completed.', 'PushT: mean final overlap (%); Wall: mean h1/3/5/9 position error (lower is better).']
    for env, rows, conditions in [(e, r, c[e+'_conditions']) for e, r in [('pusht', push), ('wall', w)] if e in active]:
        n = len(ours['tasks']) if env == 'pusht' else c['wall_test']
        assert len(rows) == len({(r['id'], r['condition'], r['arm']) for r in rows}) == n*len(conditions)*len(c['arms'])
        pool = push_all if env == 'pusht' else rows
        arms_all = c['arms'] + (['baseline'] if env == 'pusht' else [])
        for condition in conditions:
            groups[env][condition] = {}
            for arm in arms_all:
                rr = sorted([r for r in pool if r['condition'] == condition and r['arm'] == arm], key=lambda r: r['id'])
                bb = sorted([r for r in pool if r['condition'] == condition and r['arm'] == 'baseline'], key=lambda r: r['id'])
                assert len(rr) == n and [r['id'] for r in rr] == [r['id'] for r in bb]
                if env == 'pusht':
                    values = np.array([r['final']['coverage'] for r in rr])*100
                    base = np.array([r['final']['coverage'] for r in bb])*100
                    g = {'mean_overlap': float(values.mean()), 'pose_success': sum(r['final']['success'] for r in rr),
                         'held_success': sum(r['held']['success'] for r in rr), 'coverage95': sum(r['final']['coverage_success'] for r in rr),
                         'mean_gain_pp': float((values-base).mean()), 'improved_tasks': int((values > base).sum()),
                         'mean_realized_occlusion': float(np.mean([np.mean(r['occluded_fractions']) for r in rr]))}
                else:
                    error = np.array([r['position_errors'] for r in rr]); be = np.array([r['position_errors'] for r in bb])
                    values = error[:, [0, 2, 4, 8]].mean(1); base = be[:, [0, 2, 4, 8]].mean(1)
                    g = {'mean_position_error': float(values.mean()), 'error_by_horizon': error.mean(0).tolist(),
                         'paired_error_change': float((values-base).mean()), 'improved_trajectories': int((values < base).sum()),
                         'one_step_position_error': float(np.mean([r['one_step_position_mean'] for r in rr])),
                         'input_feature_mse': float(np.mean([r['input_feature_mse'] for r in rr]))}
                if arm == 'baseline':
                    g['from_reference'] = reference['path']
                groups[env][condition][arm] = g
            metric = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
            lines.append(env+' '+condition+': '+', '.join(f"{a}={groups[env][condition][a][metric]:.3f}" for a in arms_all))
    groups['baseline_reference'] = reference
    save_json(root/'results.json', groups)
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(active), 1, figsize=(11, 4*len(active)), squeeze=False)
    for ax, env in zip(axes[:, 0], active):
        conditions = c[env+'_conditions']; x = np.arange(len(conditions))
        key = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
        plot_arms = c['arms'] + (['baseline'] if env == 'pusht' else [])
        width = .8/len(plot_arms)
        for j, arm in enumerate(plot_arms):
            ax.bar(x+(j-(len(plot_arms)-1)/2)*width, [groups[env][v][arm][key] for v in conditions], width*.96, label=arm + (' (reference run)' if arm == 'baseline' else ''))
        ax.set_xticks(x, conditions); ax.set_title(env+' — '+('six paired tasks; higher is better' if env == 'pusht' else '30 held-out trajectories; lower is better'))
        ax.set_ylabel('Final block overlap (%)' if env == 'pusht' else 'Mean position error'); ax.grid(axis='y', alpha=.2); ax.legend()
    fig.suptitle('Visual robustness pilot: fixed predictors; one adapter training seed')
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    save_json(root/'verification.json', {'pusht_controls': len(push), 'wall_rollouts': len(w),
        'hashes_verified': True, 'duplicate_combinations': False, 'training_seed_count': 1,
        'tasks_equivalent_not_identical': not comparison['exact']})
    (root/'DONE').write_text(f'Environments {active} and complete benchmark matrix finished.\n')
    print('\n'.join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    args = ap.parse_args(); c, root = settings(args.config)
    try:
        summarize(c, root)
    except Exception:
        if root.exists():
            (root/'FAILED_summarize_tolerant.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
