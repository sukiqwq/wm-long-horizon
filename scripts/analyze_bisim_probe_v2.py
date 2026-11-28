"""Protocols A and B on valid, 7 original conditions, for the v2 bisim / bisim_norho features (outputs/visual_bench_bisim_v2_probe, the
only arms run in v2) next to the v1 fit_ab cells (frozen, e2pred, joint, bisim v1: outputs/visual_bench_bisim_probe) and the probe
experiment's frozen numbers (outputs/visual_bench_probe; the frozen reference, as specified for v2). Frames sha256 checked across the
three runs. Scene-mean position error (px), scene bootstrap 95 % CI.

    python scripts/analyze_bisim_probe_v2.py --cells outputs/visual_bench_bisim_v2_probe --v1_cells outputs/visual_bench_bisim_probe --probe_run outputs/visual_bench_probe
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

CONDS = ['clean', 'static_t', 'moving_t', 'clutter', 'texture', 'blur', 'composed']


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def stat(e):
    m, lo, hi = boot(e['pos_err_per_scene'])
    return {'pos_err_scene_mean': m, 'ci': [lo, hi], 'pos_err_frame_mean': e['pos_err'], 'angle_err': e['angle_err'], 'n_scenes': len(e['scenes'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', default='outputs/visual_bench_bisim_v2_probe'); ap.add_argument('--v1_cells', default='outputs/visual_bench_bisim_probe')
    ap.add_argument('--probe_run', default='outputs/visual_bench_probe')
    a = ap.parse_args()
    cells, v1, probe = Path(a.cells), Path(a.v1_cells), Path(a.probe_run)
    assert (cells/'DONE').exists() and (v1/'DONE').exists()
    out, rows, names = {}, [], None
    for v in CONDS:
        c = json.loads((cells/f'{v}.json').read_text()); c1 = json.loads((v1/f'{v}.json').read_text()); p = json.loads((probe/'cells'/f'{v}.json').read_text())
        same = {s: c['corrupted_frames_sha256'][s] == c1['corrupted_frames_sha256'][s] == p['corrupted_frames_sha256'][s] for s in ('fit', 'heldout', 'valid')}
        assert all(same.values()), (v, same)
        arms = {'frozen': p['arms']['frozen']}
        arms.update({k: c1['arms'][k] for k in c1['arms'] if k != 'frozen'})
        arms.update(c['arms'])
        names = names or list(arms)
        out[v] = {'frames_identical_across_runs': same, 'arms': {}, 'seconds_v2': c['seconds'], 'frozen_v1_fit_ab': {pr: stat(c1['arms']['frozen'][pr]['valid']) for pr in ('A', 'B')}}
        for name, r in arms.items():
            out[v]['arms'][name] = {pr: stat(r[pr]['valid']) for pr in ('A', 'B')}
            out[v]['arms'][name]['fit_report'] = {k: r['fit_report'][k] for k in ('val_pos_err', 'val_angle_err', 'n_traj', 'epochs')}
            out[v]['arms'][name]['source'] = 'probe_run' if name == 'frozen' else ('v2' if name in c['arms'] else 'v1_fit_ab')
            for pr in ('A', 'B'):
                e = out[v]['arms'][name][pr]
                rows.append({'condition': v, 'arm': name, 'source': out[v]['arms'][name]['source'], 'protocol': pr, 'pos_err_scene_mean': e['pos_err_scene_mean'], 'ci_lo': e['ci'][0], 'ci_hi': e['ci'][1],
                             'angle_err': e['angle_err'], 'fit_val_pos_err': r['fit_report']['val_pos_err'] if pr == 'B' else ''})
    md = []
    for proto, title in (('A', 'Protocol A on valid (main-line clean probe applied unchanged)'), ('B', 'Protocol B on valid (probe re-fitted per arm x condition on the fit split)')):
        md += [f'# {title}, position error px, scene mean [scene-bootstrap 95 % CI]; frozen = probe experiment, e2pred / joint / bisim v1 = v1 fit_ab run, *_v2 = this run', '',
               '| condition | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
        for v in CONDS:
            g = out[v]['arms']
            md.append(f'| {v} | ' + ' | '.join(f"{g[n][proto]['pos_err_scene_mean']:.2f} [{g[n][proto]['ci'][0]:.2f}, {g[n][proto]['ci'][1]:.2f}]" for n in names) + ' |')
        dn = [n for n in names if n != 'frozen']
        md += ['', f'Protocol {proto} deltas vs frozen (probe experiment; scene mean, px; negative = lower error than frozen)', '', '| condition | ' + ' | '.join(f'{n} − frozen' for n in dn) + ' |', '|---|' + '---|' * len(dn)]
        for v in CONDS:
            g = out[v]['arms']
            out[v].setdefault('deltas_vs_frozen', {})[proto] = {n: g[n][proto]['pos_err_scene_mean'] - g['frozen'][proto]['pos_err_scene_mean'] for n in dn}
            md.append(f'| {v} | ' + ' | '.join(f"{out[v]['deltas_vs_frozen'][proto][n]:+.2f}" for n in dn) + ' |')
        md.append('')
    pairs = [(f'{k}_v2_s{s}', f'{k}_s{s}') for k in ('bisim', 'bisim_norho') for s in (0, 1)] + [(f'{k}_v2_s{s}', f'joint_s{s}') for k in ('bisim', 'bisim_norho') for s in (0, 1)] + [(f'bisim_v2_s{s}', f'bisim_norho_v2_s{s}') for s in (0, 1)]
    pairs = [(x, y) for x, y in pairs if x in names and y in names]
    md += ['Deltas between arms (scene mean, px), protocol A / protocol B', '', '| condition | ' + ' | '.join(f'{x} − {y}' for x, y in pairs) + ' |', '|---|' + '---|' * len(pairs)]
    for v in CONDS:
        g = out[v]['arms']
        out[v]['deltas_pairs'] = {f'{x}_minus_{y}': {pr: g[x][pr]['pos_err_scene_mean'] - g[y][pr]['pos_err_scene_mean'] for pr in ('A', 'B')} for x, y in pairs}
        md.append(f'| {v} | ' + ' | '.join(f"{out[v]['deltas_pairs'][f'{x}_minus_{y}']['A']:+.2f} / {out[v]['deltas_pairs'][f'{x}_minus_{y}']['B']:+.2f}" for x, y in pairs) + ' |')
    md += ['', 'frozen (probe experiment) vs frozen (v1 fit_ab run), A / B: ' + '; '.join(f"{v} {out[v]['arms']['frozen']['A']['pos_err_scene_mean']:.3f} vs {out[v]['frozen_v1_fit_ab']['A']['pos_err_scene_mean']:.3f} / "
                                                                                     f"{out[v]['arms']['frozen']['B']['pos_err_scene_mean']:.3f} vs {out[v]['frozen_v1_fit_ab']['B']['pos_err_scene_mean']:.3f}" for v in CONDS),
           'frames identical across the three runs (fit / heldout / valid): ' + str({v: all(out[v]['frames_identical_across_runs'].values()) for v in CONDS}),
           'v2 seconds per condition: ' + str({v: out[v]['seconds_v2'] for v in CONDS})]
    (cells/'table_AB.md').write_text('\n'.join(md) + '\n'); (cells/'table_AB.json').write_text(json.dumps(out, indent=1))
    with (cells/'table_AB.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
