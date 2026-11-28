"""Protocols A (main-line clean probe applied unchanged) and B (probe re-fitted per arm x condition) on the valid split, 7 original
conditions, for the bisim / bisim_norho features of visual_bench_bisim s0 / s1 next to frozen, e2pred (visual_bench_random weights)
and joint (visual_bench_predft weights) computed in the same fit_ab run (outputs/visual_bench_bisim_probe), with the probe
experiment's frozen numbers (outputs/visual_bench_probe) as the pipeline check. Scene-mean position error (px), scene bootstrap 95 % CI.

    python scripts/analyze_bisim_probe.py --cells outputs/visual_bench_bisim_probe --probe_run outputs/visual_bench_probe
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', default='outputs/visual_bench_bisim_probe'); ap.add_argument('--probe_run', default='outputs/visual_bench_probe')
    a = ap.parse_args()
    cells, probe = Path(a.cells), Path(a.probe_run)
    assert (cells/'DONE').exists()
    out, rows, names = {}, [], None
    for v in CONDS:
        c = json.loads((cells/f'{v}.json').read_text()); p = json.loads((probe/'cells'/f'{v}.json').read_text())
        same = {s: c['corrupted_frames_sha256'][s] == p['corrupted_frames_sha256'][s] for s in ('fit', 'heldout', 'valid')}
        out[v] = {'frames_identical_to_probe_experiment': same, 'arms': {}, 'seconds': c['seconds']}
        names = names or list(c['arms'])
        for name, r in c['arms'].items():
            out[v]['arms'][name] = {}
            for proto in ('A', 'B'):
                e = r[proto]['valid']; m, lo, hi = boot(e['pos_err_per_scene'])
                out[v]['arms'][name][proto] = {'pos_err_scene_mean': m, 'ci': [lo, hi], 'pos_err_frame_mean': e['pos_err'], 'angle_err': e['angle_err'], 'n_scenes': len(e['scenes'])}
                rows.append({'condition': v, 'arm': name, 'protocol': proto, 'pos_err_scene_mean': m, 'ci_lo': lo, 'ci_hi': hi, 'angle_err': e['angle_err'],
                             'fit_val_pos_err': r['fit_report']['val_pos_err'] if proto == 'B' else '', 'frames_identical': all(same.values())})
            out[v]['arms'][name]['fit_report'] = {k: r['fit_report'][k] for k in ('val_pos_err', 'val_angle_err', 'n_traj', 'epochs')}
        for proto in ('A', 'B'):
            e = p['arms']['frozen'][proto]['valid']; m, lo, hi = boot(e['pos_err_per_scene'])
            out[v]['arms'].setdefault('frozen_probe_run', {})[proto] = {'pos_err_scene_mean': m, 'ci': [lo, hi], 'pos_err_frame_mean': e['pos_err']}
    md = []
    for proto, title in (('A', 'Protocol A on valid (main-line clean probe applied unchanged)'), ('B', 'Protocol B on valid (probe re-fitted per arm x condition on the fit split)')):
        md += [f'# {title}, position error px, scene mean [scene-bootstrap 95 % CI]', '', '| condition | ' + ' | '.join(names + ['frozen_probe_run']) + ' |', '|---|' + '---|' * (len(names) + 1)]
        for v in CONDS:
            g = out[v]['arms']
            md.append(f'| {v} | ' + ' | '.join(f"{g[n][proto]['pos_err_scene_mean']:.2f} [{g[n][proto]['ci'][0]:.2f}, {g[n][proto]['ci'][1]:.2f}]" for n in names + ['frozen_probe_run']) + ' |')
        dn = [n for n in names if n != 'frozen']
        md += ['', f'Protocol {proto} deltas vs frozen (scene mean, px; negative = lower error than frozen)', '', '| condition | ' + ' | '.join(f'{n} − frozen' for n in dn) + ' |', '|---|' + '---|' * len(dn)]
        for v in CONDS:
            g = out[v]['arms']
            out[v].setdefault('deltas_vs_frozen', {})[proto] = {n: g[n][proto]['pos_err_scene_mean'] - g['frozen'][proto]['pos_err_scene_mean'] for n in dn}
            md.append(f'| {v} | ' + ' | '.join(f"{out[v]['deltas_vs_frozen'][proto][n]:+.2f}" for n in dn) + ' |')
        md.append('')
    pairs = [(f'bisim_s{s}', f'joint_s{s}') for s in (0, 1)] + [(f'bisim_norho_s{s}', f'joint_s{s}') for s in (0, 1)] + [(f'bisim_s{s}', f'bisim_norho_s{s}') for s in (0, 1)]
    pairs = [(x, y) for x, y in pairs if x in names and y in names]
    if pairs:
        md += ['Deltas between arms (scene mean, px), protocol A / protocol B', '', '| condition | ' + ' | '.join(f'{x} − {y}' for x, y in pairs) + ' |', '|---|' + '---|' * len(pairs)]
        for v in CONDS:
            g = out[v]['arms']
            out[v]['deltas_pairs'] = {f'{x}_minus_{y}': {pr: g[x][pr]['pos_err_scene_mean'] - g[y][pr]['pos_err_scene_mean'] for pr in ('A', 'B')} for x, y in pairs}
            md.append(f'| {v} | ' + ' | '.join(f"{out[v]['deltas_pairs'][f'{x}_minus_{y}']['A']:+.2f} / {out[v]['deltas_pairs'][f'{x}_minus_{y}']['B']:+.2f}" for x, y in pairs) + ' |')
        md.append('')
    md += ['frozen (this run) vs frozen (probe experiment), A / B: ' + '; '.join(f"{v} {out[v]['arms']['frozen']['A']['pos_err_scene_mean']:.3f} vs {out[v]['arms']['frozen_probe_run']['A']['pos_err_scene_mean']:.3f} / "
                                                                                 f"{out[v]['arms']['frozen']['B']['pos_err_scene_mean']:.3f} vs {out[v]['arms']['frozen_probe_run']['B']['pos_err_scene_mean']:.3f}" for v in CONDS),
           'frames identical to the probe experiment (fit / heldout / valid): ' + str({v: out[v]['frames_identical_to_probe_experiment'] for v in CONDS}),
           'seconds per condition: ' + str({v: out[v]['seconds'] for v in CONDS})]
    (cells/'table_AB.md').write_text('\n'.join(md) + '\n'); (cells/'table_AB.json').write_text(json.dumps(out, indent=1))
    with (cells/'table_AB.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
