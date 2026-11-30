"""Protocol A on valid, 7 original conditions, for the v3 split-learning-rate arms (outputs/visual_bench_bisim_v3_probe, apply_a) next to the
probe experiment's frozen numbers (outputs/visual_bench_probe) and the v2 bisim / bisim_norho cells (outputs/visual_bench_bisim_v2_probe_r2,
fit_ab, protocol A part). Valid-frame sha256 checked across the three runs. Scene-mean position error (px), scene bootstrap 95 % CI; the
pre-registered quantity: bisim_split vs joint_split relative error change on static_t / texture (>= 10 % decrease per seed).

    python scripts/analyze_bisim_probe_v3.py --cells outputs/visual_bench_bisim_v3_probe --v2_cells outputs/visual_bench_bisim_v2_probe_r2 --probe_run outputs/visual_bench_probe
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

CONDS = ['clean', 'static_t', 'moving_t', 'clutter', 'texture', 'blur', 'composed']
V3 = ['joint_split', 'bisim_split', 'bisim_split_norho']


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def stat(e):
    m, lo, hi = boot(e['pos_err_per_scene'])
    return {'pos_err_scene_mean': m, 'ci': [lo, hi], 'pos_err_frame_mean': e['pos_err'], 'angle_err': e['angle_err'], 'n_scenes': len(e['scenes'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', default='outputs/visual_bench_bisim_v3_probe'); ap.add_argument('--v2_cells', default='outputs/visual_bench_bisim_v2_probe_r2')
    ap.add_argument('--probe_run', default='outputs/visual_bench_probe')
    a = ap.parse_args()
    cells, v2, probe = Path(a.cells), Path(a.v2_cells), Path(a.probe_run)
    assert (cells/'DONE').exists() and (v2/'DONE').exists()
    out, rows, names = {}, [], None
    for v in CONDS:
        c = json.loads((cells/f'{v}.json').read_text()); c2 = json.loads((v2/f'{v}.json').read_text()); p = json.loads((probe/'cells'/f'{v}.json').read_text())
        assert c['protocol'] == 'A' and c['split'] == 'valid'
        same = c['corrupted_frames_sha256'] == c2['corrupted_frames_sha256']['valid'] == p['corrupted_frames_sha256']['valid']
        assert same, v
        arms = {'frozen': p['arms']['frozen']}
        arms.update({k: c2['arms'][k] for k in c2['arms']})
        arms.update(c['arms'])
        names = names or list(arms)
        out[v] = {'valid_frames_identical_across_runs': same, 'arms': {}, 'seconds_v3': c['seconds']}
        for name, r in arms.items():
            e = stat(r['A']['valid'])
            e['source'] = 'probe_run' if name == 'frozen' else ('v3' if name in c['arms'] else 'v2_fit_ab'); e['weights_sha256'] = r.get('weights_sha256')
            out[v]['arms'][name] = e
            rows.append({'condition': v, 'arm': name, 'source': e['source'], 'protocol': 'A', 'pos_err_scene_mean': e['pos_err_scene_mean'], 'ci_lo': e['ci'][0], 'ci_hi': e['ci'][1], 'angle_err': e['angle_err']})
    md = ['# Protocol A on valid (main-line clean probe applied unchanged), position error px, scene mean [scene-bootstrap 95 % CI]; frozen = probe experiment, *_v2 = v2 fit_ab run (protocol A part), split arms = this run', '',
          '| condition | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for v in CONDS:
        g = out[v]['arms']
        md.append(f'| {v} | ' + ' | '.join(f"{g[n]['pos_err_scene_mean']:.2f} [{g[n]['ci'][0]:.2f}, {g[n]['ci'][1]:.2f}]" for n in names) + ' |')
    dn = [n for n in names if n != 'frozen']
    md += ['', 'Protocol A deltas vs frozen (scene mean, px; negative = lower error than frozen)', '', '| condition | ' + ' | '.join(f'{n} − frozen' for n in dn) + ' |', '|---|' + '---|' * len(dn)]
    for v in CONDS:
        g = out[v]['arms']
        out[v]['deltas_vs_frozen'] = {n: g[n]['pos_err_scene_mean'] - g['frozen']['pos_err_scene_mean'] for n in dn}
        md.append(f'| {v} | ' + ' | '.join(f"{out[v]['deltas_vs_frozen'][n]:+.2f}" for n in dn) + ' |')
    pairs = [(f'{k}_s{s}', f'joint_split_s{s}') for k in ('bisim_split', 'bisim_split_norho') for s in (0, 1)] + [(f'bisim_split_s{s}', f'bisim_split_norho_s{s}') for s in (0, 1)] \
        + [(f'bisim_split_s{s}', f'bisim_v2_s{s}') for s in (0, 1)] + [(f'bisim_split_norho_s{s}', f'bisim_norho_v2_s{s}') for s in (0, 1)]
    pairs = [(x, y) for x, y in pairs if x in names and y in names]
    md += ['', 'Deltas between arms, protocol A: px (relative change of the scene-mean error, %)', '', '| condition | ' + ' | '.join(f'{x} − {y}' for x, y in pairs) + ' |', '|---|' + '---|' * len(pairs)]
    for v in CONDS:
        g = out[v]['arms']
        out[v]['deltas_pairs'] = {f'{x}_minus_{y}': {'px': g[x]['pos_err_scene_mean'] - g[y]['pos_err_scene_mean'], 'relative_percent': 100 * (g[x]['pos_err_scene_mean'] / g[y]['pos_err_scene_mean'] - 1)} for x, y in pairs}
        md.append(f'| {v} | ' + ' | '.join(f"{out[v]['deltas_pairs'][f'{x}_minus_{y}']['px']:+.2f} ({out[v]['deltas_pairs'][f'{x}_minus_{y}']['relative_percent']:+.1f} %)" for x, y in pairs) + ' |')
    rule = {}
    for k in ('bisim_split', 'bisim_split_norho'):
        for s in (0, 1):
            key = f'{k}_s{s}_minus_joint_split_s{s}'
            if key in out['static_t']['deltas_pairs']:
                rule[f'{k}_s{s}'] = {v: out[v]['deltas_pairs'][key]['relative_percent'] for v in ('static_t', 'texture')}
    md += ['', 'Pre-registered quantity: relative change of the protocol-A error of bisim_split(_norho) vs joint_split on static_t / texture per seed (a decrease >= 10 % on both conditions in both seeds = "shrank the static directions"):',
           '', '| arm, seed | static_t | texture | both <= -10 % |', '|---|---|---|---|']
    for k, d in rule.items():
        md.append(f"| {k} | {d['static_t']:+.1f} % | {d['texture']:+.1f} % | {all(x <= -10 for x in d.values())} |")
    md += ['', 'valid frames identical across the three runs: ' + str({v: out[v]['valid_frames_identical_across_runs'] for v in CONDS}),
           'v3 seconds per condition: ' + str({v: out[v]['seconds_v3'] for v in CONDS})]
    (cells/'table_A.md').write_text('\n'.join(md) + '\n'); (cells/'table_A.json').write_text(json.dumps({'cells': out, 'rule_static_directions': rule}, indent=1))
    with (cells/'table_A.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
