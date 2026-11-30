"""Protocol A (main-line clean probe applied unchanged, valid split, 7 original conditions) for the joint features of
visual_bench_predft s0 / s1, next to frozen and e2pred (visual_bench_random weights) computed in the same apply_a run, and to
the visual_bench_probe experiment's frozen / e2pred (visual_bench_e2 weights) numbers. Scene-mean position error (px) with
scene bootstrap 95 % CI; the corrupted valid frames are identical to the probe experiment's (sha256 check).

    python scripts/analyze_predft_probe_a.py --cells outputs/visual_bench_predft_probe --probe_run outputs/visual_bench_probe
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cells', default='outputs/visual_bench_predft_probe'); ap.add_argument('--probe_run', default='outputs/visual_bench_probe')
    a = ap.parse_args()
    cells, probe = Path(a.cells), Path(a.probe_run)
    assert (cells/'DONE').exists()
    out, rows, md = {}, [], ['# Protocol A on valid (main-line clean probe applied unchanged), position error px, scene mean [scene-bootstrap 95 % CI]', '']
    arms_new = None
    for v in CONDS:
        c = json.loads((cells/f'{v}.json').read_text()); p = json.loads((probe/'cells'/f'{v}.json').read_text())
        same = c['corrupted_frames_sha256'] == p['corrupted_frames_sha256']['valid']
        out[v] = {'frames_identical_to_probe_experiment': same, 'arms': {}}
        arms_new = arms_new or list(c['arms'])
        for name, r in c['arms'].items():
            e = r['A']['valid']; m, lo, hi = boot(e['pos_err_per_scene'])
            out[v]['arms'][name] = {'pos_err_scene_mean': m, 'ci': [lo, hi], 'pos_err_frame_mean': e['pos_err'], 'angle_err': e['angle_err'], 'n_scenes': len(e['scenes']), 'source': str(cells)}
            rows.append({'condition': v, 'arm': name, 'source': 'predft_probe', 'pos_err_scene_mean': m, 'ci_lo': lo, 'ci_hi': hi, 'frames_identical': same})
        for name in ('frozen', 'e2pred_s0', 'e2pred_s1'):
            e = p['arms'][name]['A']['valid']; m, lo, hi = boot(e['pos_err_per_scene'])
            out[v]['arms'][name + '_probe_run'] = {'pos_err_scene_mean': m, 'ci': [lo, hi], 'pos_err_frame_mean': e['pos_err'], 'source': str(probe)}
            rows.append({'condition': v, 'arm': name + '_probe_run', 'source': 'probe_experiment', 'pos_err_scene_mean': m, 'ci_lo': lo, 'ci_hi': hi, 'frames_identical': same})
    names = arms_new + ['frozen_probe_run', 'e2pred_s0_probe_run', 'e2pred_s1_probe_run']
    md += ['| condition | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for v in CONDS:
        md.append(f'| {v} | ' + ' | '.join(f"{out[v]['arms'][n]['pos_err_scene_mean']:.2f} [{out[v]['arms'][n]['ci'][0]:.2f}, {out[v]['arms'][n]['ci'][1]:.2f}]" for n in names) + ' |')
    md += ['', 'Deltas (scene mean, px): joint − frozen, joint − e2pred (visual_bench_random weights, same seed), per seed', '',
           '| condition | joint_s0 − frozen | joint_s1 − frozen | joint_s0 − e2pred_rand_s0 | joint_s1 − e2pred_rand_s1 |', '|---|---|---|---|---|']
    for v in CONDS:
        g = out[v]['arms']
        out[v]['deltas'] = {'joint_s0_minus_frozen': g['joint_s0']['pos_err_scene_mean'] - g['frozen']['pos_err_scene_mean'],
                            'joint_s1_minus_frozen': g['joint_s1']['pos_err_scene_mean'] - g['frozen']['pos_err_scene_mean'],
                            'joint_s0_minus_e2pred_rand_s0': g['joint_s0']['pos_err_scene_mean'] - g['e2pred_rand_s0']['pos_err_scene_mean'],
                            'joint_s1_minus_e2pred_rand_s1': g['joint_s1']['pos_err_scene_mean'] - g['e2pred_rand_s1']['pos_err_scene_mean']}
        md.append(f'| {v} | ' + ' | '.join(f'{x:+.2f}' for x in out[v]['deltas'].values()) + ' |')
    md += ['', 'frozen (this run) vs frozen (probe experiment) checks the pipeline: ' + '; '.join(f"{v} {out[v]['arms']['frozen']['pos_err_scene_mean']:.3f} vs {out[v]['arms']['frozen_probe_run']['pos_err_scene_mean']:.3f}" for v in CONDS),
           'frames identical to the probe experiment: ' + str({v: out[v]['frames_identical_to_probe_experiment'] for v in CONDS})]
    (cells/'table_A.md').write_text('\n'.join(md) + '\n'); (cells/'table_A.json').write_text(json.dumps(out, indent=1))
    with (cells/'table_A.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
