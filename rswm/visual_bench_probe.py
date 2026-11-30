"""State-probe experiment for the visual benchmark: does a corruption destroy the physical-state information in the
DINO features (protocol B, probe re-fitted per arm x condition) and do the adapters pull the features back into the
clean feature space (protocol A, the main-line clean probe applied unchanged)?

    python -m rswm.visual_bench_probe prepare   --config configs/experiment/visual_bench_probe.yaml
    python -m rswm.visual_bench_probe condition --config ... --condition static_t      # one GPU job per condition
    python -m rswm.visual_bench_probe analyze   --config ...
    python -m rswm.visual_bench_probe fit_ab    --config ... --out DIR --arms name:kind:path ...   # A + B for extra arms (bisim)

Features = the adapted z that enters the predictor (196 patch tokens x 384), produced exactly as in planning
(`rswm.pusht_control.visual`: frozen DINOv2 ViT-S/14 prefix blocks[:-2] -> tail / adapter), on dataset frames of
`data/pusht_noise` on the frameskip-5 grid. Fitting frames = the main-line probe setting (`configs/eval_sets/
probe_setting.json`: n* = 1600 train trajectories from 165 scenes, all grid frames); held-out = its 100 check
trajectories (20 scenes); evaluation = the valid split (21 scenes). Every frame gets one corruption layout and one
severity, drawn once with fixed seeds, identical for every arm. Nothing here writes to the visual_bench run directories.
"""
import argparse
import hashlib
import json
import os
import pickle
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml

from rswm.pilot import save_json
from rswm.eval import probe as P

ENV = 'pusht'
SCENE_REPLAYS = 101           # train split: scene k = trajectories 101k .. 101k+100 (probe_curve.py)
COND_SHORT = {'clean': 'clean', 'static_t': 'static', 'moving_t': 'moving', 'clutter': 'clutter', 'texture': 'texture',
              'blur': 'blur', 'composed': 'composed'}


def settings(path):
    c = yaml.safe_load(Path(path).read_text())
    return c, Path(c['output'])


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def arms(c):
    """[(name, kind, seed, weight path)] — frozen first, then every adapter of every training seed."""
    out = [('frozen', 'baseline', None, str(Path(c['pusht_source']) / 'tail.pt'))]
    for seed, run in c['e2_runs'].items():
        for kind in c['adapters']:
            out.append((f'{kind}_{seed}', kind, seed, str(Path(run) / 'pusht' / kind / 'tail.pt')))
    return out


# ----------------------------------------------------------------------------- frames & layouts
def grid_frames(ds, tid, frameskip):
    return list(range(0, int(ds.seq_lengths[tid]), frameskip))


def decode(ds, tids, frameskip, tag):
    """uint8 frames (n, 224, 224, 3) on the frameskip grid of every trajectory, their states (n, D), owner index and raw frame index."""
    frames, states, owner, raw, tid_of = [], [], [], [], []
    t0 = time.monotonic()
    for k, tid in enumerate(tids):
        sel = grid_frames(ds, tid, frameskip)
        obs, _, st, _ = ds.get_frames(tid, sel)
        frames.append(np.rint(obs['visual'].permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8))
        states.append(st.float().numpy()); owner += [k] * len(sel); raw += sel; tid_of += [tid] * len(sel)
        if (k + 1) % 200 == 0:
            print(f'DECODE {tag} {k + 1}/{len(tids)} {time.monotonic() - t0:.0f}s', flush=True)
    return {'frames': np.concatenate(frames), 'states': np.concatenate(states), 'owner': np.array(owner), 'raw': np.array(raw),
            'tid': np.array(tid_of), 'tids': list(map(int, tids))}


_G = {}


def _layout_worker(i):
    from rswm.visual_bench_corruptions import make_layout
    try:
        return make_layout(_G['frames'][i], ENV, int(_G['seeds'][i]))
    except ValueError as e:
        return {'error': str(e)}


def _corrupt_worker(i):
    from rswm.visual_bench_corruptions import corrupt
    out = corrupt(_G['frames'][i], _G['layouts'][i], _G['condition'], _G['severity'][i], int(_G['raw'][i]))
    return np.clip(np.rint(np.asarray(out, dtype=np.float64)), 0, 255).astype(np.uint8)


def pool_map(fn, n, workers):
    with get_context('fork').Pool(workers) as pool:
        return pool.map(fn, range(n), chunksize=64)


def prepare(c, root):
    from datasets.pusht_dset import PushTDataset
    root.mkdir(parents=True, exist_ok=True); cache = root / 'cache'; cache.mkdir(exist_ok=True)
    start = time.monotonic()
    # 0. adapter weights: present, sha256 recorded, consistent with the training records
    record = {}
    for name, kind, seed, path in arms(c):
        entry = {'kind': kind, 'training_seed': seed, 'path': path, 'sha256': sha256(path), 'retrained_here': False}
        if seed is not None:
            tr = json.loads((Path(path).parent / 'training.json').read_text())
            entry['training_record_sha256'] = tr['checkpoint_sha256']; entry['matches_training_record'] = tr['checkpoint_sha256'] == entry['sha256']
            assert entry['matches_training_record'], name
        record[name] = entry
    record['probe_a'] = {'path': c['probe_a'], 'sha256': sha256(c['probe_a'])}
    save_json(root / 'adapters.json', record)
    # 1. frames: fitting set (main-line n* setting), held-out check set, valid split
    setting = json.loads(Path(c['fit_setting']).read_text())
    fs = int(c['frameskip'])
    sets = {'fit': ('train', [int(i) for i in setting['fit_ids']]), 'heldout': ('train', [int(i) for i in setting['check_ids']])}
    ds_val = PushTDataset(data_path=str(Path(c['pusht_data']) / 'val'))
    sets['valid'] = ('val', list(range(len(ds_val))))
    ds_train = PushTDataset(data_path=str(Path(c['pusht_data']) / 'train'))
    if c.get('smoke_fit_trajectories'):
        sets['fit'] = ('train', sets['fit'][1][: int(c['smoke_fit_trajectories'])])
        sets['heldout'] = ('train', sets['heldout'][1][: int(c['smoke_fit_trajectories'])])
    manifest = {'frameskip': fs, 'splits': {}, 'seconds': {}}
    for split, (part, tids) in sets.items():
        ds = ds_val if part == 'val' else ds_train
        d = decode(ds, tids, fs, split)
        # layouts: one per frame, seed = base + tid * 256 + grid index (grid index < 50 < 256), drawn from the CLEAN frame
        base = int(c['layout_seed']['valid' if part == 'val' else 'train'])
        gi = d['raw'] // fs
        d['layout_seed'] = base + d['tid'] * 256 + gi
        _G.update(frames=d['frames'], seeds=d['layout_seed'])
        layouts = pool_map(_layout_worker, len(d['frames']), int(c['workers']))
        ok = np.array([('error' not in l) for l in layouts])
        failures = [{'tid': int(d['tid'][i]), 'raw': int(d['raw'][i]), 'error': layouts[i]['error']} for i in np.nonzero(~ok)[0]]
        if split == 'fit':   # severity sampled once per frame with a fixed seed (equal mild / strong), same for every arm
            rng = np.random.default_rng(int(c['severity_seed']))
            severity = rng.choice(['mild', 'strong'], size=len(d['frames'])).tolist()
        else:
            severity = [c['eval_severity']] * len(d['frames'])
        keep = np.nonzero(ok)[0]
        out = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        out['layouts'] = [layouts[i] for i in keep]; out['severity'] = [severity[i] for i in keep]
        out['scene'] = (out['tid'] // SCENE_REPLAYS) if part == 'train' else out['tid']
        np.save(cache / f'frames_{split}.npy', out['frames'])
        meta = {k: v for k, v in out.items() if k != 'frames'}
        with open(cache / f'meta_{split}.pkl', 'wb') as f:
            pickle.dump(meta, f)
        manifest['splits'][split] = {'part': part, 'n_trajectories': len(tids), 'n_frames_decoded': int(len(d['frames'])),
                                     'n_frames_kept': int(len(keep)), 'layout_failures': failures, 'n_scenes': int(len(np.unique(out['scene']))),
                                     'severity': 'sampled mild/strong, seed %d' % int(c['severity_seed']) if split == 'fit' else c['eval_severity'],
                                     'severity_counts': {s: int(np.sum(np.array(out['severity']) == s)) for s in ('mild', 'strong')},
                                     'layout_seed_base': base, 'frames_sha256': hashlib.sha256(out['frames'].tobytes()).hexdigest()}
        manifest['seconds'][split] = round(time.monotonic() - start, 1)
        print('PREPARED', split, manifest['splits'][split]['n_frames_kept'], 'frames', len(failures), 'layout failures', flush=True)
    # 2. token-format check: frozen features of the clean valid frames through the main-line clean probe, our pipeline
    #    vs the main line's own encode path (authors' VWorldModel.encode_obs on the dataset transform)
    check = token_check(c, root)
    manifest['check'] = check
    save_json(root / 'prepare.json', manifest)
    assert check['abs_diff_px'] <= float(c['check_tolerance_px']), check
    (root / 'PREPARED').write_text('frames, layouts and the token-format check done\n')


def load_split(root, split, mmap=True):
    # mmap=False: read the whole file into memory (fit_ab). The cache lives on a FUSE (mergerfs) filesystem; once evicted from the
    # page cache, a memmap re-faults every page through FUSE on every pass (v1 fit_ab: ~1.7 h per condition, 89 % kernel time,
    # 2.7e7 minor faults, against ~12 min per condition in the probe experiment whose jobs ran right after `prepare`).
    frames = np.load(root / 'cache' / f'frames_{split}.npy', mmap_mode='r' if mmap else None)
    with open(root / 'cache' / f'meta_{split}.pkl', 'rb') as f:
        meta = pickle.load(f)
    return frames, meta


# ----------------------------------------------------------------------------- features
def setup(c):
    from rswm.pusht_control import DinoTail
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(c['memory_fraction']))
    base = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').cuda().eval().requires_grad_(False)
    tail = DinoTail(base).cuda().eval().requires_grad_(False)
    tail.load_state_dict(torch.load(Path(c['pusht_source']) / 'tail.pt', weights_only=True))
    return base, tail


def load_arm(initial, kind, path):
    from rswm.visual_bench import new_adapter
    tail = new_adapter(initial, kind)
    if kind != 'baseline':
        tail.load_state_dict(torch.load(path, weights_only=True))
    return tail.eval().requires_grad_(False)


@torch.inference_mode()
def features(base, tail, frames, batch=128, device='cuda'):
    """adapted z (n, 196, 384) fp16 on `device`, same pipeline as rswm.pusht_control.visual (prefix blocks[:-2] -> tail)."""
    from rswm.pusht_visual_occlusion import prefix
    out = []
    for k in range(0, len(frames), batch):
        out.append(tail(prefix(base, np.asarray(frames[k:k + batch]))).to(device=device, dtype=torch.float16))
    return torch.cat(out)


def token_check(c, root):
    from rswm.eval.rollout import load_traj_datasets, load_world_model
    base, initial = setup(c)
    probe = P.load_probe(c['probe_a'], 'cuda')
    frames, meta = load_split(root, 'valid')
    assert all(l is not None for l in meta['layouts'])
    z = features(base, initial, frames)
    ours = P.probe_error(probe, z, torch.from_numpy(meta['states']), ENV, 'cuda')
    model, cfg, _ = load_world_model(c['mainline_checkpoint'], 'latest', 'cuda')
    dsets = load_traj_datasets(cfg)
    zm, sm, _ = P.encode_dataset_frames(model, dsets['valid'], meta['tids'], int(cfg.frameskip), 10 ** 6, 'cuda')
    assert zm.shape[0] == z.shape[0] == len(meta['states']), (zm.shape, z.shape)
    main = P.probe_error(probe, zm, sm, ENV, 'cuda')
    return {'probe': c['probe_a'], 'n_frames': int(z.shape[0]), 'ours_pos_err_px': ours['pos_err'], 'ours_angle_err_rad': ours['angle_err'],
            'mainline_encode_pos_err_px': main['pos_err'], 'abs_diff_px': abs(ours['pos_err'] - main['pos_err']),
            'max_abs_feature_diff': float((zm.float().cuda() - z.float()).abs().max().item()),
            'states_equal': bool(torch.equal(sm[:, :5].float(), torch.from_numpy(meta['states'])[:, :5].float())),
            'tolerance_px': float(c['check_tolerance_px']), 'reported_mainline_floor_px': c.get('reported_mainline_floor_px')}


# ----------------------------------------------------------------------------- one condition
def per_scene(err, scene):
    """mean per scene (sorted scene ids) of a per-frame error vector."""
    ids = np.unique(scene)
    return ids.tolist(), [float(err[scene == s].mean()) for s in ids]


def evaluate(probe, z, meta):
    from rswm.eval import metrics as M
    spec = probe.spec
    pred = probe.predict(z).cpu(); true = torch.from_numpy(meta['states'])[:, [i for _, i, _ in spec]]
    e = M.state_err(pred.unsqueeze(0), true.unsqueeze(0), P.POS_PAIRS[ENV], P.ANGLE_DIMS[ENV])
    pos, ang = e['pos'][0].numpy(), e['angle'][0].numpy()
    scenes, pos_s = per_scene(pos, meta['scene']); _, ang_s = per_scene(ang, meta['scene'])
    return {'n_frames': int(len(pos)), 'pos_err': float(pos.mean()), 'pos_err_median': float(np.median(pos)), 'angle_err': float(ang.mean()),
            'scenes': scenes, 'pos_err_per_scene': pos_s, 'angle_err_per_scene': ang_s}


def condition(c, root, cond):
    assert (root / 'PREPARED').exists()
    assert cond in c['conditions'], cond
    out = root / 'cells'; out.mkdir(exist_ok=True)
    start = time.monotonic()
    data = {}
    for split in ('fit', 'heldout', 'valid'):
        frames, meta = load_split(root, split)
        if cond == 'clean':
            imgs = np.asarray(frames)
        else:
            _G.update(frames=frames, layouts=meta['layouts'], condition=cond, severity=meta['severity'], raw=meta['raw'])
            imgs = np.stack(pool_map(_corrupt_worker, len(frames), int(c['workers'])))
        data[split] = (imgs, meta)
        print('CORRUPTED', cond, split, imgs.shape, round(time.monotonic() - start, 1), flush=True)
    digest = {s: hashlib.sha256(d[0].tobytes()).hexdigest() for s, d in data.items()}
    base, initial = setup(c)
    probe_a = P.load_probe(c['probe_a'], 'cuda')
    pc = c['probe']
    (root / 'cache' / 'probes_b').mkdir(exist_ok=True)
    cell = {'condition': cond, 'arms': {}, 'corrupted_frames_sha256': digest, 'fit_frames': int(len(data['fit'][0])),
            'probe_fit': pc, 'severity': {'fit': 'sampled', 'heldout': c['eval_severity'], 'valid': c['eval_severity']}}
    for name, kind, seed, path in arms(c):
        tick = time.monotonic()
        tail = load_arm(initial, kind, path)
        z_fit = features(base, tail, data['fit'][0])
        z_held = features(base, tail, data['heldout'][0]); z_val = features(base, tail, data['valid'][0])
        meta_fit = data['fit'][1]
        torch.manual_seed(int(pc['seed']))
        probe_b, report = P.fit_probe(z_fit, torch.from_numpy(meta_fit['states']), torch.from_numpy(meta_fit['owner']), P.STATE_SPEC[ENV], ENV,
                                      int(pc['epochs']), int(pc['batch_size']), float(pc['lr']), int(pc['hidden']), int(pc['patch_dim']),
                                      'cuda', int(pc['seed']), verbose=False)
        torch.save({'state_dict': probe_b.state_dict(), 'spec': P.STATE_SPEC[ENV], 'emb_dim': 384, 'hidden': int(pc['hidden']),
                    'patch_dim': int(pc['patch_dim']), 'env': ENV, 'run_dir': path, 'report': report}, root / 'cache' / 'probes_b' / f'{cond}_{name}.pt')
        res = {'kind': kind, 'training_seed': seed, 'weights_sha256': sha256(path), 'fit_report': report,
               'A': {'valid': evaluate(probe_a, z_val, data['valid'][1]), 'heldout': evaluate(probe_a, z_held, data['heldout'][1])},
               'B': {'valid': evaluate(probe_b, z_val, data['valid'][1]), 'heldout': evaluate(probe_b, z_held, data['heldout'][1])},
               'seconds': round(time.monotonic() - tick, 1)}
        cell['arms'][name] = res
        del z_fit, z_held, z_val, tail; torch.cuda.empty_cache()
        print(f"ARM {cond} {name}: A valid {res['A']['valid']['pos_err']:.2f} px | B valid {res['B']['valid']['pos_err']:.2f} px "
              f"(fit val10 {report['val_pos_err']:.2f}) | {res['seconds']} s", flush=True)
    cell['seconds'] = round(time.monotonic() - start, 1); cell['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    save_json(out / f'{cond}.json', cell)
    (out / f'DONE_{cond}').write_text('ok\n')


def apply_a(c, root, out, arm_specs):
    """Protocol A only (main-line clean probe applied unchanged), valid split, for extra arms given as name:kind:path; frames,
    layouts and severities come from the prepared cache of `root` (the probe experiment), so the corrupted frames are
    identical to that experiment's (sha256 recorded per condition for the check). One json per condition in `out`."""
    assert (root / 'PREPARED').exists()
    out.mkdir(parents=True, exist_ok=True)
    frames, meta = load_split(root, 'valid', mmap=False)   # in memory (see load_split)
    base, initial = setup(c)
    probe_a = P.load_probe(c['probe_a'], 'cuda')
    tails = {name: load_arm(initial, kind, path) for name, kind, path in arm_specs}
    start = time.monotonic()
    for cond in c['conditions']:
        tick = time.monotonic()
        if cond == 'clean':
            imgs = np.asarray(frames)
        else:
            _G.update(frames=frames, layouts=meta['layouts'], condition=cond, severity=meta['severity'], raw=meta['raw'])
            imgs = np.stack(pool_map(_corrupt_worker, len(frames), int(c['workers'])))
        cell = {'condition': cond, 'protocol': 'A', 'split': 'valid', 'probe': c['probe_a'], 'severity': c['eval_severity'],
                'corrupted_frames_sha256': hashlib.sha256(imgs.tobytes()).hexdigest(), 'n_frames': int(len(imgs)), 'arms': {}}
        for name, kind, path in arm_specs:
            z = features(base, tails[name], imgs)
            cell['arms'][name] = {'kind': kind, 'path': path, 'weights_sha256': sha256(path), 'A': {'valid': evaluate(probe_a, z, meta)}}
            del z
        cell['seconds'] = round(time.monotonic() - tick, 1)
        save_json(out / f'{cond}.json', cell)
        print('APPLY_A', cond, {n: round(a['A']['valid']['pos_err'], 2) for n, a in cell['arms'].items()}, cell['seconds'], flush=True)
    (out / 'DONE').write_text(f'{len(c["conditions"])} conditions, {len(arm_specs)} arms, {round(time.monotonic() - start, 1)} s\n')


def fit_ab(c, root, out, arm_specs):
    """Protocols A and B (as `condition`) for extra arms given as name:kind:path, every condition, reusing the prepared cache of
    `root` (frames, layouts, severities identical to the probe experiment; sha256 per split recorded). Probe B is re-fitted per
    arm x condition on the fit split with the probe experiment's setting (c['probe']); A = the main-line clean probe applied
    unchanged. One json per condition in `out`, probe-B weights in out/probes_b (not committed)."""
    assert (root / 'PREPARED').exists()
    out.mkdir(parents=True, exist_ok=True); (out / 'probes_b').mkdir(exist_ok=True)
    base, initial = setup(c)
    probe_a = P.load_probe(c['probe_a'], 'cuda')
    pc = c['probe']
    tails = {name: load_arm(initial, kind, path) for name, kind, path in arm_specs}
    start = time.monotonic()
    for cond in c['conditions']:
        tick = time.monotonic(); data = {}
        for split in ('fit', 'heldout', 'valid'):
            frames, meta = load_split(root, split, mmap=False)   # in memory (see load_split)
            if cond == 'clean':
                imgs = np.asarray(frames)
            else:
                _G.update(frames=frames, layouts=meta['layouts'], condition=cond, severity=meta['severity'], raw=meta['raw'])
                imgs = np.stack(pool_map(_corrupt_worker, len(frames), int(c['workers'])))
            data[split] = (imgs, meta)
        digest = {s: hashlib.sha256(d[0].tobytes()).hexdigest() for s, d in data.items()}
        cell = {'condition': cond, 'protocols': ['A', 'B'], 'arms': {}, 'corrupted_frames_sha256': digest, 'fit_frames': int(len(data['fit'][0])),
                'probe_fit': pc, 'probe_a': c['probe_a'], 'severity': {'fit': 'sampled', 'heldout': c['eval_severity'], 'valid': c['eval_severity']}}
        for name, kind, path in arm_specs:
            t0 = time.monotonic(); tail = tails[name]
            z_fit = features(base, tail, data['fit'][0])
            z_held = features(base, tail, data['heldout'][0]); z_val = features(base, tail, data['valid'][0])
            meta_fit = data['fit'][1]
            torch.manual_seed(int(pc['seed']))
            probe_b, report = P.fit_probe(z_fit, torch.from_numpy(meta_fit['states']), torch.from_numpy(meta_fit['owner']), P.STATE_SPEC[ENV], ENV,
                                          int(pc['epochs']), int(pc['batch_size']), float(pc['lr']), int(pc['hidden']), int(pc['patch_dim']),
                                          'cuda', int(pc['seed']), verbose=False)
            torch.save({'state_dict': probe_b.state_dict(), 'spec': P.STATE_SPEC[ENV], 'emb_dim': 384, 'hidden': int(pc['hidden']),
                        'patch_dim': int(pc['patch_dim']), 'env': ENV, 'run_dir': path, 'report': report}, out / 'probes_b' / f'{cond}_{name}.pt')
            cell['arms'][name] = {'kind': kind, 'path': path, 'weights_sha256': sha256(path), 'fit_report': report,
                                  'A': {'valid': evaluate(probe_a, z_val, data['valid'][1]), 'heldout': evaluate(probe_a, z_held, data['heldout'][1])},
                                  'B': {'valid': evaluate(probe_b, z_val, data['valid'][1]), 'heldout': evaluate(probe_b, z_held, data['heldout'][1])},
                                  'seconds': round(time.monotonic() - t0, 1)}
            del z_fit, z_held, z_val; torch.cuda.empty_cache()
            res = cell['arms'][name]
            print(f"ARM {cond} {name}: A valid {res['A']['valid']['pos_err']:.2f} px | B valid {res['B']['valid']['pos_err']:.2f} px "
                  f"(fit val10 {report['val_pos_err']:.2f}) | {res['seconds']} s", flush=True)
        cell['seconds'] = round(time.monotonic() - tick, 1); cell['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        save_json(out / f'{cond}.json', cell)
        print('FIT_AB', cond, cell['seconds'], flush=True)
    (out / 'DONE').write_text(f'{len(c["conditions"])} conditions, {len(arm_specs)} arms, protocols A + B, {round(time.monotonic() - start, 1)} s\n')


# ----------------------------------------------------------------------------- analysis
def boot_mean(x, n, rng):
    x = np.asarray(x, dtype=np.float64)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def spearman_ci(x, y, n, rng):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(spearmanr(x, y).statistic)
    rs = []
    for _ in range(n):
        i = rng.integers(0, len(x), size=len(x))
        if len(np.unique(x[i])) < 2 or len(np.unique(y[i])) < 2:
            continue
        rs.append(spearmanr(x[i], y[i]).statistic)
    rs = np.array(rs, float); rs = rs[~np.isnan(rs)]
    return {'rho': rho, 'ci': [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))], 'n_points': int(len(x)), 'n_boot_valid': int(len(rs))}


def fmt(m, lo, hi, d=2):
    return f'{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


def analyze(c, root):
    cells = {cond: json.loads((root / 'cells' / f'{cond}.json').read_text()) for cond in c['conditions']}
    names = [a[0] for a in arms(c)]
    nb, rng = int(c['bootstrap']['n']), np.random.default_rng(int(c['bootstrap']['seed']))
    stats = {}   # stats[protocol][split][cond][arm] = {mean, ci, angle..., delta_vs_frozen}
    for proto in ('A', 'B'):
        stats[proto] = {}
        for split in ('valid', 'heldout'):
            stats[proto][split] = {}
            for cond in c['conditions']:
                row = {}
                fro = np.array(cells[cond]['arms']['frozen'][proto][split]['pos_err_per_scene'])
                for name in names:
                    r = cells[cond]['arms'][name][proto][split]
                    ps = np.array(r['pos_err_per_scene']); an = np.array(r['angle_err_per_scene'])
                    m, lo, hi = boot_mean(ps, nb, rng); am, alo, ahi = boot_mean(an, nb, rng)
                    e = {'pos': [m, lo, hi], 'angle': [am, alo, ahi], 'n_scenes': len(ps), 'frame_mean_pos': r['pos_err'], 'frame_median_pos': r['pos_err_median']}
                    if name != 'frozen':
                        dm, dlo, dhi = boot_mean(ps - fro, nb, rng)
                        e['delta_pos'] = [dm, dlo, dhi]; e['rel_change'] = dm / fro.mean()
                    row[name] = e
                stats[proto][split][cond] = row
    # planning overlap per (arm, seed, condition) from the e2 runs
    plan = {}
    for seed, run in c['e2_runs'].items():
        grid = json.loads((Path(run) / 'analysis.json').read_text())['grid']
        for cond in c['conditions']:
            plan[('frozen', cond)] = grid[cond]['baseline']
            for kind in c['adapters']:
                plan[(f'{kind}_{seed}', cond)] = grid[cond][kind]
    scatter = {}
    for proto in ('A', 'B'):
        pts = [{'arm': name, 'condition': cond, 'probe_px': stats[proto]['valid'][cond][name]['pos'][0], 'overlap': plan[(name, cond)]}
               for cond in c['conditions'] for name in names]
        sp = spearman_ci([p['probe_px'] for p in pts], [p['overlap'] for p in pts], nb, rng)
        scatter[proto] = {'points': pts, 'spearman': sp}
        scatter_png(c, root, proto, pts, sp)
    # pre-registered rules
    A, B = stats['A']['valid'], stats['B']['valid']
    clean_floor = B['clean']['frozen']['pos'][0]
    rules = {'B_floor_rule': {}, 'A_pullback_rule': {}, 'spearman_rule': {}}
    for cond in c['conditions']:
        if cond == 'clean':
            continue
        f = B[cond]['frozen']['pos'][0]
        rules['B_floor_rule'][cond] = {'frozen_px': f, 'clean_px': clean_floor, 'ratio': f / clean_floor, 'verdict': '干扰破坏了信息' if f > 2 * clean_floor else '未超过 2 倍 clean'}
        fa = A[cond]['frozen']['pos'][0]
        rules['A_pullback_rule'][cond] = {}
        for name in names[1:]:
            v = A[cond][name]['pos'][0]; rel = (v - fa) / fa
            kind = name.split('_')[0]
            if kind in ('head', 'lora'):
                verdict = '拉回干净空间' if rel <= -0.30 else '未达 30 %'
            else:
                verdict = '未拉回' if (rel >= 0 or abs(rel) <= 0.10) else '降低超过 10 %（规则未定义）'
            rules['A_pullback_rule'][cond][name] = {'px': v, 'frozen_px': fa, 'rel_change': rel, 'verdict': verdict}
    for proto in ('A', 'B'):
        sp = scatter[proto]['spearman']; lo, hi = sp['ci']
        ok = (lo > 0 or hi < 0) and abs(sp['rho']) > 0.5
        rules['spearman_rule'][proto] = {**sp, 'verdict': '探针误差预测规划' if ok else '不满足（CI 含 0 或 |ρ| ≤ 0.5）'}
    e2c = {proto: {name: stats[proto]['valid']['clutter'][name]['pos'] for name in names if name.startswith('e2pred') or name == 'frozen'}
           for proto in ('A', 'B')} if 'clutter' in c['conditions'] else {}
    results = {'arms': names, 'conditions': c['conditions'], 'stats': stats, 'scatter': scatter, 'rules': rules, 'e2pred_clutter': e2c,
               'planning_source': c['e2_runs'], 'cells_seconds': {k: v['seconds'] for k, v in cells.items()},
               'fit_frames': {k: v['fit_frames'] for k, v in cells.items()},
               'fit_val10': {k: {n: a['fit_report']['val_pos_err'] for n, a in v['arms'].items()} for k, v in cells.items()}}
    save_json(root / 'results.json', results)
    write_tables(c, root, stats, names)
    write_report(c, root, results, cells)
    (root / 'ANALYZED').write_text('ok\n')


def write_tables(c, root, stats, names):
    import csv
    for proto in ('A', 'B'):
        for split in ('valid', 'heldout'):
            with open(root / f'table_{proto}_{split}.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['condition', 'arm', 'pos_px', 'pos_lo', 'pos_hi', 'angle_rad', 'angle_lo', 'angle_hi', 'delta_pos_vs_frozen', 'delta_lo', 'delta_hi', 'rel_change', 'n_scenes'])
                for cond in c['conditions']:
                    for name in names:
                        e = stats[proto][split][cond][name]
                        d = e.get('delta_pos', ['', '', '']); rel = e.get('rel_change', '')
                        w.writerow([cond, name, *[f'{x:.4f}' for x in e['pos']], *[f'{x:.5f}' for x in e['angle']], *[f'{x:.4f}' if x != '' else '' for x in d], f'{rel:.4f}' if rel != '' else '', e['n_scenes']])


def md_table(c, stats, names, proto, split, metric='pos', d=2):
    head = '| 条件 | ' + ' | '.join(names) + ' |\n|---|' + '---|' * len(names) + '\n'
    rows = []
    for cond in c['conditions']:
        cells = []
        for name in names:
            e = stats[proto][split][cond][name]
            cells.append(fmt(*e[metric], d))
        rows.append(f'| {cond} | ' + ' | '.join(cells) + ' |')
    return head + '\n'.join(rows) + '\n'


def write_report(c, root, R, cells):
    stats, names = R['stats'], R['arms']
    L = ['# 探针实验：干扰对信息的破坏与适配器的修复（PushT，valid 21 场景）', '',
         f"协议 A = 主线干净探针 `{c['probe_a']}` 不重训直接套用；协议 B = 每个 臂 × 条件 在自己的训练帧特征上重拟探针（{R['fit_frames'][c['conditions'][0]]} 帧，"
         f"{c['probe']['epochs']} epoch）。位置误差 px（512 px 世界坐标，agent 与 block 两个关键点的平均欧氏距离），角度误差 rad；场景均值，"
         f"[ ] 内为 {c['bootstrap']['n']} 次场景 bootstrap 的 95 % CI。训练帧的干扰严重度按固定 seed 抽样（mild/strong 各半），valid 帧一律 {c['eval_severity']}。", '']
    L += ['## 表 1：协议 B（逐格重拟），位置误差 px', '', md_table(c, stats, names, 'B', 'valid')]
    cl = stats['B']['valid']['clean']['frozen']['pos'][0]
    L += ['frozen 行相对 clean 底线（%.2f px）的倍数：' % cl + '；'.join(f"{cond} {stats['B']['valid'][cond]['frozen']['pos'][0] / cl:.2f}×" for cond in c['conditions'][1:]), '']
    L += ['## 表 2：协议 A（干净探针直接套用），位置误差 px', '', md_table(c, stats, names, 'A', 'valid')]
    L += ['相对 frozen 的变化（协议 A，valid，%）：', '']
    L += ['| 条件 | ' + ' | '.join(names[1:]) + ' |', '|---|' + '---|' * (len(names) - 1)]
    for cond in c['conditions']:
        L.append(f'| {cond} | ' + ' | '.join(f"{100 * stats['A']['valid'][cond][n]['rel_change']:+.1f}" for n in names[1:]) + ' |')
    L += ['', '## 角度误差 rad（协议 B / 协议 A，valid）', '', md_table(c, stats, names, 'B', 'valid', 'angle', 3), '', md_table(c, stats, names, 'A', 'valid', 'angle', 3)]
    L += ['## 留出 20 场景（train 的 100 条 check 轨迹，strong）：位置误差 px，协议 B / A', '', md_table(c, stats, names, 'B', 'heldout'), '', md_table(c, stats, names, 'A', 'heldout')]
    L += ['## 散点：探针误差（valid）vs visual_bench_e2 最终重合度（每点 = 臂 × 条件 × seed，frozen 每条件一点）', '']
    for proto in ('A', 'B'):
        sp = R['scatter'][proto]['spearman']
        L.append(f"协议 {proto}：Spearman ρ = {sp['rho']:.3f}，95 % CI [{sp['ci'][0]:.3f}, {sp['ci'][1]:.3f}]（{sp['n_points']} 点，点 bootstrap）→ `scatter_{proto}.png`")
    L += ['', '## e2pred 在相似物（clutter）条件下的探针误差（两个 seed 规划重合度最高的条件；只记录）', '']
    for proto, vals in R['e2pred_clutter'].items():
        L.append(f"协议 {proto}：" + '；'.join(f'{n} {fmt(*v)}' for n, v in vals.items()))
    L += ['', '## 预注册规则对号', '']
    for cond, r in R['rules']['B_floor_rule'].items():
        L.append(f"- 协议 B，{cond}：frozen {r['frozen_px']:.2f} px = {r['ratio']:.2f} × clean → {r['verdict']}")
    for cond, r in R['rules']['A_pullback_rule'].items():
        L.append(f"- 协议 A，{cond}：" + '；'.join(f"{n} {100 * v['rel_change']:+.1f} % → {v['verdict']}" for n, v in r.items()))
    for proto, r in R['rules']['spearman_rule'].items():
        L.append(f"- 散点协议 {proto}：ρ {r['rho']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] → {r['verdict']}")
    L += ['', '## 运行', '', '每条件用时 s：' + '，'.join(f'{k} {v:.0f}' for k, v in R['cells_seconds'].items()),
          '探针 B 内部 10 % 轨迹留出误差 px（fit 诊断）：' + '；'.join(f"{cond} " + '/'.join(f"{v:.2f}" for v in R['fit_val10'][cond].values()) for cond in c['conditions'])]
    (root / 'report.md').write_text('\n'.join(L) + '\n')


def scatter_png(c, root, proto, pts, sp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'frozen': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100'}
    markers = {None: '^', 's0': 'o', 's1': 's'}
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    for p in pts:
        kind, _, seed = p['arm'].partition('_')
        ax.scatter(p['probe_px'], p['overlap'], s=46, c=colors[kind], marker=markers[seed or None], edgecolors='white', linewidths=1.2, zorder=3)
        ax.annotate(COND_SHORT[p['condition']], (p['probe_px'], p['overlap']), fontsize=6, color='#555', xytext=(3, 2), textcoords='offset points')
    for kind, col in colors.items():
        ax.scatter([], [], c=col, s=46, label=kind)
    for seed, mk in markers.items():
        ax.scatter([], [], c='#888', marker=mk, s=46, label={None: 'frozen (one seed)', 's0': 'training seed 0', 's1': 'training seed 1'}[seed])
    ax.set_xlabel(f'probe position error, protocol {proto} (px, valid)'); ax.set_ylabel('final block overlap, visual_bench_e2 (%)')
    ax.set_title(f"Protocol {proto}: Spearman rho = {sp['rho']:.2f} [{sp['ci'][0]:.2f}, {sp['ci'][1]:.2f}], n = {sp['n_points']}", fontsize=10)
    ax.grid(color='#e6e6e6', linewidth=0.6, zorder=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(root / f'scatter_{proto}.png'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['prepare', 'condition', 'analyze', 'apply_a', 'fit_ab'])
    ap.add_argument('--arms', nargs='*', default=[], help='apply_a / fit_ab: name:kind:path')
    ap.add_argument('--out', default=None, help='apply_a / fit_ab: output directory')
    ap.add_argument('--config', default='configs/experiment/visual_bench_probe.yaml')
    ap.add_argument('--condition', default=None)
    a = ap.parse_args()
    c, root = settings(a.config)
    if a.cmd == 'prepare':
        prepare(c, root)
    elif a.cmd == 'condition':
        condition(c, root, a.condition)
    elif a.cmd == 'apply_a':
        assert a.out and a.arms
        apply_a(c, root, Path(a.out), [tuple(x.split(':', 2)) for x in a.arms])
    elif a.cmd == 'fit_ab':
        assert a.out and a.arms
        fit_ab(c, root, Path(a.out), [tuple(x.split(':', 2)) for x in a.arms])
    else:
        analyze(c, root)


if __name__ == '__main__':
    main()
