"""Small reproducible visual benchmark: PushT planning and Wall prediction."""
import argparse
import copy
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont
from rswm.pilot import Dynamics, prediction_loss, save_json
from rswm.pusht_control import (DinoTail, DualDinoLoRA, visual, normalized_proprio,
                               metrics, plan, ACTION_MEAN, ACTION_STD)
from rswm.pusht_independent import replay, history_actions, digest
from rswm.pusht_hard_tasks import generate
from rswm.pusht_hard_comparison import check_reference
from rswm.pusht_corrected_comparison import remaining_horizon
from rswm.pusht_retention import execute_chunk, hold_trace
from rswm.pusht_visual_occlusion import prefix, tensor_hash
from rswm.visual_occlusion import ContextResidualHead
from rswm.visual_bench_corruptions import corrupt, make_layout, occluded_fraction, walk_sigma, occluder_size, walk_positions, WALK_SIGMA_SCALE
from rswm.wall_pilot import WallDynamics
from rswm.eval.fast_attention import install
from rswm.models.predictor_lora import adapt_predictor, trainable_state, parameter_counts
from rswm.bisim_loss import BisimMemory, BisimProjection, bisim_terms, bisim_terms_v2
from datasets.pusht_dset import PushTDataset
from datasets.wall_dset import WallDataset

CONFIG = 'configs/experiment/visual_bench_pilot.yaml'
CODE = ['rswm/visual_bench.py', 'rswm/visual_bench_corruptions.py',
        'rswm/pusht_visual_occlusion.py', 'rswm/visual_occlusion.py',
        'rswm/pusht_control.py', 'rswm/pusht_independent.py',
        'rswm/pusht_hard_tasks.py', 'rswm/pusht_hard_comparison.py',
        'rswm/pusht_corrected_comparison.py', 'rswm/pusht_retention.py',
        'rswm/models/dino_lora.py', 'rswm/wall_pilot.py', 'rswm/finetune_pilot.py',
        'rswm/eval/fast_attention.py', 'rswm/pilot.py', 'rswm/models/predictor_lora.py', 'rswm/bisim_loss.py']
# arms with an adapted predictor (predictor.pt); those with a trainable encoder bypass (tail.pt); the bisimulation arms
PREDICTOR_ARMS = ('predft', 'joint', 'bisim', 'bisim_norho', 'joint_split', 'bisim_split', 'bisim_split_norho')
ENCODER_ARMS = ('joint', 'bisim', 'bisim_norho', 'joint_split', 'bisim_split', 'bisim_split_norho')
BISIM_ARMS = ('bisim', 'bisim_norho', 'bisim_split', 'bisim_split_norho')
# v3 (exp/visual-bench-bisim-v3): split learning rates, two AdamW parameter groups: predictor Q/V LoRA + LayerNorm at c['predictor_lr'],
# encoder DualDinoLoRA + bisim projection head at c['lr']; joint_split = joint structure and loss, bisim_split(_norho) = bisim v2 structure and loss
SPLIT_ARMS = ('joint_split', 'bisim_split', 'bisim_split_norho')
RHO_ARMS = ('joint', 'bisim', 'joint_split', 'bisim_split')   # arms with the rho residual penalty (the *_norho arms drop it)
# JEPA-Bisim reference values (dino_bsmpc conf/train.yaml:63-70, models/bisim.py:458; see rswm/bisim_loss.py)
# v2 (exp/visual-bench-bisim-v2) config keys: version 2, proj_dim (projection head Linear(384, d) + LayerNorm), lambda 'auto' (calibrated on the first batch)
BISIM_DEFAULTS = {'version': 1, 'gamma': 0.99, 'lambda': 1.0, 'vc_target': 0.5, 'var_coef': 1.0, 'var_eps': 1e-4, 'cov_eps': 1e-6, 'memory': 1000, 'comparison': 200}


def settings(path=CONFIG):
    c = yaml.safe_load(Path(path).read_text())
    return c, Path(c['output'])


def checked(c, root):
    p = json.loads((root/'protocol.json').read_text())
    assert p['settings'] == c
    for f, h in p['hashes'].items():
        assert digest(f) == h, f
    return p


def envs(c):
    # `envs: [pusht]` (visual_bench_e2) skips every Wall file, split and evaluation; default = both environments.
    return list(c.get('envs', ['pusht', 'wall']))


def source_paths(c):
    paths = [str(Path(c['pusht_source'])/n) for n in ('tail.pt', 'dynamics.pt')]
    if 'wall' in envs(c):
        paths += [str(Path(c['wall_source'])/n) for n in ('encoder_tail.pt', 'dynamics.pt')] + [
            c['wall_protocol'], str(Path(c['wall_data'])/'split.json')]
    return paths


def trained_arms(c):
    return [a for a in c['arms'] if a != 'baseline']


def contact_sheet(rows, columns, path):
    font = ImageFont.truetype(findfont('DejaVu Sans'), 13)
    sheet = Image.new('RGB', (224*len(columns), 254*len(rows)+30), 'white')
    draw = ImageDraw.Draw(sheet)
    for j, name in enumerate(columns):
        draw.text((224*j+5, 5), name, fill='black', font=font)
    for i, (name, images) in enumerate(rows):
        for j, im in enumerate(images):
            y = i*254+30
            draw.text((224*j+5, y+3), name if j == 0 else '', fill='black', font=font)
            sheet.paste(Image.fromarray(np.round(im).clip(0, 255).astype(np.uint8)), (224*j, y+25))
    sheet.save(path)


def init(c, root, config_path):
    root.mkdir(parents=True, exist_ok=False)
    for env in envs(c):
        (root/env).mkdir()
    prespec = {
        'settings': c, 'experiment': 'Visual challenge suite v1: two environments, frozen predictors',
        'question': 'Can fixed-clean-feature recovery by a small readout or internal LoRA improve visual robustness?',
        'training': 'Per environment: same train split, sample order,400 updates,12288 parameters; final checkpoint only; one seed.',
        'train_visual': 'Clean/static T/distractors/background texture/blur, balanced mild and strong examples.',
        'test_visual': 'Strong severity; fresh layouts. Moving T and composed texture+T+blur absent from training.',
        'occlusion': 'T covers20%/40% of initial image-derived foreground; static image plane or prespecified sinusoidal motion. No collision.',
        'foreground': 'PushT gray block pixels; Wall central black wall geometry plus red agent. Masks used by renderer only.',
        'background': 'Texture and distractors affect only original near-white pixels, keeping original objects and wall geometry visible.',
        'push_test': 'First2 per physical stratum at new seed; no score-based filtering; same clean goal encoder and original dynamics.',
        'wall_test': 'First30 existing test IDs; train/val/test disjoint. This is a reused dataset split with NEW corruptions, not fresh unseen study data.',
        'wall_metric': 'Euclidean position error from exact left-inverse of frozen linear proprio embedding; h1/3/5/9. Also fixed clean-target latent MSE and teacher-forced one-step error.',
        'wall_proprio': 'Current real xy supplied as in original model; future proprio predicted recursively. Visual perturbations test scene context robustness, not visual-only localization.',
        'wall_moving_t': 'Excluded: H=1 open-loop context has only one initial observation, so moving T would duplicate static T.',
        'random_t': 'Occluder T of static/moving T whose centre follows a Gaussian random walk (one step per env step, border reflection, sigma = half the strong occluder size over one frameskip); one RNG per episode derived from (task id, task seed), and from the layout seed for dataset frames; the walk continues across the frames of a training window; goal frames stay clean as for moving_t. Included in the adaptation training mix when listed in train_conditions.',
        'random_t_mild': 'random_t with the walk sigma halved (WALK_SIGMA_SCALE 0.5); everything else identical (true random per episode, walk continues across frames).',
        'bisim': 'bisim / bisim_norho arms: joint structure (encoder DualDinoLoRA + predictor Q/V LoRA + LayerNorm); loss = prediction loss + lambda * JEPA-Bisim bisimulation term + VC regulariser (rswm.bisim_loss, reference code dino_bsmpc@b5ba1a0) [+ rho residual penalty, bisim only]; next state = one-step output of the current adapted predictor.',
        'bisim_v3': 'split learning rates (config predictor_lr): arms joint_split / bisim_split / bisim_split_norho = joint / bisim v2 / bisim_norho v2 structure and loss with two AdamW parameter groups, predictor Q/V LoRA + LayerNorm at predictor_lr and encoder DualDinoLoRA + bisim projection head at lr; everything else (steps, batch stream, lambda calibration, VC-Reg, training mix) as in v2.',
        'bisim_v2': 'bisim version 2 (config bisim.version 2): a separate projection head h = Linear(384, d) + LayerNorm(d) per patch token trained with the LoRA; the bisimulation distances and the VC terms are computed on h(.) only (no distance in the raw feature space); L_bisim = mean over (batch, t, 196 patches) of the per-token squared term, weighted by lambda calibrated on the first batch before any update (lambda * L_bisim / prediction loss ~ 1); the ratio is written to the trace every 50 steps.',
        'budget': 'Two GPUs maximum (0/1), no GPU2;15% memory cap; each job timeout2100s; PushT126 controls, Wall540 rollouts.',
        'interpretation': 'Report each environment and corruption separately; no overall cross-environment score or checkpoint selection from test.',
        'limitations': ['Six PushT tasks and one adapter seed; pilot only', 'Artificial rendered visual changes, not extra physical objects',
                        'Clean goals only', 'Predictor checkpoints differ across environments; compare methods within environment',
                        'Matching parameters and update count does not match FLOPs or function classes',
                        'No visual-state probe used for Wall position scores; source dynamics trained only on small pilot data'],
    }
    save_json(root/'prespecified.json', prespec)
    tasks = generate(c['task_seed'], c['tasks_per_stratum'], progress=True)
    prior = set()
    for f in Path('outputs').glob('*/tasks.json'):
        obj = json.loads(f.read_text())
        records = obj.get('tasks', []) if isinstance(obj, dict) else obj
        if isinstance(records, list):
            prior.update(t['id'] for t in records if isinstance(t, dict) and 'id' in t)
    assert not prior & {t['id'] for t in tasks['tasks']}
    references = [check_reference(t) for t in tasks['tasks']]
    assert all(r['held'] for r in references)
    layouts, preview, invariance, walk_previews, walk_condition = {}, [], [], [], None
    for task in tasks['tasks']:
        env, history, obs = replay(task, 10)
        layout = make_layout(obs['visual'], 'pusht', task['id']+60000000, origin=10)
        # random_t: one random-walk RNG per episode, derived from the task id and the task seed (same for every arm)
        layout['walk_seed'] = (task['id']*1000003+int(task['seed'])) % (2**31-1)
        layouts[str(task['id'])] = layout
        preview.append((str(task['id'])+' '+task['cohort'], [corrupt(obs['visual'], layout, v, time=10) for v in c['pusht_conditions']]))
        walk_frames = []
        for j, a in enumerate(task['raw_actions'][10:]):
            state = env._get_obs().copy()
            for condition in c['pusht_conditions']:
                rendered = corrupt(obs['visual'], layout, condition, time=10+j)
                if condition in WALK_SIGMA_SCALE and (10+j) % 5 == 0 and 10+j <= 65:
                    walk_frames.append((10+j, rendered)); walk_condition = condition
            np.testing.assert_array_equal(state, env._get_obs())
            obs, _, _, _ = env.step(np.asarray(a))
            np.testing.assert_array_equal(env._get_obs(), task['reference_states'][11+j])
        env.close()
        invariance.append({'id': task['id'], 'all_conditions_physics_unchanged': True})
        if walk_frames and len(walk_previews) < 2:
            walk_previews.append((str(task['id']), walk_frames))
    save_json(root/'pusht/tasks.json', tasks)
    save_json(root/'pusht/layouts.json', layouts)
    save_json(root/'pusht/reference_checks.json', references)
    save_json(root/'pusht/render_invariance.json', invariance)
    contact_sheet(preview, c['pusht_conditions'], root/'pusht/visual_preview.png')
    if walk_previews:  # random_t visual check: raw env steps 10, 15, ..., 65 of two episodes, one png per frame + a sheet
        d = root/'pusht/random_t_preview'; d.mkdir()
        for tid, frames in walk_previews:
            for t, im in frames:
                Image.fromarray(np.asarray(im).astype(np.uint8)).save(d/f'{tid}_t{t:03d}.png')
        contact_sheet([(tid, [im for _, im in frames]) for tid, frames in walk_previews], [f't{t}' for t, _ in walk_previews[0][1]], d/'random_t_preview.png')
        sc = WALK_SIGMA_SCALE[walk_condition]
        save_json(d/'walk.json', {tid: {'condition': walk_condition, 'sigma_scale': sc, 'walk_seed': layouts[tid]['walk_seed'], 'sigma_px_per_step': walk_sigma(layouts[tid], sc),
                                       'occluder_size_strong_px': occluder_size(layouts[tid]),
                                       'centres_t0_to_t65': walk_positions(layouts[tid], 66, (224, 224, 3), sc)[::5].round(2).tolist()} for tid, _ in walk_previews})
    locked = CODE + source_paths(c) + [config_path, str(root/'prespecified.json')]
    locked += [str(root/'pusht'/f) for f in ('tasks.json', 'layouts.json', 'reference_checks.json', 'render_invariance.json')]
    if 'wall' in envs(c):
        init_wall(c, root)
        locked += [str(root/'wall'/f) for f in ('split.json', 'layouts.json')]
    save_json(root/'protocol.json', prespec | {'hashes': {f: digest(f) for f in locked}})
    print('INIT_DONE', len(tasks['tasks']), 'PushT tasks;', 'envs', envs(c), flush=True)


def init_wall(c, root):
    split = json.loads((Path(c['wall_data'])/'split.json').read_text())
    assert all(not set(split[a]) & set(split[b]) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')])
    ids = {k: split[k][:c['wall_'+k]] for k in ('train', 'val', 'test')}
    assert all(len(ids[k]) == c['wall_'+k] for k in ids)
    save_json(root/'wall/split.json', ids)
    wall = WallDataset(data_path=c['wall_data'])
    wl, wp = {}, []
    for i in ids['test']:
        obs, _, _, _ = wall.get_frames(i, [0])
        im = obs['visual'][0].permute(1, 2, 0).numpy()*255
        spec = make_layout(im, 'wall', i+65000000)
        wl[str(i)] = spec
        if len(wp) < 4:
            wp.append((str(i), [corrupt(im, spec, v) for v in c['wall_conditions']]))
    save_json(root/'wall/layouts.json', wl)
    contact_sheet(wp, c['wall_conditions'], root/'wall/visual_preview.png')
    print('INIT_WALL', len(ids['test']), 'Wall trajectories', flush=True)


def setup(c, root, env):
    checked(c, root)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(c['memory_fraction'])
    torch.manual_seed(c['training_seed'])
    base = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').cuda().eval().requires_grad_(False)
    tail = DinoTail(base).cuda().eval().requires_grad_(False)
    path = Path(c[env+'_source'])/('tail.pt' if env == 'pusht' else 'encoder_tail.pt')
    tail.load_state_dict(torch.load(path, weights_only=True))
    return base, tail


@torch.no_grad()
def build_cache(c, root, env, base, initial):
    cache, all_ids, digests = {}, {}, {}
    start = time.monotonic()
    wall_ids = json.loads((root/'wall/split.json').read_text()) if env == 'wall' else None
    for split in ('train', 'val'):
        if env == 'pusht':
            ds = PushTDataset(data_path=str(Path(c['pusht_data'])/split))
            ids = [i for i, n in enumerate(ds.seq_lengths) if n >= 30][:c[env+'_'+split]]
        else:
            ds = WallDataset(data_path=c['wall_data'])
            ids = wall_ids[split]
        assert len(ids) == c[env+'_'+split]
        all_ids[split] = ids
        hs, targets, labels, image_hash = [], [], [], hashlib.sha256()
        for j, tid in enumerate(ids):
            frames = [10, int(ds.seq_lengths[tid])//2] if env == 'pusht' else [0, 25]
            obs, _, _, _ = ds.get_frames(tid, frames)
            images = obs['visual'].permute(0, 2, 3, 1).numpy()*255
            image_hash.update(images.tobytes())
            clean = initial(prefix(base, images))
            ims, ys, names = [], [], []
            for f, im in enumerate(images):
                layout = make_layout(im, env, 71000000+(0 if split == 'train' else 1000000)+tid*13+f)
                levels = ['mild', 'strong'] if split == 'val' else [('mild', 'strong')[(j+f)%2]]
                for lv in levels:
                    for condition in c['train_conditions']:
                        ims.append(corrupt(im, layout, condition, lv, frames[f]))
                        ys.append(clean[f].cpu())
                        names.append(condition+'_'+lv)
            for k in range(0, len(ims), 12):
                hs.append(prefix(base, ims[k:k+12]).cpu())
            targets.extend(ys); labels.extend(names)
            if (j+1)%40 == 0:
                print('CACHE', env, split, j+1, '/', len(ids), round(time.monotonic()-start, 1), flush=True)
        cache[split] = {'h': torch.cat(hs), 'target': torch.stack(targets), 'labels': labels}
        digests[split] = image_hash.hexdigest()
        torch.save(cache[split], root/env/f'cache_{split}.pt')
    save_json(root/env/'training_data.json', {'ids': all_ids, 'clean_frame_sha256': digests,
        'conditions': c['train_conditions'], 'no_state_labels_in_loss': True, 'seconds': time.monotonic()-start})
    return cache


@torch.no_grad()
def validation(tail, data):
    groups = {}
    for k in range(0, len(data['h']), 16):
        losses = (tail(data['h'][k:k+16].cuda())-data['target'][k:k+16].cuda()).square().mean((1, 2)).cpu().numpy()
        for name, loss in zip(data['labels'][k:k+16], losses):
            groups.setdefault(name, []).append(float(loss))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def new_adapter(initial, arm):
    if arm == 'baseline':
        return initial
    if arm == 'predft':  # predictor-side adaptation: the encoder stays the frozen official tail (features unchanged)
        return initial
    if arm not in ('head', 'lora', 'e2pred') + ENCODER_ARMS:
        raise ValueError(arm)
    # e2pred / joint / bisim / bisim_norho: the same DualDinoLoRA (rank 4, blend 0.1, 12,288 parameters) as `lora`; only the training signal differs.
    return (ContextResidualHead(copy.deepcopy(initial)) if arm == 'head' else DualDinoLoRA(initial, 4, .1)).cuda().eval()


def lora_with_reference(model, h):
    """DualDinoLoRA forward that also returns the frozen reference features (for the residual penalty)."""
    with torch.no_grad():
        z0 = model.reference(h)
    return z0 + model.blend * (model.adapted(h) - z0), z0


@torch.no_grad()
def build_sequence_cache(c, root, env, base):
    """e2pred training data: for every (trajectory, anchor frame, condition) example of the single-frame train cache, the
    4-frame window [s, s+5, s+10, s+15] with s = min(anchor, T-16), every frame corrupted with the SAME layout and
    severity as that example. Order equals the single-frame cache order, so the batch index stream is identical."""
    assert env == 'pusht'
    e2 = c['e2pred']; context, stride = int(e2['context']), int(e2['stride'])
    span = (context + 1) * stride
    ids = json.loads((root/env/'training_data.json').read_text())['ids']['train']
    ds = PushTDataset(data_path=str(Path(c['pusht_data'])/'train'))
    hs, ps, As, labels, windows = [], [], [], [], []
    start = time.monotonic()
    for j, tid in enumerate(ids):
        n = int(ds.seq_lengths[tid])
        anchors = [10, n//2]
        for f, anchor in enumerate(anchors):
            s0 = min(anchor, n-span-1)
            frames = [s0+k*stride for k in range(context+1)]
            obs, _, _, _ = ds.get_frames(tid, frames)
            images = obs['visual'].permute(0, 2, 3, 1).numpy()*255
            # the layout comes from the clean ANCHOR frame with the single-frame cache seed, so it is the same layout
            anchor_image = images[0] if s0 == anchor else ds.get_frames(tid, [anchor])[0]['visual'].permute(0, 2, 3, 1).numpy()[0]*255
            layout = make_layout(anchor_image, env, 71000000+tid*13+f)
            lv = ('mild', 'strong')[(j+f)%2]
            actions = ds.actions[tid, s0:s0+span].reshape(context+1, -1).clone()
            for condition in c['train_conditions']:
                ims = [corrupt(im, layout, condition, lv, t) for im, t in zip(images, frames)]
                hs.append(prefix(base, ims).cpu()); ps.append(obs['proprio'].clone()); As.append(actions)
                labels.append(condition+'_'+lv)
                windows.append({'id': tid, 'anchor': anchor, 'frames': frames, 'layout_seed': layout['seed'], 'severity': lv, 'condition': condition})
        if (j+1)%40 == 0:
            print('SEQ_CACHE', env, j+1, '/', len(ids), round(time.monotonic()-start, 1), flush=True)
    cache = {'h': torch.stack(hs), 'p': torch.stack(ps), 'a': torch.stack(As), 'labels': labels, 'windows': windows,
             'context': context, 'stride': stride, 'seconds': time.monotonic()-start}
    torch.save(cache, root/env/'cache_train_seq.pt')
    return cache


@torch.no_grad()
def build_val_sequence_cache(c, root, env, base):
    """Clean 4-frame windows of the validation trajectories (same window rule as the training sequence cache, both anchors,
    no corruption): the clean validation prediction loss of predft / joint and of the frozen predictor is measured on them."""
    assert env == 'pusht'
    e2 = c['e2pred']; context, stride = int(e2['context']), int(e2['stride'])
    span = (context + 1) * stride
    ids = json.loads((root/env/'training_data.json').read_text())['ids']['val']
    ds = PushTDataset(data_path=str(Path(c['pusht_data'])/'val'))
    hs, ps, As, windows = [], [], [], []
    for tid in ids:
        n = int(ds.seq_lengths[tid])
        for anchor in [10, n//2]:
            s0 = min(anchor, n-span-1)
            frames = [s0+k*stride for k in range(context+1)]
            obs, _, _, _ = ds.get_frames(tid, frames)
            images = obs['visual'].permute(0, 2, 3, 1).numpy()*255
            hs.append(prefix(base, list(images)).cpu()); ps.append(obs['proprio'].clone())
            As.append(ds.actions[tid, s0:s0+span].reshape(context+1, -1).clone())
            windows.append({'id': tid, 'anchor': anchor, 'frames': frames, 'condition': 'clean'})
    cache = {'h': torch.stack(hs), 'p': torch.stack(ps), 'a': torch.stack(As), 'windows': windows, 'context': context, 'stride': stride}
    torch.save(cache, root/env/'cache_val_seq.pt')
    return cache


def train_predft(c, root, env, base, initial, data, before, arm):
    """Predictor-side adaptation. predft: encoder frozen (features unchanged); rank-r LoRA on the Q / V projections of every
    attention block of the frozen official predictor + trainable LayerNorm affine parameters; teacher-forced one-step
    prediction loss (rswm.pilot.prediction_loss) on the same corrupted 4-frame windows and batch index stream as e2pred,
    targets = frozen next-frame features. joint: the same predictor LoRA plus the e2pred encoder bypass (DualDinoLoRA rank 4,
    blend 0.1) trained together, loss = prediction loss + rho * ||z - z_frozen||^2 / ||z_frozen||^2, targets = adapted
    next-frame features (detached). bisim / bisim_norho: the joint structure, loss = prediction loss + lambda * (bisimulation
    squared term + VC regulariser) (rswm.bisim_loss, JEPA-Bisim reference code) [+ rho residual penalty for bisim only].
    Predictor dropout off (eval mode) during adaptation."""
    e2 = c['e2pred']; rho = float(e2['rho']); rank = int(c.get('predft', {}).get('rank', 4))
    seq_file = root/env/'cache_train_seq.pt'
    seqs = torch.load(seq_file, weights_only=False) if seq_file.exists() else build_sequence_cache(c, root, env, base)
    assert seqs['labels'] == data['train']['labels'] and len(seqs['h']) == len(data['train']['h'])
    vfile = root/env/'cache_val_seq.pt'
    vseqs = torch.load(vfile, weights_only=False) if vfile.exists() else build_val_sequence_cache(c, root, env, base)
    assert arm in PREDICTOR_ARMS, arm
    joint = arm in ENCODER_ARMS                      # trainable encoder bypass (joint, bisim, bisim_norho)
    bisim = arm in BISIM_ARMS
    use_rho = arm in RHO_ARMS                        # *_norho: no residual penalty
    split = arm in SPLIT_ARMS                        # v3: predictor group at c['predictor_lr'], encoder (+ projection) group at c['lr']
    bcfg = dict(BISIM_DEFAULTS, **c.get('bisim', {})) if bisim else None
    enc = new_adapter(initial, arm)
    enc_params = [p for p in enc.parameters() if p.requires_grad] if joint else []
    fixed_enc = {k: v.detach().clone() for k, v in enc.named_parameters() if not v.requires_grad} if joint else {}
    if joint:
        assert sum(p.numel() for p in enc_params) == 12288
    with torch.no_grad():
        h = data['val']['h'][:4].cuda()
        assert torch.equal(enc(h), initial(h))
    source = Path(c['pusht_source'])/'dynamics.pt'
    frozen = Dynamics().cuda().eval().requires_grad_(False); frozen.load_state_dict(torch.load(source, weights_only=True))
    dyn = Dynamics().cuda().eval().requires_grad_(False); dyn.load_state_dict(torch.load(source, weights_only=True))
    frozen_hash = tensor_hash(frozen)
    dyn_params = adapt_predictor(dyn, rank); counts = parameter_counts(dyn)
    fixed_dyn = {k: v.detach().clone() for k, v in dyn.named_parameters() if not v.requires_grad}
    b, t = c['batch'], seqs['context']+1
    with torch.no_grad():  # identity at initialisation (LoRA B = 0, LayerNorm unchanged) and clean validation windows
        vh = vseqs['h'].cuda(); vp = vseqs['p'].cuda(); va = vseqs['a'].cuda(); nv = len(vh)
        vz0 = initial(vh.flatten(0, 1)).reshape(nv, t, 196, 384)
        vseq0 = frozen.pack(vz0, vp, va)
        assert torch.equal(dyn(vseq0[:, :-1]), frozen(vseq0[:, :-1]))
        frozen_val = float(prediction_loss(frozen(vseq0[:, :-1]), vseq0))

    @torch.no_grad()
    def clean_validation():
        out = {'val_clean_prediction_loss_frozen_predictor_frozen_features': frozen_val}
        if joint:
            vz, _ = lora_with_reference(enc, vh.flatten(0, 1)); vz = vz.reshape(nv, t, 196, 384)
            vseq = dyn.pack(vz, vp, va)
            out['val_clean_prediction_loss'] = float(prediction_loss(dyn(vseq[:, :-1]), vseq))
            out['val_clean_prediction_loss_frozen_predictor_adapted_features'] = float(prediction_loss(frozen(vseq[:, :-1]), vseq))
            out['val_clean_prediction_loss_adapted_predictor_frozen_features'] = float(prediction_loss(dyn(vseq0[:, :-1]), vseq0))
        else:
            out['val_clean_prediction_loss'] = float(prediction_loss(dyn(vseq0[:, :-1]), vseq0))
        return out

    memory = None
    if bisim:
        memory = BisimMemory(bcfg['memory'], bcfg['comparison'], {'z': (t-1, 196, 384), 'p': (t-1, seqs['p'].shape[-1]), 'a': (t-1, seqs['a'].shape[-1])})

        def predictor_features(z, p, a):
            return dyn(dyn.pack(z, p, a))[..., :384]
    v2 = bool(bisim) and int(bcfg.get('version', 1)) == 2
    proj, proj_params, calibration, bisim_v2_info, ratio_trace = None, [], None, {}, []
    if v2:
        proj = BisimProjection(384, int(bcfg['proj_dim'])).cuda()
        proj_params = list(proj.parameters())
    if split:
        predictor_lr = float(c['predictor_lr'])
        opt = torch.optim.AdamW([{'params': dyn_params, 'lr': predictor_lr}, {'params': enc_params+proj_params, 'lr': float(c['lr'])}], lr=float(c['lr']), weight_decay=.01)
        assert len(opt.param_groups) == 2 and opt.param_groups[0]['lr'] == predictor_lr and opt.param_groups[1]['lr'] == float(c['lr'])
        assert sum(p.numel() for p in opt.param_groups[0]['params']) == counts['trainable'] and sum(p.numel() for p in opt.param_groups[1]['params']) == 12288 + sum(p.numel() for p in proj_params)
        optimizer_info = {'name': 'AdamW', 'weight_decay': .01, 'batch': b, 'steps': c['steps'], 'split_learning_rates': True,
                          'groups': [{'params': 'predictor Q/V LoRA + LayerNorm affine', 'lr': predictor_lr, 'n': counts['trainable']},
                                     {'params': 'encoder DualDinoLoRA' + (' + bisim projection head' if proj_params else ''), 'lr': float(c['lr']), 'n': 12288 + sum(p.numel() for p in proj_params)}]}
    else:
        opt = torch.optim.AdamW(dyn_params+enc_params+proj_params, lr=c['lr'], weight_decay=.01)
        optimizer_info = {'name': 'AdamW', 'lr': c['lr'], 'weight_decay': .01, 'batch': b, 'steps': c['steps']}
    rng, batch_hash, trace = np.random.default_rng(c['batch_seed']), hashlib.sha256(), []
    if v2:  # lambda calibration on the first batch of the same stream (peeked, not consumed), before any update, memory untouched
        ids0 = np.random.default_rng(c['batch_seed']).integers(len(seqs['h']), size=b)
        with torch.no_grad():
            h0 = seqs['h'][ids0].cuda(); p0 = seqs['p'][ids0].cuda(); a0 = seqs['a'][ids0].cuda()
            zc, _ = lora_with_reference(enc, h0.flatten(0, 1)); zc = zc.reshape(b, t, 196, 384)
            seqc = dyn.pack(zc, p0, a0); predc = dyn(seqc[:, :-1]); plc = float(prediction_loss(predc, seqc))
            tc = bisim_terms_v2(zc[:, :-1], zc[:, 1:], predc[..., :384], p0[:, :-1], a0[:, :-1], predictor_features, proj, memory, bcfg, update_memory=False)
        assert memory.available() == 0
        raw = plc / float(tc['bisim'])
        lam = float(f'{raw:.2g}') if bcfg['lambda'] == 'auto' else float(bcfg['lambda'])
        bcfg = dict(bcfg, **{'lambda': lam})
        calibration = {'rule': "lambda = prediction_loss / L_bisim on the first batch (ids of training step 1, peeked) before any update, in-batch pairing (memory empty), rounded to 2 significant digits ('auto'); a numeric config lambda is used as given",
                       'configured': c.get('bisim', {}).get('lambda', 'auto'), 'prediction_loss_step0': plc, 'bisim_loss_step0': float(tc['bisim']), 'raw_ratio': raw, 'lambda': lam,
                       'ratio_lambda_bisim_to_prediction_step0': lam * float(tc['bisim']) / plc, 'z_dist_step0': float(tc['z_dist']), 'transition_step0': float(tc['transition']),
                       'vc_var_step0': float(tc['var']), 'vc_cov_step0': float(tc['cov']), 'ratio_vc_to_prediction_step0': float(tc['vc']) / plc}
        n_proj = sum(p.numel() for p in proj_params)
        bisim_v2_info = {'version': 2, 'lambda': lam, 'lambda_calibration': calibration,
                         'projection': {'form': 'Linear(384, d) + LayerNorm(d) per patch token, orthogonal weight init, zero bias (reference models/bisim.py:105-110); trained with the LoRA (same AdamW and wd; lr of the encoder group when split_learning_rates)', 'dim': int(bcfg['proj_dim']), 'parameters': n_proj},
                         'distance': 'per patch token on the projected features: smooth-L1 summed over d (z) / sqrt(mean_t sum_d delta^2) (transition); squared term mean over (batch rows, t, 196 patches)',
                         'vc_reg': 'VICReg-style variance hinge + per-patch (d x d) covariance regulariser on the projected cat(z_src, z_tgt), coefficient var_coef, outside lambda',
                         'memory_partners': 'raw detached states from the memory, projected with the current head under no_grad', 'raw_feature_space_distance': 'none',
                         'next_state': 'one-step output of the current adapted predictor on (z, a), feature channels, projected by h, no detach'}
        print('BISIM_V2_CALIBRATION', env, arm, calibration, flush=True)
    for step in range(1, c['steps']+1):
        ids = rng.integers(len(seqs['h']), size=b)
        batch_hash.update(ids.tobytes())
        h = seqs['h'][ids].cuda(); p = seqs['p'][ids].cuda(); a = seqs['a'][ids].cuda()
        if joint:
            z, z0 = lora_with_reference(enc, h.flatten(0, 1))
            rel_sq = (z-z0).square().mean()/z0.square().mean().clamp_min(1e-8)
        else:
            with torch.no_grad():
                z0 = initial(h.flatten(0, 1))
            z, rel_sq = z0, torch.zeros((), device='cuda')
        z4 = z.reshape(b, t, 196, 384)
        seq = dyn.pack(z4, p, a)
        pred = dyn(seq[:, :-1])
        pred_loss = prediction_loss(pred, seq)
        loss = pred_loss + (rho*rel_sq if use_rho else 0)
        terms = None
        if v2:
            terms = bisim_terms_v2(z4[:, :-1], z4[:, 1:], pred[..., :384], p[:, :-1], a[:, :-1], predictor_features, proj, memory, bcfg)
            loss = loss + terms['total']
        elif bisim:
            terms = bisim_terms(z4[:, :-1], z4[:, 1:], pred[..., :384], p[:, :-1], a[:, :-1], predictor_features, memory, bcfg)
            loss = loss + terms['total']
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if v2 and step%50 == 0:
            pl = float(pred_loss.detach())
            ratio_trace.append({'step': step, 'prediction_loss': pl, 'bisim_loss': float(terms['bisim'].detach()), 'lambda_bisim_loss': float(terms['weighted_bisim'].detach()),
                                'ratio_lambda_bisim_to_prediction': float(terms['weighted_bisim'].detach())/pl, 'vc_loss': float(terms['vc'].detach()), 'ratio_vc_to_prediction': float(terms['vc'].detach())/pl})
        if step%100 == 0:
            with torch.no_grad():
                seq0 = frozen.pack(z0.reshape(b, t, 196, 384), p, a)
                frozen_loss = float(prediction_loss(frozen(seq0[:, :-1]), seq0))
            rec = {'step': step, 'loss': float(loss.detach()), 'prediction_loss': float(pred_loss.detach()),
                   'prediction_loss_frozen_same_batch': frozen_loss, **clean_validation()}
            if joint:
                rec.update({'residual_penalty': float((rho*rel_sq).detach()) if use_rho else 0.0, 'relative_residual': float(rel_sq.detach().sqrt())})
                val = validation(enc, data['val'])
                rec.update({'validation_clean_target_mse': val, 'validation_clean_target_mse_mean': float(np.mean(list(val.values())))})
            if bisim:
                rec.update({'bisim_loss': float(terms['bisim'].detach()), 'bisim_z_dist': float(terms['z_dist'].detach()), 'bisim_transition_dist': float(terms['transition'].detach()),
                            'bisim_target': float(bcfg['gamma']*terms['transition'].detach()), 'vc_var_loss': float(terms['var'].detach()), 'vc_cov_reg': float(terms['cov'].detach()),
                            'bisim_total_weighted': float(terms['total'].detach()), 'pairs_from_memory': int(terms['pairs_from_memory']), 'memory_available': int(terms['memory_available'])})
                cc = frame_variance_ratio(c, root, base, initial, enc)
                rec.update({'frame_variance_ratio_mean': {k: v['mean_ratio'] for k, v in cc['ratios'].items()}, 'frame_variance_flag_red': cc['flag_red']})
            if v2:
                rec.update(ratio_trace[-1])
            trace.append(rec)
            print('TRAIN', env, arm, {k: v for k, v in rec.items() if k != 'validation_clean_target_mse'}, flush=True)
    for k, v in dyn.named_parameters():
        if k in fixed_dyn:
            assert torch.equal(v, fixed_dyn[k]), k
    for k, v in enc.named_parameters():
        if k in fixed_enc:
            assert torch.equal(v, fixed_enc[k]), k
    assert tensor_hash(frozen) == frozen_hash
    dest = root/env/arm
    dest.mkdir()
    torch.save(trainable_state(dyn), dest/'predictor.pt')
    if v2:
        torch.save(proj.state_dict(), dest/'bisim_proj.pt')
    if v2:
        objective_loss = ('rswm.pilot.prediction_loss (teacher-forced, targets = adapted next-frame features, detached) + lambda * mean_(b,t,patch)[(d(h(z), h(z\')) - gamma d_T(h(T(z,a)), h(T(z\',a\'))))^2] + VC var hinge + VC cov reg on h(.)  (h = Linear(384,d) + LayerNorm trained with the LoRA; lambda calibrated on the first batch)'
                          + (' + rho * ||z - z_frozen||^2 / ||z_frozen||^2' if use_rho else ' (no residual penalty)'))
    elif bisim:
        objective_loss = ('rswm.pilot.prediction_loss (teacher-forced, targets = adapted next-frame features, detached) + lambda * mean[(d(z, z\') - gamma d(T(z,a), T(z\',a\')))^2 + VC var hinge + VC cov reg]'
                          + (' + rho * ||z - z_frozen||^2 / ||z_frozen||^2' if use_rho else ' (no residual penalty)'))
    elif joint:
        objective_loss = 'rswm.pilot.prediction_loss (teacher-forced, targets = adapted next-frame features, detached) + rho * ||z - z_frozen||^2 / ||z_frozen||^2'
    else:
        objective_loss = 'rswm.pilot.prediction_loss (teacher-forced, targets = frozen next-frame features)'
    record = {'initial': before, 'final': validation(enc, data['val']), 'trace': trace, 'steps': c['steps'],
              'parameters': {'predictor': counts, 'encoder': 12288 if joint else 0, 'bisim_projection': sum(p.numel() for p in proj_params),
                             'trainable_total': counts['trainable'] + (12288 if joint else 0) + sum(p.numel() for p in proj_params)},
              'batch_sha256': batch_hash.hexdigest(), 'all_frozen_weights_unchanged': True, 'predictor_frozen_part_unchanged': True,
              'predictor_sha256': digest(source), 'checkpoint_sha256': digest(dest/'predictor.pt'),
              'objective': {'loss': objective_loss,
                            'rho': rho if use_rho else None, 'predictor_lora': {'rank': rank, 'where': 'Q and V of to_qkv in every attention block of Dynamics.f', 'layernorm_affine_trainable': True},
                            'encoder': 'DualDinoLoRA rank 4 blend 0.1 (as e2pred)' if joint else 'frozen official tail, features unchanged',
                            'bisim': ({**bcfg, 'source': 'rswm.bisim_loss (JEPA-Bisim reference code dino_bsmpc@b5ba1a0; see module docstring)',
                                       'next_state': 'one-step output of the current adapted predictor on (z, a), feature channels, no detach',
                                       'pairing': 'batch + (comparison - batch) detached memory entries, one random permutation, loss on the batch rows',
                                       'distance': 'mean over 196 patches, then smooth-L1 summed over 384 features (z) / L2 (transition)',
                                       'vc_reg': 'VICReg-style variance hinge + per-patch covariance regulariser on cat(z_src, z_tgt); PCA variant never active (as in the reference config)', **bisim_v2_info} if bisim else None),
                            'optimizer': optimizer_info,
                            'predictor_dropout': 'off (eval mode) during adaptation', 'context_frames': seqs['context'], 'stride': seqs['stride'],
                            'window_rule': 'frames [s, s+5, s+10, s+15], s = min(anchor, T-16); anchor = single-frame example frame',
                            'corruption': 'all frames of a window share the single-frame example layout and severity; conditions = train_conditions',
                            'clean_target_used_in_loss': False, 'sequences': len(seqs['h']), 'clean_validation_windows': int(nv)}}
    if joint:
        torch.save(enc.state_dict(), dest/'tail.pt')
        record['tail_sha256'] = digest(dest/'tail.pt')
        record['collapse_check'] = frame_variance_ratio(c, root, base, initial, enc)
    if v2:
        record['ratio_trace'] = ratio_trace
        record['lambda_calibration'] = calibration
        record['bisim_proj_sha256'] = digest(dest/'bisim_proj.pt')
    save_json(dest/'training.json', record)
    save_json(dest/'windows.json', seqs['windows'])
    del enc, opt, dyn, frozen, seqs, vseqs, memory, proj
    torch.cuda.empty_cache()
    return record


@torch.no_grad()
def frame_variance_ratio(c, root, base, initial, model):
    """Collapse check: mean over 20 validation trajectories of var-over-frames(adapted) / var-over-frames(frozen),
    on clean frames and on each training corruption at strong severity (frames 0,5,...,45 or as many as exist)."""
    ids = json.loads((root/'pusht/training_data.json').read_text())['ids']['val']
    ds = PushTDataset(data_path=str(Path(c['pusht_data'])/'val'))
    ratios = {}
    for condition in ['clean'] + [v for v in c['train_conditions'] if v != 'clean']:
        values = []
        for tid in ids:
            n = int(ds.seq_lengths[tid]); frames = list(range(0, min(n, 50), 5))
            obs, _, _, _ = ds.get_frames(tid, frames)
            images = obs['visual'].permute(0, 2, 3, 1).numpy()*255
            layout = make_layout(images[0], 'pusht', 71000000+1000000+tid*13)
            h = prefix(base, [corrupt(im, layout, condition, 'strong', t) for im, t in zip(images, frames)])
            za, z0 = lora_with_reference(model, h) if isinstance(model, DualDinoLoRA) else (model(h), initial(h))
            values.append(float(za.var(0).mean()/z0.var(0).mean().clamp_min(1e-12)))
        ratios[condition] = {'mean_ratio': float(np.mean(values)), 'min_ratio': float(np.min(values)), 'per_trajectory': values}
    flagged = {k for k, v in ratios.items() if v['mean_ratio'] < .5}
    return {'ratios': ratios, 'threshold': .5, 'flag_red': bool(flagged), 'flagged_conditions': sorted(flagged), 'trajectories': ids}


def train_e2pred(c, root, env, base, initial, data, before):
    """Prediction-loss-driven adaptation: frozen official predictor, teacher-forced one-step loss on corrupted
    4-frame windows (targets = adapted next-frame features, detached) + rho * relative residual penalty."""
    e2 = c['e2pred']; rho = float(e2['rho'])
    seqs = build_sequence_cache(c, root, env, base)
    assert seqs['labels'] == data['train']['labels'] and len(seqs['h']) == len(data['train']['h'])
    model = new_adapter(initial, 'e2pred')
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 12288
    fixed = {k: v.detach().clone() for k, v in model.named_parameters() if not v.requires_grad}
    with torch.no_grad():
        h = data['val']['h'][:4].cuda()
        assert torch.equal(model(h), initial(h))
    dyn = Dynamics().cuda().eval().requires_grad_(False)
    dyn.load_state_dict(torch.load(Path(c['pusht_source'])/'dynamics.pt', weights_only=True))
    dyn_hash = tensor_hash(dyn)
    opt = torch.optim.AdamW(params, lr=c['lr'], weight_decay=.01)
    rng, batch_hash, trace = np.random.default_rng(c['batch_seed']), hashlib.sha256(), []
    b, t = c['batch'], seqs['context']+1
    for step in range(1, c['steps']+1):
        ids = rng.integers(len(seqs['h']), size=b)
        batch_hash.update(ids.tobytes())
        h = seqs['h'][ids].cuda(); p = seqs['p'][ids].cuda(); a = seqs['a'][ids].cuda()
        z, z0 = lora_with_reference(model, h.flatten(0, 1))
        rel_sq = (z-z0).square().mean()/z0.square().mean().clamp_min(1e-8)
        seq = dyn.pack(z.reshape(b, t, 196, 384), p, a)
        pred_loss = prediction_loss(dyn(seq[:, :-1]), seq)
        loss = pred_loss + rho*rel_sq
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step%100 == 0:
            with torch.no_grad():
                seq0 = dyn.pack(z0.reshape(b, t, 196, 384), p, a)
                frozen_loss = float(prediction_loss(dyn(seq0[:, :-1]), seq0))
            val = validation(model, data['val'])
            trace.append({'step': step, 'loss': float(loss.detach()), 'prediction_loss': float(pred_loss.detach()),
                          'residual_penalty': float((rho*rel_sq).detach()), 'relative_residual': float(rel_sq.detach().sqrt()),
                          'prediction_loss_frozen_same_batch': frozen_loss,
                          'validation_clean_target_mse': val, 'validation_clean_target_mse_mean': float(np.mean(list(val.values())))})
            print('TRAIN', env, 'e2pred', {k: v for k, v in trace[-1].items() if k != 'validation_clean_target_mse'}, flush=True)
    for k, v in model.named_parameters():
        if k in fixed:
            assert torch.equal(v, fixed[k]), k
    assert tensor_hash(dyn) == dyn_hash
    dest = root/env/'e2pred'
    dest.mkdir()
    torch.save(model.state_dict(), dest/'tail.pt')
    collapse = frame_variance_ratio(c, root, base, initial, model)
    record = {'initial': before, 'final': validation(model, data['val']), 'trace': trace,
              'steps': c['steps'], 'parameters': 12288, 'batch_sha256': batch_hash.hexdigest(),
              'all_frozen_weights_unchanged': True, 'predictor_unchanged': True, 'predictor_sha256': digest(Path(c['pusht_source'])/'dynamics.pt'),
              'checkpoint_sha256': digest(dest/'tail.pt'),
              'objective': {'loss': 'rswm.pilot.prediction_loss (teacher-forced, targets = adapted next-frame features, detached) + rho * ||z - z_frozen||^2 / ||z_frozen||^2',
                            'rho': rho, 'context_frames': seqs['context'], 'stride': seqs['stride'], 'window_rule': 'frames [s, s+5, s+10, s+15], s = min(anchor, T-16); anchor = single-frame example frame',
                            'corruption': 'all frames of a window share the single-frame example layout and severity', 'clean_target_used_in_loss': False,
                            'sequences': len(seqs['h']), 'sequence_cache_seconds': seqs['seconds']},
              'collapse_check': collapse}
    save_json(dest/'training.json', record)
    save_json(dest/'windows.json', seqs['windows'])
    del model, opt, fixed, dyn, seqs
    torch.cuda.empty_cache()
    return record


def train(c, root, env):
    out = root/env
    assert not (out/'TRAIN_DONE').exists()
    start = time.monotonic()
    base, initial = setup(c, root, env)
    data = build_cache(c, root, env, base, initial)
    save_json(out/'baseline_validation.json', validation(initial, data['val']))
    records = {}
    for arm in trained_arms(c):
        torch.manual_seed(c['training_seed'])
        if arm == 'e2pred':
            records[arm] = train_e2pred(c, root, env, base, initial, data, validation(initial, data['val']))
            continue
        if arm in PREDICTOR_ARMS:
            records[arm] = train_predft(c, root, env, base, initial, data, validation(initial, data['val']), arm)
            continue
        model = new_adapter(initial, arm)
        params = [p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params) == 12288
        fixed = {k: v.detach().clone() for k, v in model.named_parameters() if not v.requires_grad}
        with torch.no_grad():
            h = data['val']['h'][:4].cuda()
            assert torch.equal(model(h), initial(h))
        before = validation(model, data['val'])
        opt = torch.optim.AdamW(params, lr=c['lr'], weight_decay=.01)
        rng, batch_hash, trace = np.random.default_rng(c['batch_seed']), hashlib.sha256(), []
        for step in range(1, c['steps']+1):
            ids = rng.integers(len(data['train']['h']), size=c['batch'])
            batch_hash.update(ids.tobytes())
            loss = (model(data['train']['h'][ids].cuda())-data['train']['target'][ids].cuda()).square().mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step%100 == 0:
                trace.append({'step': step, 'loss': float(loss.detach())})
                print('TRAIN', env, arm, trace[-1], flush=True)
        for k, v in model.named_parameters():
            if k in fixed:
                assert torch.equal(v, fixed[k]), k
        dest = out/arm
        dest.mkdir()
        torch.save(model.state_dict(), dest/'tail.pt')
        records[arm] = {'initial': before, 'final': validation(model, data['val']), 'trace': trace,
            'steps': c['steps'], 'parameters': 12288, 'batch_sha256': batch_hash.hexdigest(),
            'all_frozen_weights_unchanged': True, 'checkpoint_sha256': digest(dest/'tail.pt')}
        save_json(dest/'training.json', records[arm])
        del model, opt, fixed
    assert len({r['batch_sha256'] for r in records.values()}) == 1
    checked(c, root)
    save_json(out/'training_summary.json', records)
    save_json(out/'training_timing.json', {'seconds': time.monotonic()-start})
    (out/'TRAIN_DONE').write_text(f'Fixed-budget adapters {trained_arms(c)} completed and verified.\n')
    print('TRAIN_DONE', env, round(time.monotonic()-start, 1), flush=True)


def load_tails(c, root, env, initial):
    assert (root/env/'TRAIN_DONE').exists()
    tails = {'baseline': initial}
    for arm in trained_arms(c):
        record = json.loads((root/env/arm/'training.json').read_text())
        if arm in PREDICTOR_ARMS:
            assert digest(root/env/arm/'predictor.pt') == record['checkpoint_sha256']
            if arm not in ENCODER_ARMS:
                tails[arm] = initial
                continue
            assert digest(root/env/arm/'tail.pt') == record['tail_sha256']
        else:
            assert digest(root/env/arm/'tail.pt') == record['checkpoint_sha256']
        tails[arm] = new_adapter(initial, arm)
        tails[arm].load_state_dict(torch.load(root/env/arm/'tail.pt', weights_only=True))
        tails[arm].eval().requires_grad_(False)
    return tails


def load_predictors(c, root, env, source):
    """Per arm: the frozen official predictor, or for predft / joint / bisim / bisim_norho a fresh copy carrying that arm's trained LoRA + LayerNorm
    parameters (predictor.pt); SDPA inference path installed on every model."""
    frozen = Dynamics().cuda().eval().requires_grad_(False)
    frozen.load_state_dict(torch.load(source, weights_only=True))
    install(frozen)
    models = {}
    for arm in c['arms']:
        if arm not in PREDICTOR_ARMS:
            models[arm] = frozen
            continue
        m = Dynamics().cuda().eval().requires_grad_(False)
        m.load_state_dict(torch.load(source, weights_only=True))
        adapt_predictor(m, int(c.get('predft', {}).get('rank', 4)))
        state = torch.load(root/env/arm/'predictor.pt', weights_only=True)
        named = dict(m.named_parameters())
        assert set(state) == {k for k, v in named.items() if v.requires_grad}, arm
        with torch.no_grad():
            for k, v in state.items():
                named[k].copy_(v)
        m.eval().requires_grad_(False)
        install(m)
        models[arm] = m
    return frozen, models


@torch.inference_mode()
def pusht(c, root, shard):
    out = root/'pusht'; frames_dir = out/f'frames_{shard}'
    frames_dir.mkdir()
    base, initial = setup(c, root, 'pusht')
    tails = load_tails(c, root, 'pusht', initial)
    model, models = load_predictors(c, root, 'pusht', Path(c['pusht_source'])/'dynamics.pt')
    model_hash = tensor_hash(model); model_hashes = {arm: tensor_hash(m) for arm, m in models.items()}
    tasks = json.loads((out/'tasks.json').read_text())['tasks'][shard::2]
    layouts = json.loads((out/'layouts.json').read_text())
    rows = []; start = time.monotonic()
    precision = 'fp32' if os.environ.get('RSWM_PLAN_FP32') == '1' else 'fp16_autocast'
    total = len(tasks)*len(c['pusht_conditions'])*len(c['arms'])
    for task in tasks:
        spec = layouts[str(task['id'])]
        goalenv, _, goalobs = replay(task, len(task['raw_actions']))
        goalenv.close(); goalstate = np.asarray(task['goal_state'])
        model = models[c['arms'][0]]  # a / p embeddings are identical across arms; the goal uses the frozen tail
        goal = model.pack(visual(base, initial, goalobs)[None, None], normalized_proprio(goalobs)[None, None], torch.zeros(1, 1, 10, device='cuda'))[0, 0]
        for condition in c['pusht_conditions']:
            for arm in c['arms']:
                model = models[arm]  # frozen official predictor, or the arm's adapted copy (predft / joint)
                env, history, obs = replay(task, 10)
                np.testing.assert_array_equal(env._get_obs(), task['history_state'])
                def rendered(o, t):
                    return dict(o, visual=corrupt(o['visual'], spec, condition, c['eval_severity'], t))
                seen = [rendered(o, t) for o, t in zip(history, [0, 5, 10])]
                hist = model.pack(torch.stack([visual(base, tails[arm], o) for o in seen])[None],
                    torch.stack([normalized_proprio(o) for o in history])[None], history_actions(task).cuda()[None])[0]
                rng = torch.Generator(device='cuda').manual_seed(task['seed'])
                mu = torch.zeros(5, 10, device='cuda')
                trace = [metrics(env, goalstate)]; states = [env._get_obs().tolist()]
                actions = []; images = [seen[-1]['visual']]
                fractions = [occluded_fraction(obs['visual'], spec, condition, c['eval_severity'], 10)]
                tick = time.monotonic()
                for cycle in range(10):
                    horizon = remaining_horizon(cycle)
                    mu = plan(model, hist, goal, SimpleNamespace(samples=c['planner']['samples'],
                        iterations=c['planner']['iterations'], horizon=horizon, return_best=False), rng, mu[:horizon])
                    action = mu[0].clone(); hist[-1, :, 394:] = model.a(action[None, None])[0, 0]
                    raw = (action.cpu().reshape(5, 2)*ACTION_STD+ACTION_MEAN).numpy()
                    obs = execute_chunk(env, raw); rawtime = 15+cycle*5; seen = rendered(obs, rawtime)
                    new = model.pack(visual(base, tails[arm], seen)[None, None], normalized_proprio(obs)[None, None], torch.zeros(1, 1, 10, device='cuda'))[0]
                    hist = torch.cat((hist[1:], new), 0)
                    mu = torch.cat((mu[1:], torch.zeros_like(mu[:1])), 0)
                    trace.append(metrics(env, goalstate)); states.append(env._get_obs().tolist())
                    actions.append(raw.tolist()); images.append(seen['visual'])
                    fractions.append(occluded_fraction(obs['visual'], spec, condition, c['eval_severity'], rawtime))
                hold, _ = hold_trace(env, goalstate, 10); env.close()
                row = {'id': task['id'], 'cohort': task['cohort'], 'condition': condition, 'arm': arm,
                    'states': states, 'goal_state': task['goal_state'], 'actions': actions, 'trace': trace,
                    'final': trace[-1], 'held': hold[-1], 'occluded_fractions': fractions, 'seconds': time.monotonic()-tick,
                    'precision': precision}
                rows.append(row)
                save_json(out/f'controls_{shard}.json', rows)
                np.savez_compressed(frames_dir/f"{task['id']}_{condition}_{arm}.npz", frames=np.stack(images), goal=goalobs['visual'])
                print('CONTROL', shard, len(rows), '/'+str(total), task['id'], condition, arm, round(row['final']['coverage'], 4), row['final']['success'], round(row['seconds'], 1), flush=True)
    model = models[c['arms'][0]]
    assert all(tensor_hash(m) == model_hashes[arm] for arm, m in models.items())
    assert len(rows) == len(tasks)*len(c['pusht_conditions'])*len(c['arms'])
    checked(c, root)
    save_json(out/f'verification_{shard}.json', {'count': len(rows), 'frozen_predictor_unchanged': True, 'precision': precision,
        'adapted_predictors_unchanged': True, 'predictor_arms': [a for a in c['arms'] if a in PREDICTOR_ARMS],
        'seconds': time.monotonic()-start, 'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
    (out/f'DONE_{shard}').write_text('All shard controls completed and hashes verified.\n')


def inverse_proprio(model, embedded, mean, std):
    layer = model.p.patch_embed
    weight = layer.weight[:, :, 0]
    if int(torch.linalg.matrix_rank(weight)) != weight.shape[1]:
        raise ValueError('Proprio embedding is not injective')
    normalized = (embedded-layer.bias) @ torch.linalg.pinv(weight).T
    return normalized*std+mean


@torch.inference_mode()
def wall(c, root):
    assert 'wall' in envs(c), 'Wall is disabled in this configuration (envs)'
    out = root/'wall'; start = time.monotonic()
    base, initial = setup(c, root, 'wall')
    tails = load_tails(c, root, 'wall', initial)
    model = WallDynamics(2).cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(Path(c['wall_source'])/'dynamics.pt', weights_only=True))
    install(model); before = tensor_hash(model)
    protocol = json.loads(Path(c['wall_protocol']).read_text())
    am, ast, pm, pst = [torch.tensor(protocol[k], device='cuda') for k in ('action_mean', 'action_std', 'proprio_mean', 'proprio_std')]
    ds = WallDataset(data_path=c['wall_data'])
    ids = json.loads((out/'split.json').read_text())['test']
    layouts = json.loads((out/'layouts.json').read_text())
    clean, states, proprios, actions, mids, capture = [], [], [], [], {}, []
    for condition in c['wall_conditions']:
        mids[condition] = []
    image_hash = hashlib.sha256()
    for j, tid in enumerate(ids):
        obs, _, state, _ = ds.get_frames(tid, list(range(0, 50, 5)))
        images = obs['visual'].permute(0, 2, 3, 1).numpy()*255
        image_hash.update(images.tobytes())
        h = prefix(base, images); clean.append(initial(h).cpu())
        states.append(state); proprios.append((obs['proprio'].cuda()-pm)/pst)
        actions.append(((ds.actions[tid, :50].cuda()-am)/ast).reshape(10, 10))
        spec = layouts[str(tid)]
        for condition in c['wall_conditions']:
            hs = h if condition == 'clean' else prefix(base, [corrupt(im, spec, condition, c['eval_severity'], k*5) for k, im in enumerate(images)])
            mids[condition].append(hs.cpu())
        if (j+1)%10 == 0:
            print('WALL_CACHE', j+1, '/', len(ids), round(time.monotonic()-start, 1), flush=True)
    truth = torch.stack(states).cuda(); target = torch.stack(clean).cuda()
    prop = torch.stack(proprios); acts = torch.stack(actions)
    roundtrip = inverse_proprio(model, model.p(prop), pm, pst)
    inverse_error = float((roundtrip-truth).abs().max())
    assert inverse_error < 1e-4
    rows, arrays = [], {}
    persistence = (truth[:, :1]-truth[:, 1:]).norm(dim=-1)
    for condition in c['wall_conditions']:
        h = torch.stack(mids[condition]).flatten(0, 1)
        for arm in c['arms']:
            z = torch.cat([tails[arm](x.cuda()).cpu() for x in h.split(16)]).reshape(len(ids), 10, 196, 384).cuda()
            seq = model.pack(z, prop, acts)
            current = seq[:, :1].clone(); future, latent_errors = [], []
            for k in range(9):
                pred = model(current)
                future.append(inverse_proprio(model, pred[:, 0, :, 384:394].mean(1), pm, pst))
                latent_errors.append((pred[:, 0, :, :384]-target[:, k+1]).square().mean((1, 2)))
                current = torch.cat((pred[..., :-10], model.a(acts[:, k+1:k+2]).unsqueeze(-2).expand(len(ids), 1, 196, 10)), -1)
            positions = torch.stack(future, 1); errors = (positions-truth[:, 1:]).norm(dim=-1)
            one_positions = []
            for k in range(9):
                pred = model(seq[:, k:k+1])
                one_positions.append(inverse_proprio(model, pred[:, 0, :, 384:394].mean(1), pm, pst))
            one_error = (torch.stack(one_positions, 1)-truth[:, 1:]).norm(dim=-1)
            feature_error = (z-target).square().mean((1, 2, 3))
            latent_errors = torch.stack(latent_errors, 1)
            arrays[condition+'/'+arm] = {'position_errors': errors.cpu(), 'positions': positions.cpu(),
                'latent_mse': latent_errors.cpu(), 'one_step_errors': one_error.cpu(), 'input_feature_mse': feature_error.cpu()}
            for j, tid in enumerate(ids):
                rows.append({'id': tid, 'condition': condition, 'arm': arm,
                    'position_errors': errors[j].tolist(), 'latent_mse': latent_errors[j].tolist(),
                    'one_step_position_mean': float(one_error[j].mean()), 'input_feature_mse': float(feature_error[j]),
                    'repeat_last_errors': persistence[j].tolist()})
            print('WALL_SCORE', condition, arm, 'position', round(float(errors[:, [0, 2, 4, 8]].mean()), 4), flush=True)
            save_json(out/'controls.json', rows)
    torch.save({'curves': arrays, 'ids': ids, 'truth': truth.cpu(), 'repeat_last': persistence.cpu()}, out/'curves.pt')
    assert tensor_hash(model) == before
    checked(c, root)
    save_json(out/'verification.json', {'count': len(rows), 'test_trajectories': len(ids),
        'frozen_predictor_unchanged': True, 'proprio_inverse_max_error': inverse_error,
        'clean_test_images_sha256': image_hash.hexdigest(), 'seconds': time.monotonic()-start})
    (out/'DONE').write_text('All Wall prediction evaluations completed and verified.\n')
    print('WALL_DONE', len(rows), flush=True)


def summarize(c, root):
    checked(c, root)
    active = envs(c)
    assert all((root/'pusht'/f'DONE_{i}').exists() for i in range(2)) and ('wall' not in active or (root/'wall/DONE').exists())
    push = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    w = json.loads((root/'wall/controls.json').read_text()) if 'wall' in active else []
    groups = {env: {} for env in active}
    reference = None
    if 'baseline' not in c['arms']:  # frozen rows of a finished run with identical tasks / layouts / precision (not re-run)
        ref = Path(c['baseline_reference'])
        ours = json.loads((root/'pusht/tasks.json').read_text()); theirs = json.loads((ref/'pusht/tasks.json').read_text())
        assert [t['id'] for t in ours['tasks']] == [t['id'] for t in theirs['tasks']] and ours['tasks'] == theirs['tasks']
        assert json.loads((root/'pusht/layouts.json').read_text()) == json.loads((ref/'pusht/layouts.json').read_text())
        ref_rows = [r for r in sum([json.loads((ref/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], []) if r['arm'] == 'baseline']
        assert {r['precision'] for r in ref_rows} == {r['precision'] for r in push}
        push_all = push + [r for r in ref_rows if r['condition'] in c['pusht_conditions']]
        reference = {'path': str(ref), 'baseline_controls': len(ref_rows), 'tasks_identical': True, 'layouts_identical': True}
    else:
        push_all = push
    lines = ['Visual challenge suite v1 completed.', 'PushT: mean final overlap (%); Wall: mean h1/3/5/9 position error (lower is better).']
    for env, rows, conditions in [(e, r, c[e+'_conditions']) for e, r in [('pusht', push), ('wall', w)] if e in active]:
        n = len(json.loads((root/'pusht/tasks.json').read_text())['tasks']) if env == 'pusht' else c['wall_test']
        assert len(rows) == len({(r['id'], r['condition'], r['arm']) for r in rows}) == n*len(conditions)*len(c['arms'])
        pool = push_all if env == 'pusht' else rows
        arms_all = c['arms'] + (['baseline'] if reference and env == 'pusht' else [])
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
                if reference and arm == 'baseline':
                    g['from_reference'] = reference['path']
                groups[env][condition][arm] = g
            metric = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
            lines.append(env+' '+condition+': '+', '.join(f"{a}={groups[env][condition][a][metric]:.3f}" for a in arms_all))
    if reference:
        groups['baseline_reference'] = reference
    save_json(root/'results.json', groups)
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(active), 1, figsize=(11, 4*len(active)), squeeze=False)
    width = .8/len(c['arms'])
    for ax, env in zip(axes[:, 0], active):
        conditions = c[env+'_conditions']; x = np.arange(len(conditions))
        key = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
        plot_arms = c['arms'] + (['baseline'] if reference and env == 'pusht' else [])
        width = .8/len(plot_arms)
        for j, arm in enumerate(plot_arms):
            ax.bar(x+(j-(len(plot_arms)-1)/2)*width, [groups[env][v][arm][key] for v in conditions], width*.96, label=arm + (' (reference run)' if arm == 'baseline' and reference else ''))
        ax.set_xticks(x, conditions); ax.set_title(env+' — '+('six paired tasks; higher is better' if env == 'pusht' else '30 held-out trajectories; lower is better'))
        ax.set_ylabel('Final block overlap (%)' if env == 'pusht' else 'Mean position error'); ax.grid(axis='y', alpha=.2); ax.legend()
    fig.suptitle('Visual robustness pilot: fixed predictors; one adapter training seed')
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    save_json(root/'verification.json', {'pusht_controls': len(push), 'wall_rollouts': len(w),
        'hashes_verified': True, 'duplicate_combinations': False, 'training_seed_count': 1})
    (root/'DONE').write_text(f'Environments {active} and complete benchmark matrix finished.\n')
    print('\n'.join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['init', 'train', 'pusht', 'wall', 'summarize'])
    ap.add_argument('--config', default=CONFIG)
    ap.add_argument('--env', choices=['pusht', 'wall'])
    ap.add_argument('--shard', type=int, choices=[0, 1])
    args = ap.parse_args(); c, root = settings(args.config)
    try:
        if args.command == 'init': init(c, root, args.config)
        elif args.command == 'train':
            assert args.env is not None; train(c, root, args.env)
        elif args.command == 'pusht':
            assert args.shard is not None; pusht(c, root, args.shard)
        elif args.command == 'wall': wall(c, root)
        else: summarize(c, root)
    except Exception:
        if root.exists():
            (root/f'FAILED_{args.command}_{args.env}_{args.shard}.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
