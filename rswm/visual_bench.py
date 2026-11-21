"""Small reproducible visual benchmark: PushT planning and Wall prediction."""
import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont
from rswm.pilot import Dynamics, save_json
from rswm.pusht_control import (DinoTail, DualDinoLoRA, visual, normalized_proprio,
                               metrics, plan, ACTION_MEAN, ACTION_STD)
from rswm.pusht_independent import replay, history_actions, digest
from rswm.pusht_hard_tasks import generate
from rswm.pusht_hard_comparison import check_reference
from rswm.pusht_corrected_comparison import remaining_horizon
from rswm.pusht_retention import execute_chunk, hold_trace
from rswm.pusht_visual_occlusion import prefix, tensor_hash
from rswm.visual_occlusion import ContextResidualHead
from rswm.visual_bench_corruptions import corrupt, make_layout, occluded_fraction
from rswm.wall_pilot import WallDynamics
from rswm.eval.fast_attention import install
from datasets.pusht_dset import PushTDataset
from datasets.wall_dset import WallDataset

CONFIG = 'configs/experiment/visual_bench_pilot.yaml'
CODE = ['rswm/visual_bench.py', 'rswm/visual_bench_corruptions.py',
        'rswm/pusht_visual_occlusion.py', 'rswm/visual_occlusion.py',
        'rswm/pusht_control.py', 'rswm/pusht_independent.py',
        'rswm/pusht_hard_tasks.py', 'rswm/pusht_hard_comparison.py',
        'rswm/pusht_corrected_comparison.py', 'rswm/pusht_retention.py',
        'rswm/models/dino_lora.py', 'rswm/wall_pilot.py', 'rswm/finetune_pilot.py',
        'rswm/eval/fast_attention.py', 'rswm/pilot.py']


def settings(path=CONFIG):
    c = yaml.safe_load(Path(path).read_text())
    return c, Path(c['output'])


def checked(c, root):
    p = json.loads((root/'protocol.json').read_text())
    assert p['settings'] == c
    for f, h in p['hashes'].items():
        assert digest(f) == h, f
    return p


def source_paths(c):
    return [str(Path(c['pusht_source'])/n) for n in ('tail.pt', 'dynamics.pt')] + [
        str(Path(c['wall_source'])/n) for n in ('encoder_tail.pt', 'dynamics.pt')] + [
        c['wall_protocol'], str(Path(c['wall_data'])/'split.json')]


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
    for env in ('pusht', 'wall'):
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
    layouts, preview, invariance = {}, [], []
    for task in tasks['tasks']:
        env, history, obs = replay(task, 10)
        layout = make_layout(obs['visual'], 'pusht', task['id']+60000000, origin=10)
        layouts[str(task['id'])] = layout
        preview.append((str(task['id'])+' '+task['cohort'], [corrupt(obs['visual'], layout, v, time=10) for v in c['pusht_conditions']]))
        for j, a in enumerate(task['raw_actions'][10:]):
            state = env._get_obs().copy()
            for condition in c['pusht_conditions']:
                corrupt(obs['visual'], layout, condition, time=10+j)
            np.testing.assert_array_equal(state, env._get_obs())
            obs, _, _, _ = env.step(np.asarray(a))
            np.testing.assert_array_equal(env._get_obs(), task['reference_states'][11+j])
        env.close()
        invariance.append({'id': task['id'], 'all_conditions_physics_unchanged': True})
    save_json(root/'pusht/tasks.json', tasks)
    save_json(root/'pusht/layouts.json', layouts)
    save_json(root/'pusht/reference_checks.json', references)
    save_json(root/'pusht/render_invariance.json', invariance)
    contact_sheet(preview, c['pusht_conditions'], root/'pusht/visual_preview.png')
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
    locked = CODE + source_paths(c) + [config_path, str(root/'prespecified.json')]
    locked += [str(root/'pusht'/f) for f in ('tasks.json', 'layouts.json', 'reference_checks.json', 'render_invariance.json')]
    locked += [str(root/'wall'/f) for f in ('split.json', 'layouts.json')]
    save_json(root/'protocol.json', prespec | {'hashes': {f: digest(f) for f in locked}})
    print('INIT_DONE', len(tasks['tasks']), 'PushT tasks;', len(ids['test']), 'Wall trajectories', flush=True)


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
    wall_ids = json.loads((root/'wall/split.json').read_text())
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
                        ims.append(corrupt(im, layout, condition, lv))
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
    return (ContextResidualHead(copy.deepcopy(initial)) if arm == 'head' else DualDinoLoRA(initial, 4, .1)).cuda().eval()


def train(c, root, env):
    out = root/env
    assert not (out/'TRAIN_DONE').exists()
    start = time.monotonic()
    base, initial = setup(c, root, env)
    data = build_cache(c, root, env, base, initial)
    save_json(out/'baseline_validation.json', validation(initial, data['val']))
    records = {}
    for arm in ('head', 'lora'):
        torch.manual_seed(c['training_seed'])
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
    assert records['head']['batch_sha256'] == records['lora']['batch_sha256']
    checked(c, root)
    save_json(out/'training_summary.json', records)
    save_json(out/'training_timing.json', {'seconds': time.monotonic()-start})
    (out/'TRAIN_DONE').write_text('Both fixed-budget adapters completed and verified.\n')
    print('TRAIN_DONE', env, round(time.monotonic()-start, 1), flush=True)


def load_tails(c, root, env, initial):
    assert (root/env/'TRAIN_DONE').exists()
    tails = {'baseline': initial}
    for arm in ('head', 'lora'):
        record = json.loads((root/env/arm/'training.json').read_text())
        assert digest(root/env/arm/'tail.pt') == record['checkpoint_sha256']
        tails[arm] = new_adapter(initial, arm)
        tails[arm].load_state_dict(torch.load(root/env/arm/'tail.pt', weights_only=True))
        tails[arm].eval().requires_grad_(False)
    return tails


@torch.inference_mode()
def pusht(c, root, shard):
    out = root/'pusht'; frames_dir = out/f'frames_{shard}'
    frames_dir.mkdir()
    base, initial = setup(c, root, 'pusht')
    tails = load_tails(c, root, 'pusht', initial)
    model = Dynamics().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(Path(c['pusht_source'])/'dynamics.pt', weights_only=True))
    install(model); model_hash = tensor_hash(model)
    tasks = json.loads((out/'tasks.json').read_text())['tasks'][shard::2]
    layouts = json.loads((out/'layouts.json').read_text())
    rows = []; start = time.monotonic()
    for task in tasks:
        spec = layouts[str(task['id'])]
        goalenv, _, goalobs = replay(task, len(task['raw_actions']))
        goalenv.close(); goalstate = np.asarray(task['goal_state'])
        goal = model.pack(visual(base, initial, goalobs)[None, None], normalized_proprio(goalobs)[None, None], torch.zeros(1, 1, 10, device='cuda'))[0, 0]
        for condition in c['pusht_conditions']:
            for arm in c['arms']:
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
                    'final': trace[-1], 'held': hold[-1], 'occluded_fractions': fractions, 'seconds': time.monotonic()-tick}
                rows.append(row)
                save_json(out/f'controls_{shard}.json', rows)
                np.savez_compressed(frames_dir/f"{task['id']}_{condition}_{arm}.npz", frames=np.stack(images), goal=goalobs['visual'])
                print('CONTROL', shard, len(rows), '/63', task['id'], condition, arm, round(row['final']['coverage'], 4), row['final']['success'], round(row['seconds'], 1), flush=True)
    assert tensor_hash(model) == model_hash
    assert len(rows) == len(tasks)*len(c['pusht_conditions'])*len(c['arms'])
    checked(c, root)
    save_json(out/f'verification_{shard}.json', {'count': len(rows), 'frozen_predictor_unchanged': True,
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
    assert all((root/'pusht'/f'DONE_{i}').exists() for i in range(2)) and (root/'wall/DONE').exists()
    push = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    w = json.loads((root/'wall/controls.json').read_text())
    groups = {'pusht': {}, 'wall': {}}
    lines = ['Visual challenge suite v1 completed.', 'PushT: mean final overlap (%); Wall: mean h1/3/5/9 position error (lower is better).']
    for env, rows, conditions in [('pusht', push, c['pusht_conditions']), ('wall', w, c['wall_conditions'])]:
        n = 6 if env == 'pusht' else c['wall_test']
        assert len(rows) == len({(r['id'], r['condition'], r['arm']) for r in rows}) == n*len(conditions)*3
        for condition in conditions:
            groups[env][condition] = {}
            for arm in c['arms']:
                rr = sorted([r for r in rows if r['condition'] == condition and r['arm'] == arm], key=lambda r: r['id'])
                bb = sorted([r for r in rows if r['condition'] == condition and r['arm'] == 'baseline'], key=lambda r: r['id'])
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
                groups[env][condition][arm] = g
            metric = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
            lines.append(env+' '+condition+': '+', '.join(f"{a}={groups[env][condition][a][metric]:.3f}" for a in c['arms']))
    save_json(root/'results.json', groups)
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    for ax, env in zip(axes, ['pusht', 'wall']):
        conditions = c[env+'_conditions']; x = np.arange(len(conditions))
        key = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
        for j, arm in enumerate(c['arms']):
            ax.bar(x+(j-1)*.25, [groups[env][v][arm][key] for v in conditions], .24, label=arm)
        ax.set_xticks(x, conditions); ax.set_title(env+' — '+('six paired tasks; higher is better' if env == 'pusht' else '30 held-out trajectories; lower is better'))
        ax.set_ylabel('Final block overlap (%)' if env == 'pusht' else 'Mean position error'); ax.grid(axis='y', alpha=.2); ax.legend()
    fig.suptitle('Visual robustness pilot: fixed predictors; one adapter training seed')
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    save_json(root/'verification.json', {'pusht_controls': len(push), 'wall_rollouts': len(w),
        'hashes_verified': True, 'duplicate_combinations': False, 'training_seed_count': 1})
    (root/'DONE').write_text('Both environments and complete benchmark matrix finished.\n')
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
