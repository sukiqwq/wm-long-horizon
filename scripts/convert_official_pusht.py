"""Rebuild the fixed PushT predictor and DINO tail for rswm.visual_bench from the authors' checkpoint.

Writes outputs/pusht_official_checkpoint/{dynamics.pt, tail.pt, conversion.json, payload_keys.json}:
  * dynamics.pt : rswm.pilot.Dynamics state_dict (f = predictor, a = action_encoder, p = proprio_encoder),
                  strict-loaded from the authors' pickled modules;
  * tail.pt     : DinoTail(torch.hub dinov2_vits14) state_dict (last two blocks + norm, frozen);
  * conversion.json : max |upstream VWorldModel.predict - Dynamics| on real inputs (20 valid trajectories x 4 frames,
                  stride 5) and the encoder split check, sha256 of both files vs the teammate's reported digests.
Needs one GPU (dino_wm's ViTPredictor builds its causal mask on cuda).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from rswm import compat
compat.setup_upstream()
from rswm.pilot import Dynamics, save_json
from rswm.finetune_pilot import DinoTail
from rswm.eval.rollout import load_world_model
from datasets.pusht_dset import PushTDataset
from datasets.img_transforms import default_transform


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload_summary(payload):
    out = {'top_level_keys': sorted(payload.keys()), 'fields': {}}
    for k, v in payload.items():
        if isinstance(v, torch.nn.Module):
            out['fields'][k] = {'kind': 'module', 'class': type(v).__name__, 'parameters': sum(p.numel() for p in v.parameters())}
        elif isinstance(v, torch.optim.Optimizer) or hasattr(v, 'state_dict') and 'Optimizer' in type(v).__name__:
            sd = v.state_dict()
            steps = sorted({int(s['step']) for s in sd['state'].values() if 'step' in s})
            out['fields'][k] = {'kind': 'optimizer', 'class': type(v).__name__, 'param_states': len(sd['state']),
                                'distinct_step_counts': steps, 'param_groups': [{a: (list(b) if isinstance(b, tuple) else b) for a, b in g.items() if a != 'params'} for g in sd['param_groups']]}
        elif isinstance(v, dict):
            out['fields'][k] = {'kind': 'dict', 'keys': sorted(v.keys())[:20], 'n': len(v)}
        elif isinstance(v, (int, float, str, list)):
            out['fields'][k] = {'kind': 'scalar', 'value': v}
        else:
            out['fields'][k] = {'kind': type(v).__name__}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='data/checkpoints/dino_wm/outputs/pusht')
    ap.add_argument('--epoch', default='latest')
    ap.add_argument('--out', default='outputs/pusht_official_checkpoint')
    ap.add_argument('--data', default='data/pusht_noise/val')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--reported-tail', default='1e5f808f...c16ef4')
    ap.add_argument('--reported-dynamics', default='e329afe6...c5a5213')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    ckpt = Path(args.source)/'checkpoints'/f'model_{args.epoch}.pth'
    payload = torch.load(ckpt, map_location='cpu', weights_only=False)
    summary = payload_summary(payload) | {'checkpoint': str(ckpt), 'checkpoint_sha256': sha256(ckpt)}
    save_json(out/'payload_keys.json', summary)

    # ---- predictor / action / proprio -> Dynamics (strict) ------------------------------------------
    dyn = Dynamics().cuda().eval().requires_grad_(False)
    dyn.f.load_state_dict(payload['predictor'].state_dict(), strict=True)
    dyn.a.load_state_dict(payload['action_encoder'].state_dict(), strict=True)
    dyn.p.load_state_dict(payload['proprio_encoder'].state_dict(), strict=True)
    torch.save(dyn.state_dict(), out/'dynamics.pt')
    base = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').cuda().eval().requires_grad_(False)
    tail = DinoTail(base).cuda().eval().requires_grad_(False)
    torch.save(tail.state_dict(), out/'tail.pt')

    # ---- compare one-step outputs on real inputs ------------------------------------------------------
    vwm, train_cfg, epoch = load_world_model(args.source, args.epoch)
    assert int(train_cfg.concat_dim) == 1 and int(train_cfg.num_hist) == 3 and int(train_cfg.frameskip) == 5
    ds = PushTDataset(data_path=args.data, transform=default_transform(224))
    ids = [i for i, n in enumerate(ds.seq_lengths) if n >= 30][:args.n]
    assert len(ids) == args.n
    frames = [10, 15, 20, 25]
    worst_pred, worst_enc, worst_pack = 0., 0., 0.
    with torch.no_grad():
        for tid in ids:
            obs, _, _, _ = ds.get_frames(tid, frames)
            visual = obs['visual'][None].cuda(); proprio = obs['proprio'][None].cuda()
            act = ds.actions[tid, frames[0]:frames[0]+20].reshape(1, 4, 10).cuda()
            seq_up = vwm.encode({'visual': visual, 'proprio': proprio}, act)           # (1, 4, 196, 404)
            pred_up = vwm.predict(seq_up[:, :3])
            z_vis = seq_up[..., :384]
            seq_dyn = dyn.pack(z_vis, proprio, act)
            worst_pack = max(worst_pack, float((seq_dyn-seq_up).abs().max()))
            pred_dyn = dyn(seq_dyn[:, :3])
            worst_pred = max(worst_pred, float((pred_dyn-pred_up).abs().max()))
            # encoder split check: frozen prefix + DinoTail == upstream DinoV2Encoder on the same transformed frames
            x = vwm.encoder_transform(visual[0])
            h = base.prepare_tokens_with_masks(x)
            for blk in base.blocks[:-2]:
                h = blk(h)
            worst_enc = max(worst_enc, float((tail(h)-z_vis[0]).abs().max()))
    record = {'source_checkpoint': str(ckpt), 'source_sha256': summary['checkpoint_sha256'], 'payload_epoch': epoch,
              'payload_optimizer_steps': summary['fields'].get('predictor_optimizer', {}).get('distinct_step_counts'),
              'strict_load': True, 'n_trajectories': len(ids), 'trajectory_ids': ids, 'frames': frames,
              'max_abs_diff_one_step_prediction': worst_pred, 'max_abs_diff_packed_input': worst_pack,
              'max_abs_diff_encoder_split_vs_upstream': worst_enc,
              'predictor_output_scale': float(pred_up.abs().mean()),
              'files': {}}
    for name, reported in [('tail.pt', args.reported_tail), ('dynamics.pt', args.reported_dynamics)]:
        h = sha256(out/name); head, _, tailpart = reported.partition('...')
        record['files'][name] = {'sha256': h, 'teammate_reported': reported,
                                 'matches_reported_prefix_suffix': h.startswith(head) and h.endswith(tailpart)}
    save_json(out/'conversion.json', record)
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
