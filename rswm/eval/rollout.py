"""Phase 1: open-loop rollout evaluation of a trained world model (PROJECT_BRIEF §5).

    python -m rswm.eval.rollout run_dir=/abs/run_dir [epoch=latest horizon=40 split=train min_index=1000 ...]

Protocol (configs/eval.yaml): for every selected trajectory take `num_hist` ground-truth context
frames (frame-skipped, as in training) and roll the predictor out for `horizon` steps with the
dataset's real actions. Predictions are compared with the real frames encoded by the same encoder
(latent metrics), decoded to pixels (PSNR/SSIM/LPIPS and the repeat-last-frame PSNR gain) and
re-rolled with the actions of another evaluation trajectory (action sensitivity).

Outputs in <out_dir>: metrics.json (metric -> horizon -> mean/std/n), curves.npz (per-trajectory
(n_traj, horizon) curves), latents.pt (optional, for rswm.eval.probe), qualitative.png, eval_config.yaml.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import hydra
import numpy as np
import torch
from einops import rearrange
from omegaconf import DictConfig, OmegaConf

from rswm import compat
from rswm.eval import metrics as M

compat.setup_upstream()

MODEL_KEYS = ["encoder", "predictor", "decoder", "proprio_encoder", "action_encoder"]  # dino_wm checkpoint layout


# ----------------------------------------------------------------------------- model / data
def load_world_model(run_dir, epoch="latest", device="cuda"):
    """Rebuild dino_wm's VWorldModel from <run_dir>/hydra.yaml + checkpoints/model_{epoch}.pth.
    Returns (model in eval mode, resolved train config, checkpoint epoch)."""
    run_dir = Path(run_dir)
    train_cfg = OmegaConf.load(run_dir / "hydra.yaml")
    ckpt = run_dir / "checkpoints" / f"model_{epoch}.pth"
    payload = torch.load(ckpt, map_location=device, weights_only=False)  # whole nn.Modules are pickled
    parts = {k: payload[k].to(device) for k in MODEL_KEYS if k in payload and payload[k] is not None}
    if "encoder" not in parts:
        parts["encoder"] = hydra.utils.instantiate(train_cfg.encoder).to(device)
    if "predictor" not in parts:
        raise ValueError(f"no predictor in {ckpt}")
    parts.setdefault("decoder", None)
    model = hydra.utils.instantiate(
        train_cfg.model,
        encoder=parts["encoder"],
        proprio_encoder=parts["proprio_encoder"],
        action_encoder=parts["action_encoder"],
        predictor=parts["predictor"],
        decoder=parts["decoder"],
        proprio_dim=train_cfg.proprio_emb_dim,
        action_dim=train_cfg.action_emb_dim,
        concat_dim=train_cfg.concat_dim,
        num_action_repeat=train_cfg.num_action_repeat,
        num_proprio_repeat=train_cfg.num_proprio_repeat,
    )
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, train_cfg, int(payload.get("epoch", -1))


def load_traj_datasets(train_cfg):
    """dino_wm trajectory datasets {"train", "valid"} built from the run's env config, *without* the
    n_rollout cap so that held-out trajectories beyond the training subset are reachable."""
    ds_cfg = OmegaConf.merge(train_cfg.env.dataset, {"n_rollout": None})
    _, traj_dsets = hydra.utils.instantiate(
        ds_cfg, num_hist=train_cfg.num_hist, num_pred=train_cfg.num_pred, frameskip=train_cfg.frameskip
    )
    return traj_dsets


def select_trajectories(dset, n_traj: int, min_len: int, min_index: int = 0) -> List[int]:
    idx = [i for i in range(min_index, len(dset)) if dset.get_seq_length(i) >= min_len]
    if len(idx) < n_traj:
        raise ValueError(f"only {len(idx)} trajectories with >= {min_len} raw steps from index {min_index}; asked for {n_traj}")
    return idx[:n_traj]


def load_window(dset, idx: int, start: int, n_frames: int, frameskip: int):
    """One trajectory window: n_frames frame-skipped frames from raw frame `start`, with the
    (n_frames - 1) action chunks between them (dino_wm's concat convention)."""
    obs, act, state, _ = dset[idx]
    end = start + (n_frames - 1) * frameskip + 1
    obs = {k: v[start:end:frameskip] for k, v in obs.items()}
    state = state[start:end:frameskip]
    act = rearrange(act[start : end - 1], "(n f) d -> n (f d)", f=frameskip)
    return obs, act, state


def to_unit(img: torch.Tensor) -> torch.Tensor:
    """dino_wm's default_transform normalises images to [-1, 1]; pixel metrics want [0, 1]."""
    return ((img + 1) / 2).clamp(0, 1)


# ----------------------------------------------------------------------------- rollout
@torch.no_grad()
def rollout_latents(model, obs: Dict[str, torch.Tensor], act: torch.Tensor, n_ctx: int):
    """obs: (B, n_ctx + H, ...) frame-skipped window, act: (B, n_ctx + H - 1, A*frameskip).
    Returns predicted obs latents for the H frames after the context (visual (B, H, N, E), proprio (B, H, P))."""
    obs_0 = {k: v[:, :n_ctx] for k, v in obs.items()}
    z_obses, _ = model.rollout(obs_0, act)  # aligned with obs: index j <-> frame j (n_ctx + H entries)
    return {k: v[:, n_ctx:] for k, v in z_obses.items()}


@torch.no_grad()
def decode_frames(model, z_visual: torch.Tensor, z_proprio: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """VQ-VAE decode of (B, T, N, E) latents in time chunks -> images in [0, 1], (B, T, 3, H, W)."""
    outs = []
    for t in range(0, z_visual.shape[1], chunk):
        z = {"visual": z_visual[:, t : t + chunk], "proprio": z_proprio[:, t : t + chunk]}
        outs.append(to_unit(model.decode_obs(z)[0]["visual"]))
    return torch.cat(outs, 1)


def _stack(curves: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {k: torch.cat(v, 0).float().cpu() for k, v in curves.items() if v}


# ----------------------------------------------------------------------------- main
def run(cfg: DictConfig) -> Dict[str, object]:
    t0 = time.time()
    device = cfg.device if torch.cuda.is_available() else "cpu"
    model, train_cfg, ckpt_epoch = load_world_model(cfg.run_dir, cfg.epoch, device)
    n_ctx, fs, H = int(train_cfg.num_hist), int(train_cfg.frameskip), int(cfg.horizon)
    n_frames = n_ctx + H
    dset = load_traj_datasets(train_cfg)[cfg.split]
    min_len = cfg.start + (n_frames - 1) * fs + 1
    if cfg.get("traj_file"):  # explicit trajectory list (scene-level eval sets, rswm.eval.pusht_scenes)
        traj_idx = [int(i) for i in json.load(open(cfg.traj_file))["traj_idx"]]
        short = [i for i in traj_idx if dset.get_seq_length(i) < min_len]
        if short:
            raise ValueError(f"{len(short)} trajectories of {cfg.traj_file} are shorter than {min_len} raw steps (e.g. {short[:5]})")
    else:
        traj_idx = select_trajectories(dset, cfg.n_traj, min_len, cfg.min_index)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else Path(cfg.run_dir) / "eval" / f"{cfg.split}_h{H}_n{len(traj_idx)}_e{cfg.epoch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[rollout] {train_cfg.env.name} {cfg.split}: {len(traj_idx)} trajectories (idx {traj_idx[0]}..{traj_idx[-1]}), "
          f"context {n_ctx} + horizon {H} model steps (= {H * fs} raw steps), ckpt epoch {ckpt_epoch}, device {device}")

    # pass 0: load windows (CPU, fp16 images) ------------------------------------------------------
    windows = [load_window(dset, i, cfg.start, n_frames, fs) for i in traj_idx]
    obs_all = {k: torch.stack([w[0][k] for w in windows]).to(torch.float16 if k == "visual" else torch.float32) for k in windows[0][0]}
    act_all = torch.stack([w[1] for w in windows])
    state_all = torch.stack([w[2] for w in windows])
    n = len(windows)
    bs = int(cfg.batch_size)

    # pass 1: true latents of every window (needed for action sensitivity across trajectories) ----
    z_true_vis, z_true_pro, rel_res = [], [], []
    for b in range(0, n, bs):
        obs = {k: v[b : b + bs].to(device).float() for k, v in obs_all.items()}
        z = model.encode_obs(obs)
        z_true_vis.append(z["visual"].half().cpu()); z_true_pro.append(z["proprio"].cpu())
        r = getattr(model.encoder, "last_rel_residual", None)  # E2 (and frozen E2): ‖Δ‖/‖z_dino‖ of this batch
        if r is not None:
            rel_res.append(float(r))
    z_true_vis, z_true_pro = torch.cat(z_true_vis), torch.cat(z_true_pro)  # (n, n_frames, N, E), (n, n_frames, P)
    perm = torch.roll(torch.arange(n), shifts=1)  # partner trajectory for action sensitivity

    # pass 2: rollouts + metrics -------------------------------------------------------------------
    curves: Dict[str, List[torch.Tensor]] = {k: [] for k in
        ["latent_mse", "latent_cos", "proprio_mse", "psnr", "ssim", "lpips", "psnr_gain", "psnr_recon", "ssim_recon", "lpips_recon", "action_sens"]}
    saved = {"z_pred": [], "z_true": z_true_vis, "proprio_pred": [], "proprio_true": z_true_pro, "state": state_all,
             "obs_proprio": obs_all["proprio"], "traj_idx": torch.tensor(traj_idx)}
    qual = []
    for b in range(0, n, bs):
        sl = slice(b, min(b + bs, n))
        obs = {k: v[sl].to(device).float() for k, v in obs_all.items()}
        act = act_all[sl].to(device)
        zt_vis = z_true_vis[sl, n_ctx:].to(device).float()
        zt_pro = z_true_pro[sl, n_ctx:].to(device)
        zp = rollout_latents(model, obs, act, n_ctx)
        curves["latent_mse"].append(M.latent_err(zp["visual"], zt_vis, "mse"))
        curves["latent_cos"].append(M.latent_err(zp["visual"], zt_vis, "cos"))
        curves["proprio_mse"].append(((zp["proprio"] - zt_pro) ** 2).mean(-1))
        saved["z_pred"].append(zp["visual"].half().cpu()); saved["proprio_pred"].append(zp["proprio"].cpu())

        if cfg.decode and model.decoder is not None:
            img_true = to_unit(obs["visual"][:, n_ctx:])
            img_last = to_unit(obs["visual"][:, n_ctx - 1])
            img_pred = decode_frames(model, zp["visual"], zp["proprio"])
            img_rec = decode_frames(model, zt_vis, zt_pro)  # decoder on the TRUE latents = pixel-metric ceiling
            curves["psnr"].append(M.psnr(img_pred, img_true)); curves["ssim"].append(M.ssim(img_pred, img_true))
            curves["lpips"].append(M.lpips(img_pred, img_true, cfg.lpips_net))
            curves["psnr_gain"].append(M.rollout_psnr_gain(img_pred, img_true, img_last))
            curves["psnr_recon"].append(M.psnr(img_rec, img_true)); curves["ssim_recon"].append(M.ssim(img_rec, img_true))
            curves["lpips_recon"].append(M.lpips(img_rec, img_true, cfg.lpips_net))
            if len(qual) < cfg.n_qual:
                for i in range(min(cfg.n_qual - len(qual), img_true.shape[0])):
                    qual.append((img_true[i].cpu(), img_pred[i].cpu()))

        if cfg.action_sensitivity:
            act_p = act_all[perm[sl]].to(device)
            act_p = torch.cat([act[:, :n_ctx], act_p[:, n_ctx:]], 1)  # same context actions, foreign future actions
            zp_p = rollout_latents(model, obs, act_p, n_ctx)
            zt_p = z_true_vis[perm[sl], n_ctx:].to(device).float()
            curves["action_sens"].append(M.action_sensitivity(zp["visual"], zp_p["visual"], zt_vis, zt_p, "mse"))
        print(f"[rollout] {sl.stop}/{n} trajectories, {time.time() - t0:.0f} s")

    curves_t = _stack(curves)
    # divergence steps: tau = c * step-1 latent MSE of the reference run (default: this run) ---------
    if cfg.tau_ref:
        ref = json.load(open(cfg.tau_ref))["tau_ref_step1_mse"]
    else:
        ref = curves_t["latent_mse"][:, 0].mean().item()
    summary: Dict[str, object] = {k: M.summarize(v, cfg.summary_horizons) for k, v in curves_t.items()}
    for c in cfg.div_c:
        d = M.divergence_step(curves_t["latent_mse"], c * ref).float()
        summary[f"divergence_step_c{c}"] = {"mean": d.mean().item(), "std": d.std(unbiased=False).item(), "n": int(d.numel()),
                                           "frac_never": float((d > H).float().mean()), "tau": c * ref}
        curves_t[f"divergence_step_c{c}"] = d
    summary["tau_ref_step1_mse"] = ref
    if rel_res:
        summary["rel_residual"] = {"mean": float(np.mean(rel_res)), "n_batches": len(rel_res)}
    summary["meta"] = {"run_dir": str(cfg.run_dir), "epoch": ckpt_epoch, "env": str(train_cfg.env.name), "split": cfg.split,
                       "n_traj": n, "traj_idx": traj_idx, "num_hist": n_ctx, "frameskip": fs, "horizon": H,
                       "start": int(cfg.start), "traj_file": str(cfg.get("traj_file") or ""), "seconds": round(time.time() - t0, 1)}

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
    np.savez(out_dir / "curves.npz", **{k: v.numpy() for k, v in curves_t.items()}, traj_idx=np.array(traj_idx))
    OmegaConf.save(cfg, out_dir / "eval_config.yaml")
    if cfg.save_latents:
        saved["z_pred"] = torch.cat(saved["z_pred"]); saved["proprio_pred"] = torch.cat(saved["proprio_pred"])
        torch.save(saved, out_dir / "latents.pt")
    if qual:
        save_qualitative(qual, [s for s in cfg.qual_steps if s <= H], out_dir / "qualitative.png")
    print(f"[rollout] done in {time.time() - t0:.0f} s -> {out_dir}")
    for k in ["latent_mse", "psnr", "psnr_gain", "action_sens"]:
        if k in summary and summary[k]:
            print(f"  {k:12s} " + "  ".join(f"h{h}={v['mean']:.4g}" for h, v in summary[k].items()))
    return summary


def save_qualitative(pairs: List[Tuple[torch.Tensor, torch.Tensor]], steps: List[int], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, cols = 2 * len(pairs), len(steps)
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.6 * rows), squeeze=False)
    for r, (img_true, img_pred) in enumerate(pairs):
        for c, s in enumerate(steps):
            for rr, (img, name) in enumerate([(img_true, "true"), (img_pred, "pred")]):
                ax = axes[2 * r + rr, c]
                ax.imshow(img[s - 1].permute(1, 2, 0).numpy()); ax.set_xticks([]); ax.set_yticks([])
                if c == 0: ax.set_ylabel(f"traj {r} {name}", fontsize=7)
                if r == 0 and rr == 0: ax.set_title(f"t={s}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


@hydra.main(config_path="../../configs", config_name="eval", version_base="1.2")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
