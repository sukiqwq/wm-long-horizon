"""Rollout metrics (PROJECT_BRIEF §5.2, signatures from notes/interfaces.md).

Every function is a pure function on tensors and returns one value per trajectory and per
rollout step, shape (B, T), so that the caller does mean ± std across trajectories / seeds.
Conventions:
  latents  z: (B, T, N, E)              images: (B, T, 3, H, W) in [0, 1]
  states   : (B, T, D)                  step t = 0 is the FIRST predicted frame
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- latent space
def latent_err(z_pred: torch.Tensor, z_true: torch.Tensor, kind: str = "mse") -> torch.Tensor:
    """d(ẑ_t, z_t) per trajectory and step. kind="mse": mean squared error over patches and
    channels (the training loss); kind="cos": mean over patches of 1 - cosine similarity."""
    if z_pred.shape != z_true.shape:
        raise ValueError(f"shape mismatch {tuple(z_pred.shape)} vs {tuple(z_true.shape)}")
    if kind == "mse":
        return ((z_pred - z_true) ** 2).flatten(2).mean(-1)
    if kind == "cos":
        return (1.0 - F.cosine_similarity(z_pred, z_true, dim=-1, eps=1e-8)).mean(-1)
    raise ValueError(f"unknown kind {kind!r}")


def divergence_step(err_curve: torch.Tensor, tau: float) -> torch.Tensor:
    """First rollout step (1-based) at which err_curve (B, T) exceeds tau; T + 1 if it never does
    (i.e. "did not diverge within the evaluated horizon")."""
    B, T = err_curve.shape
    exceeded = err_curve > tau
    first = torch.where(exceeded.any(1), exceeded.float().argmax(1) + 1, torch.full((B,), T + 1, device=err_curve.device))
    return first


# ----------------------------------------------------------------------------- baseline-relative (RQ1 step 2, 2026-11-17)
def copy_last_latent_err(z_true_all: torch.Tensor, n_ctx: int, kind: str = "mse") -> torch.Tensor:
    """Copy-last-frame baseline in latent space: the latent of the LAST ground-truth context frame is the prediction for
    every rollout step. z_true_all: (B, n_ctx + T, N, E) true latents of the whole window (context + rollout frames), as
    saved in latents.pt. Returns (B, T) with exactly the same distance as `latent_err`."""
    last = z_true_all[:, n_ctx - 1 : n_ctx].expand_as(z_true_all[:, n_ctx:])
    return latent_err(last, z_true_all[:, n_ctx:], kind)


def copy_last_state_err(state_all: torch.Tensor, n_ctx: int, pos_dims=((0, 1),), angle_dims=()) -> Dict[str, torch.Tensor]:
    """Copy-last-frame baseline in physical-state space: the TRUE state of the last context frame is the prediction for
    every rollout step (no probe involved). state_all: (B, n_ctx + T, D). Returns `state_err` dicts of shape (B, T)."""
    last = state_all[:, n_ctx - 1 : n_ctx].expand_as(state_all[:, n_ctx:])
    return state_err(last, state_all[:, n_ctx:], pos_dims, angle_dims)


def baseline_gain(err_model: torch.Tensor, err_baseline: torch.Tensor) -> torch.Tensor:
    """gain(t) = err_baseline(t) - err_model(t), per trajectory and step (> 0: the model beats copying the last frame)."""
    if err_model.shape != err_baseline.shape:
        raise ValueError(f"shape mismatch {tuple(err_model.shape)} vs {tuple(err_baseline.shape)}")
    return err_baseline - err_model


def baseline_ratio(err_model: torch.Tensor, err_baseline: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """ratio(t) = err_model(t) / err_baseline(t) (< 1: the model beats copying the last frame)."""
    if err_model.shape != err_baseline.shape:
        raise ValueError(f"shape mismatch {tuple(err_model.shape)} vs {tuple(err_baseline.shape)}")
    return err_model / err_baseline.clamp_min(eps)


def skill_horizon(err_model: torch.Tensor, err_baseline: torch.Tensor) -> torch.Tensor:
    """First rollout step (1-based) at which the model's error is >= the copy-last-frame baseline's, per trajectory;
    T + 1 if the model stays below the baseline for the whole horizon ("never")."""
    if err_model.shape != err_baseline.shape:
        raise ValueError(f"shape mismatch {tuple(err_model.shape)} vs {tuple(err_baseline.shape)}")
    B, T = err_model.shape
    lost = err_model >= err_baseline
    return torch.where(lost.any(1), lost.float().argmax(1) + 1, torch.full((B,), T + 1, device=err_model.device))


def summarize_horizon_steps(steps: torch.Tensor, T: int) -> Dict[str, float]:
    """Summary of a per-trajectory step statistic (divergence / skill horizon) with T + 1 = never: mean and median over
    trajectories (never counted as T + 1), fraction never, n."""
    s = steps.float()
    return {"mean": s.mean().item(), "median": s.median().item(), "std": s.std(unbiased=False).item() if s.numel() > 1 else 0.0,
            "frac_never": float((steps > T).float().mean()), "n": int(steps.numel()), "T": int(T)}


# ----------------------------------------------------------------------------- pixel space
def _flat_frames(img: torch.Tensor) -> torch.Tensor:
    if img.dim() != 5:
        raise ValueError(f"expected (B, T, C, H, W), got {tuple(img.shape)}")
    return img.flatten(0, 1)


def psnr(img_pred: torch.Tensor, img_true: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """Per-frame PSNR in dB. A perfect frame (mse = 0) is capped at 100 dB instead of inf."""
    mse = ((img_pred - img_true) ** 2).flatten(2).mean(-1)
    return (10.0 * torch.log10(max_val**2 / mse.clamp_min(1e-10))).clamp_max(100.0)


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    g = torch.tensor([math.exp(-((x - window_size // 2) ** 2) / (2 * sigma**2)) for x in range(window_size)], device=device, dtype=dtype)
    g = g / g.sum()
    w2 = (g[:, None] @ g[None, :])[None, None]
    return w2.expand(channels, 1, window_size, window_size).contiguous()


def ssim(img_pred: torch.Tensor, img_true: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-frame SSIM (Gaussian window, same constants as dino_wm's metrics/image_metrics.py)."""
    B, T = img_pred.shape[:2]
    x, y = _flat_frames(img_pred), _flat_frames(img_true)
    C = x.shape[1]
    w = _gaussian_window(window_size, sigma, C, x.device, x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=C)
    mu_y = F.conv2d(y, w, padding=pad, groups=C)
    sxx = F.conv2d(x * x, w, padding=pad, groups=C) - mu_x**2
    syy = F.conv2d(y * y, w, padding=pad, groups=C) - mu_y**2
    sxy = F.conv2d(x * y, w, padding=pad, groups=C) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(-1).view(B, T)


_LPIPS_CACHE: Dict[tuple, torch.nn.Module] = {}


def lpips(img_pred: torch.Tensor, img_true: torch.Tensor, net: str = "alex", chunk: int = 64) -> torch.Tensor:
    """Per-frame LPIPS with the backbone from dino_wm's metrics/lpipsPyTorch (default AlexNet,
    PROJECT_BRIEF §9). Inputs in [0, 1] are mapped to [-1, 1] as the LPIPS networks expect."""
    from metrics.lpipsPyTorch.modules.lpips import LPIPS  # third_party/dino_wm (on sys.path via rswm.compat)

    B, T = img_pred.shape[:2]
    key = (net, str(img_pred.device))
    if key not in _LPIPS_CACHE:
        _LPIPS_CACHE[key] = LPIPS(net, "0.1").to(img_pred.device).eval()
    crit = _LPIPS_CACHE[key]
    x, y = _flat_frames(img_pred) * 2 - 1, _flat_frames(img_true) * 2 - 1
    out = []
    with torch.no_grad():  # per-sample version of LPIPS.forward (upstream averages over the batch)
        for i in range(0, x.shape[0], chunk):
            fx, fy = crit.net(x[i : i + chunk]), crit.net(y[i : i + chunk])
            res = [lin((a - b) ** 2).mean((2, 3), True) for a, b, lin in zip(fx, fy, crit.lin)]
            out.append(torch.cat(res, 1).sum(1).flatten())
    return torch.cat(out).view(B, T)


def rollout_psnr_gain(img_pred: torch.Tensor, img_true: torch.Tensor, img_last_ctx: torch.Tensor) -> torch.Tensor:
    """PSNR(model) - PSNR(repeat-last-frame baseline) per step (MMBench2). img_last_ctx: (B, 3, H, W),
    the last ground-truth context frame, repeated for every step as the baseline prediction."""
    baseline = img_last_ctx.unsqueeze(1).expand_as(img_true)
    return psnr(img_pred, img_true) - psnr(baseline, img_true)


# ----------------------------------------------------------------------------- physical state
def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def state_err(
    state_pred: torch.Tensor,
    state_true: torch.Tensor,
    pos_dims: Sequence[Sequence[int]] = ((0, 1),),
    angle_dims: Sequence[int] = (),
) -> Dict[str, torch.Tensor]:
    """Errors of a (probe-)predicted physical state against the dataset state, (B, T, D).
    pos: mean Euclidean distance over the listed (x, y) index pairs (environment units);
    angle: mean absolute wrapped difference over the listed angle indices (radians).
    Push-T state = [agent_x, agent_y, block_x, block_y, block_angle, ...] -> pos_dims=((0,1),(2,3)), angle_dims=(4,)."""
    out: Dict[str, torch.Tensor] = {}
    if pos_dims:
        d = [torch.linalg.norm(state_pred[..., list(p)] - state_true[..., list(p)], dim=-1) for p in pos_dims]
        out["pos"] = torch.stack(d, 0).mean(0)
    if angle_dims:
        a = [wrap_angle(state_pred[..., i] - state_true[..., i]).abs() for i in angle_dims]
        out["angle"] = torch.stack(a, 0).mean(0)
    return out


# ----------------------------------------------------------------------------- action sensitivity
def action_sensitivity(
    z_a: torch.Tensor, z_a_prime: torch.Tensor, z_true_a: torch.Tensor, z_true_a_prime: torch.Tensor, kind: str = "mse", eps: float = 1e-8
) -> torch.Tensor:
    """Same context, two action sequences a / a': d(ẑ_t^a, ẑ_t^a') normalised by the distance between
    the real latents of the trajectories the two action sequences come from, d(z_t^a, z_t^a').
    -> 0 means the model ignores actions; ~1 means the predicted divergence matches the real one."""
    num = latent_err(z_a, z_a_prime, kind)
    den = latent_err(z_true_a, z_true_a_prime, kind).clamp_min(eps)
    return num / den


# ----------------------------------------------------------------------------- summaries
def summarize(curve: torch.Tensor, horizons: Iterable[int]) -> Dict[str, Dict[str, float]]:
    """{horizon: {mean, std, n}} of a (B, T) curve at 1-based rollout steps (horizons beyond T are skipped)."""
    out = {}
    T = curve.shape[1]
    for h in horizons:
        if 1 <= h <= T:
            v = curve[:, h - 1].float()
            v = v[~torch.isnan(v)]  # NaN = step beyond this window's horizon (sliding-start evals); n counts the finite entries
            if v.numel() == 0:
                continue
            out[str(h)] = {"mean": v.mean().item(), "std": v.std(unbiased=False).item() if v.numel() > 1 else 0.0, "n": int(v.numel())}
    return out
