"""Diagnostic: can the 1-step / 5-step probe position error be predicted from object-mask geometry? (2026-11-19)

Question: does the frozen DINO feature miss contact-related information that is visible in the frame? For every sliding
window of a `rollout_sliding` evaluation (E0 avg5, pusht_scenes_h20, stride 10, horizon 5) we segment the agent (blue disc)
and the T block (grey, drawn ON TOP of the light-green goal T, which is excluded) by colour thresholds in the 224 x 224
frames, derive ~14 low-dimensional geometric features from the CONTEXT frames (last context frame + its predecessor, i.e.
exactly the information the predictor is given), and regress the step-1 / step-5 probe position error of the window on
    A = DINO features (mean-pooled patches of the last true context frame, 384-d)
    B = mask geometry (14-d)                 C = A + B                 R = random Gaussian features (384-d, control)
with ridge regression (alpha by inner grouped CV), 5-fold GroupKFold by scene (scene = traj_idx // 101), held-out R².
C − A ≈ 0  → DINO already encodes the explainable part of the error, a mask branch adds nothing.
C − A ≫ 0  → the frame holds contact-related information DINO does not expose; a mask branch is worth wiring into the latent.

    python -m rswm.eval.diag_mask --eval_dir <run>/eval/scenes_h20_slide10_h5_avg5 [--run_dir <run> --out outputs/figures/diag_mask]
    python -m rswm.eval.diag_mask --mask_check_only ...          # only mask_check.png (threshold inspection, no latents needed)

Outputs in --out: mask_check.png, features.npz (per-window features / targets / scene), r2_table.md, feature_weights.md, r2.json.
Read-only with respect to the run directory.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import ndimage as ndi

from rswm import compat
from rswm.eval.rollout import load_traj_datasets

compat.setup_upstream()

WORLD = 512.0            # Push-T world size (px); frames are rendered at 512 and resized to 224
AGENT_RADIUS = 15.0      # world px (pusht_env.add_circle)
CONTACT_GAP = 6.0        # world px: agent-disc-to-block-pixel gap below which we call it contact (≈ 2.6 image px)

FEATURES = [
    ("dist_ct", "agent centroid – T centroid distance (world px)"),
    ("gap", "agent disc edge – nearest T pixel distance (world px, clipped at 0)"),
    ("contact", "1 if gap < 6 px or the dilated agent mask touches the T mask"),
    ("overlap_px", "T pixels inside the 2-px-dilated agent mask (image px)"),
    ("cp_u_abs", "|u| of the nearest T pixel to the agent in the T's PCA frame, u = bar axis (world px)"),
    ("cp_v", "v of that point, v = stem axis, +v towards the stem (world px): which edge is touched"),
    ("t_sin", "sin of the T's bar-axis angle (stem-resolved)"),
    ("t_cos", "cos of the T's bar-axis angle (stem-resolved)"),
    ("bear_u", "unit vector from T centroid to agent centroid, u component (T frame)"),
    ("bear_v", "unit vector from T centroid to agent centroid, v component (T frame)"),
    ("t_disp", "T centroid displacement between the last two context frames (world px)"),
    ("t_dang", "T axis angle change between the last two context frames (rad, wrapped to ±π/2)"),
    ("agent_speed", "|agent velocity| from the dataset state (= unnormalised proprio) at the last context frame"),
    ("agent_v_rad", "agent velocity component towards the T centroid (negative = approaching)"),
]
FUTURE_FEATURES = [  # oracle features from the 5 TARGET frames (not available to the predictor; supplementary rows only)
    ("fut_contact_frac", "fraction of the 5 target frames with agent–T contact"),
    ("fut_t_disp", "T centroid displacement from the last context frame to target frame 5 (world px)"),
    ("fut_t_dang", "T axis angle change to target frame 5 (rad, wrapped)"),
]


# ----------------------------------------------------------------------------- segmentation
def to_uint8(img: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [-1, 1] -> (H, W, 3) uint8"""
    return ((img.float() + 1) / 2 * 255).clamp(0, 255).round().byte().permute(1, 2, 0).numpy()


def segment(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Colour-threshold masks (agent, block) of one 224x224 RGB frame.
    Block = LightSlateGray fill (143,162,183 after pygame's light_color) + outline (117,135,152): B > G > R, moderate
    brightness. Goal T = LightGreen (143,237,142) -> G dominates, excluded. Walls = neutral grey, excluded (B − R small).
    Agent = RoyalBlue (65,105,225) / light (78,124,255): B ≫ R. Largest connected component is kept for each object."""
    r, g, b = [rgb[..., i].astype(np.int16) for i in range(3)]
    block = (b - r > 15) & (b - r < 70) & (g - r > 5) & (g - r < 40) & (r > 80) & (r < 185) & (b < 215)
    agent = (b - r > 90) & (b > 170) & (g < 190)
    block = ndi.binary_opening(block & ~agent, iterations=1)
    agent = ndi.binary_opening(agent, iterations=1)
    return largest_cc(agent), largest_cc(block)


def largest_cc(m: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def mask_pca(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """centroid (x, y) in image px, bar axis u (unit, 2), stem axis v (unit, 2) oriented towards the stem (3rd moment)."""
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    d = pts - c
    cov = d.T @ d / max(len(d), 1)
    w, V = np.linalg.eigh(cov)
    # The T is symmetric about its stem axis, so the mass distribution is skewed (towards the stem) along the stem axis and
    # unskewed along the bar axis: take the eigenvector with the larger |3rd moment| as the stem axis v (sign = +towards the
    # stem) and the perpendicular as the bar axis u (its sign is immaterial, only |u| coordinates are used).
    skew = [((d @ V[:, k]) ** 3).mean() for k in range(2)]
    k = int(np.argmax(np.abs(skew)))
    v = V[:, k] * (1.0 if skew[k] >= 0 else -1.0)
    u = np.array([-v[1], v[0]])
    return c, u, v


def window_features(frames: np.ndarray, vel: np.ndarray, n_ctx: int) -> Tuple[Dict[str, float], Dict[str, object]]:
    """frames: (n_ctx + H, 224, 224, 3) uint8; vel: agent velocity at the last context frame (world px / step).
    Returns (features, debug info for plotting)."""
    s = WORLD / frames.shape[1]
    segs = [segment(f) for f in frames]
    dbg = {"agent": [a for a, _ in segs], "block": [b for _, b in segs], "ok": [bool(a.any() and b.any()) for a, b in segs]}
    feat: Dict[str, float] = {}
    last, prev = n_ctx - 1, n_ctx - 2
    a_m, b_m = segs[last]
    if not (a_m.any() and b_m.any()):
        return {k: float("nan") for k, _ in FEATURES + FUTURE_FEATURES}, dbg
    ac = np.array(ndi.center_of_mass(a_m))[::-1] * s           # (x, y) world px
    bc_img, u, v = mask_pca(b_m)
    bc = bc_img * s
    bys, bxs = np.nonzero(b_m)
    bpts = np.stack([bxs, bys], 1) * s
    dd = np.linalg.norm(bpts - ac, axis=1)
    j = int(np.argmin(dd))
    gap = max(dd[j] - AGENT_RADIUS, 0.0)
    overlap = int((ndi.binary_dilation(a_m, iterations=2) & b_m).sum())
    rel = bpts[j] - bc
    bear = (ac - bc) / max(np.linalg.norm(ac - bc), 1e-6)
    ang = math.atan2(u[1], u[0])
    feat["dist_ct"] = float(np.linalg.norm(ac - bc)); feat["gap"] = float(gap)
    feat["contact"] = float(gap < CONTACT_GAP or overlap > 0); feat["overlap_px"] = float(overlap)
    feat["cp_u_abs"] = float(abs(rel @ u)); feat["cp_v"] = float(rel @ v)
    feat["t_sin"] = math.sin(ang); feat["t_cos"] = math.cos(ang)
    feat["bear_u"] = float(bear @ u); feat["bear_v"] = float(bear @ v)
    if segs[prev][1].any():
        pc, pu, _ = mask_pca(segs[prev][1])
        feat["t_disp"] = float(np.linalg.norm(bc - pc * s)); feat["t_dang"] = wrap_half(ang - math.atan2(pu[1], pu[0]))
    else:
        feat["t_disp"] = feat["t_dang"] = float("nan")
    feat["agent_speed"] = float(np.linalg.norm(vel)); feat["agent_v_rad"] = float(vel @ (ac - bc) / max(np.linalg.norm(ac - bc), 1e-6))
    # oracle / future features from the target frames
    fut = segs[n_ctx:]
    cf = []
    for a2, b2 in fut:
        if a2.any() and b2.any():
            a2c = np.array(ndi.center_of_mass(a2))[::-1] * s
            y2, x2 = np.nonzero(b2); d2 = np.linalg.norm(np.stack([x2, y2], 1) * s - a2c, axis=1).min()
            cf.append(float(max(d2 - AGENT_RADIUS, 0) < CONTACT_GAP or (ndi.binary_dilation(a2, iterations=2) & b2).any()))
    feat["fut_contact_frac"] = float(np.mean(cf)) if cf else float("nan")
    if fut and fut[-1][1].any():
        fc, fu, _ = mask_pca(fut[-1][1])
        feat["fut_t_disp"] = float(np.linalg.norm(fc * s - bc)); feat["fut_t_dang"] = wrap_half(math.atan2(fu[1], fu[0]) - ang)
    else:
        feat["fut_t_disp"] = feat["fut_t_dang"] = float("nan")
    dbg.update({"ac": ac / s, "bc": bc / s, "u": u, "v": v, "cp": bpts[j] / s})
    return feat, dbg


def wrap_half(a: float) -> float:
    """wrap an axis-angle difference (axis has period π) to (−π/2, π/2]"""
    return float((a + math.pi / 2) % math.pi - math.pi / 2)


# ----------------------------------------------------------------------------- plotting
def plot_mask_check(rows: List[Tuple[str, np.ndarray, Dict[str, object], Dict[str, float]]], n_ctx: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F = rows[0][1].shape[0]
    fig, axes = plt.subplots(len(rows), F, figsize=(1.9 * F, 2.0 * len(rows)), squeeze=False)
    for r, (title, frames, dbg, feat) in enumerate(rows):
        for f in range(F):
            ax = axes[r, f]
            img = frames[f].astype(np.float32) / 255
            ov = img.copy()
            ov[dbg["block"][f]] = 0.5 * ov[dbg["block"][f]] + 0.5 * np.array([1.0, 0.0, 0.0])
            ov[dbg["agent"][f]] = 0.5 * ov[dbg["agent"][f]] + 0.5 * np.array([1.0, 0.8, 0.0])
            ax.imshow(ov); ax.set_xticks([]); ax.set_yticks([])
            if f == n_ctx - 1 and "ac" in dbg:
                bc, u, v = dbg["bc"], dbg["u"], dbg["v"]
                ax.plot(*dbg["ac"], "o", ms=3, color="k"); ax.plot(*bc, "+", ms=8, color="k")
                ax.plot([bc[0], bc[0] + 20 * u[0]], [bc[1], bc[1] + 20 * u[1]], "-", color="cyan", lw=1.5)
                ax.plot([bc[0], bc[0] + 20 * v[0]], [bc[1], bc[1] + 20 * v[1]], "-", color="magenta", lw=1.5)
                ax.plot(*dbg["cp"], "x", ms=6, color="lime")
                ax.set_title(f"gap {feat['gap']:.0f} c={int(feat['contact'])} cp_v {feat['cp_v']:.0f}", fontsize=7)
            elif f == 0:
                ax.set_title(title, fontsize=7)
            else:
                ax.set_title("ctx" if f < n_ctx else f"t+{f - n_ctx + 1}", fontsize=7)
    fig.suptitle("red = T mask, yellow = agent mask; last context frame: cyan = bar axis u, magenta = stem axis v, "
                 "x = nearest T pixel to the agent", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- regression
def r2_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> Dict[str, object]:
    """Held-out R² (pooled out-of-fold predictions and per-fold mean ± sd) with ridge; alpha by inner GroupKFold grid search."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    alphas = np.logspace(-2, 5, 15)
    outer = GroupKFold(n_splits=n_splits)
    pred = np.full_like(y, np.nan); fold_r2, chosen = [], []
    for tr, te in outer.split(X, y, groups):
        gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=GroupKFold(n_splits=4), scoring="r2")
        gs.fit(X[tr], y[tr], groups=groups[tr])
        pred[te] = gs.predict(X[te]); chosen.append(float(gs.best_params_["ridge__alpha"]))
        fold_r2.append(1 - ((y[te] - pred[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    r2_pooled = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"r2": float(r2_pooled), "fold_mean": float(np.mean(fold_r2)), "fold_sd": float(np.std(fold_r2)), "folds": [float(v) for v in fold_r2],
            "alpha": chosen, "pred": pred}


def fit_weights(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Tuple[np.ndarray, float]:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": np.logspace(-2, 5, 15)}, cv=GroupKFold(n_splits=5), scoring="r2")
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_["ridge"].coef_, float(gs.best_params_["ridge__alpha"])


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", default="outputs/pusht/e0_dino/t0_onestep/0_full33k/eval/scenes_h20_slide10_h5_avg5")
    ap.add_argument("--run_dir", default="outputs/pusht/e0_dino/t0_onestep/0_full33k")
    ap.add_argument("--probe", default="outputs/probes/pusht_e0_n1600/probe.pt", help="for the supplementary block-only error target")
    ap.add_argument("--out", default="outputs/figures/diag_mask"); ap.add_argument("--mask_check_only", action="store_true")
    ap.add_argument("--n_check", type=int, default=6, help="windows drawn in mask_check.png")
    ap.add_argument("--features_cache", default=None, help="reuse <out>/features.npz instead of re-segmenting")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    train_cfg = OmegaConf.load(Path(a.run_dir) / "hydra.yaml")
    n_ctx, fs = int(train_cfg.num_hist), int(train_cfg.frameskip)
    dsets = load_traj_datasets(train_cfg)

    if a.mask_check_only:  # a few windows of the eval set, no latents needed
        ids = [int(i) for i in json.load(open("configs/eval_sets/pusht_scenes_h20.json"))["traj_idx"]]
        rows = []; dset = dsets["train"]
        for k, (ti, s) in enumerate([(ids[0], 0), (ids[0], 30), (ids[2], 20), (ids[4], 40), (ids[6], 60), (ids[8], 10)][: a.n_check]):
            obs, _, state, _ = dset[ti]
            fr = np.stack([to_uint8(obs["visual"][s + f * fs]) for f in range(n_ctx + 5)])
            feat, dbg = window_features(fr, state[s + (n_ctx - 1) * fs, 5:7].numpy(), n_ctx)
            rows.append((f"traj {ti} s={s}", fr, dbg, feat))
            print(ti, s, {k: round(v, 2) for k, v in feat.items()})
        plot_mask_check(rows, n_ctx, out / "mask_check.png"); print("->", out / "mask_check.png"); return

    ev = Path(a.eval_dir)
    lat = torch.load(ev / "latents.pt", map_location="cpu", weights_only=False)
    cur = dict(np.load(ev / "curves.npz"))
    meta_ev = json.load(open(ev / "metrics.json"))["meta"]
    dset = dsets[meta_ev["split"]]
    scene_div = 101 if meta_ev["split"] == "train" else 1   # pusht_noise/train: scene k = idx 101k … 101k+100; valid: 1 traj = 1 scene
    assert "state_pos" in cur, "run `rswm.eval.probe apply` on the eval dir first"
    traj_idx, start, h_w = lat["traj_idx"].numpy(), lat["start"].numpy(), lat["h_w"].numpy()
    H = int(cur["state_pos"].shape[1])
    keep = np.where(h_w >= H)[0]                       # windows with the full horizon so that step-1 / step-H share one set
    print(f"[diag] {len(h_w)} windows, {len(keep)} with horizon {H}, {len(set(traj_idx[keep].tolist()))} trajectories, "
          f"{len(set((traj_idx[keep] // scene_div).tolist()))} scenes")

    # targets -------------------------------------------------------------------------------------------------------
    y = {"step1_pos": cur["state_pos"][keep, 0], f"step{H}_pos": cur["state_pos"][keep, H - 1]}
    try:  # supplementary: block-only position error from the same probe
        from rswm.eval.probe import load_probe
        probe = load_probe(a.probe, "cpu")
        zp = lat["z_pred"][keep][:, [0, H - 1]]
        pred = probe.predict(zp.float()).numpy()                      # (n, 2, 5)
        st = lat["state"][keep][:, [n_ctx, n_ctx + H - 1]].numpy()
        blk = np.linalg.norm(pred[..., 2:4] - st[..., 2:4], axis=-1); agt = np.linalg.norm(pred[..., 0:2] - st[..., 0:2], axis=-1)
        y["step1_block"], y[f"step{H}_block"] = blk[:, 0], blk[:, 1]
        y["step1_agent"], y[f"step{H}_agent"] = agt[:, 0], agt[:, 1]
        chk = np.abs(0.5 * (blk + agt) - cur["state_pos"][keep][:, [0, H - 1]]).max()
        print(f"[diag] probe re-applied on CPU: max |mean(agent, block) − state_pos| = {chk:.3f} px")
    except Exception as e:  # noqa: BLE001
        print(f"[diag] block-only target skipped: {e}")

    # A: DINO features of the last true context frame, mean-pooled over patches ------------------------------------------
    XA = lat["z_true"][keep, n_ctx - 1].float().mean(1).numpy()     # (n, 384)
    XR = np.random.default_rng(0).standard_normal(XA.shape).astype(np.float32)

    # B: mask geometry -------------------------------------------------------------------------------------------------
    names = [k for k, _ in FEATURES]; fnames = [k for k, _ in FUTURE_FEATURES]
    if a.features_cache and Path(a.features_cache).exists():
        fz = np.load(a.features_cache); XB, XF, ok = fz["XB"], fz["XF"], fz["ok"]
        assert XB.shape[0] == len(keep)
    else:
        XB = np.full((len(keep), len(names)), np.nan, dtype=np.float64); XF = np.full((len(keep), len(fnames)), np.nan)
        ok = np.ones(len(keep), dtype=bool); check_rows = []; agent_err = []; n_done = 0
        for ti in sorted(set(traj_idx[keep].tolist())):
            obs, _, state, _ = dset[ti]
            vis = obs["visual"]
            for r in np.where(traj_idx[keep] == ti)[0]:
                s = int(start[keep[r]])
                fr = np.stack([to_uint8(vis[s + f * fs]) for f in range(n_ctx + H)])
                feat, dbg = window_features(fr, state[s + (n_ctx - 1) * fs, 5:7].numpy(), n_ctx)
                XB[r] = [feat[k] for k in names]; XF[r] = [feat[k] for k in fnames]
                ok[r] = all(dbg["ok"][:n_ctx]) and np.isfinite(XB[r]).all()
                if "ac" in dbg:
                    agent_err.append(np.linalg.norm(dbg["ac"] * WORLD / 224 - state[s + (n_ctx - 1) * fs, :2].numpy()))
                if len(check_rows) < a.n_check and (len(check_rows) % 2 == int(feat["contact"])):
                    check_rows.append((f"traj {ti} s={s}", fr, dbg, feat))
            n_done += 1
            if n_done % 20 == 0:
                print(f"[diag] {n_done} trajectories segmented, {time.time() - t0:.0f} s", flush=True)
        plot_mask_check(check_rows, n_ctx, out / "mask_check.png")
        print(f"[diag] segmentation ok on {ok.mean() * 100:.1f} % of windows; agent mask centroid vs dataset agent position: "
              f"mean {np.mean(agent_err):.2f} px, p95 {np.percentile(agent_err, 95):.2f} px (world units)")
        np.savez(out / "features.npz", XB=XB, XF=XF, ok=ok, names=np.array(names), fnames=np.array(fnames), keep=keep,
                 traj_idx=traj_idx[keep], start=start[keep], **{f"y_{k}": v for k, v in y.items()}, XA=XA)
    sel = ok
    groups = (traj_idx[keep] // scene_div)[sel]
    XA, XB, XF, XR = XA[sel], XB[sel], XF[sel], XR[sel]
    y = {k: v[sel] for k, v in y.items()}
    print(f"[diag] regression on {sel.sum()} windows, {len(set(groups.tolist()))} scenes; contact rate {XB[:, names.index('contact')].mean():.2f}")

    # regressions --------------------------------------------------------------------------------------------------------
    sets = {"A (DINO 384-d)": XA, "B (mask 14-d)": XB, "C = A + B": np.concatenate([XA, XB], 1), "random (384-d)": XR,
            "B+ (B + 3 future/oracle)": np.concatenate([XB, XF], 1), "C+ = A + B+": np.concatenate([XA, XB, XF], 1)}
    res: Dict[str, Dict[str, object]] = {}
    for tname, yy in y.items():
        res[tname] = {}
        for sname, X in sets.items():
            if not np.isfinite(X).all():
                X = np.nan_to_num(X)
            r = r2_cv(X, yy, groups)
            res[tname][sname] = {k: v for k, v in r.items() if k != "pred"}
            print(f"[diag] {tname:12s} {sname:26s} R² {r['r2']:+.3f} (folds {r['fold_mean']:+.3f} ± {r['fold_sd']:.3f})", flush=True)
        # log1p target as robustness
        for sname in ("A (DINO 384-d)", "B (mask 14-d)", "C = A + B"):
            r = r2_cv(np.nan_to_num(sets[sname]), np.log1p(yy), groups)
            res[tname][sname + " [log1p]"] = {k: v for k, v in r.items() if k != "pred"}

    # feature weights of B -------------------------------------------------------------------------------------------------
    from scipy.stats import spearmanr
    weights: Dict[str, Dict[str, object]] = {}
    for tname, yy in y.items():
        coef, alpha = fit_weights(XB, yy, groups)
        weights[tname] = {"alpha": alpha, "coef": {n: float(c) for n, c in zip(names, coef)},
                          "spearman": {n: float(spearmanr(XB[:, i], yy).correlation) for i, n in enumerate(names)}}
    meta = {"eval_dir": str(ev), "n_windows_total": int(len(h_w)), "n_windows_h": int(len(keep)), "n_used": int(sel.sum()),
            "n_scenes": int(len(set(groups.tolist()))), "H": H, "contact_rate": float(XB[:, names.index("contact")].mean()),
            "target_mean_px": {k: float(v.mean()) for k, v in y.items()}, "target_sd_px": {k: float(v.std()) for k, v in y.items()},
            "feature_mean": {n: float(XB[:, i].mean()) for i, n in enumerate(names)}, "feature_sd": {n: float(XB[:, i].std()) for i, n in enumerate(names)},
            "seconds": round(time.time() - t0, 1)}
    (out / "r2.json").write_text(json.dumps({"meta": meta, "r2": res, "weights": weights}, indent=1))
    write_tables(out, meta, res, weights, names)
    print(f"[diag] done in {time.time() - t0:.0f} s -> {out}")


def write_tables(out: Path, meta: dict, res: dict, weights: dict, names: List[str]) -> None:
    main_sets = ["A (DINO 384-d)", "B (mask 14-d)", "C = A + B", "random (384-d)"]
    L = [f"# Mask-geometry diagnostic: held-out R² of the probe position error (ridge, 5-fold GroupKFold by scene)\n",
         f"eval: `{meta['eval_dir']}`; windows with horizon {meta['H']}: {meta['n_windows_h']} of {meta['n_windows_total']}, used (masks found) "
         f"{meta['n_used']}, scenes {meta['n_scenes']}; contact rate at the last context frame {meta['contact_rate']:.2f}. "
         f"Alpha chosen per outer fold by inner 4-fold GroupKFold grid search (1e-2 … 1e5). R² = pooled out-of-fold; "
         f"in brackets: per-fold mean ± sd.\n",
         "| target (px; mean ± sd) | " + " | ".join(main_sets) + " | C − A |", "|---|" + "---|" * (len(main_sets) + 1)]
    for t, r in res.items():
        row = [f"{t} ({meta['target_mean_px'][t]:.1f} ± {meta['target_sd_px'][t]:.1f})"]
        row += [f"{r[s]['r2']:+.3f} [{r[s]['fold_mean']:+.3f} ± {r[s]['fold_sd']:.3f}]" for s in main_sets]
        row.append(f"{r['C = A + B']['r2'] - r['A (DINO 384-d)']['r2']:+.3f}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "Supplementary (oracle features from the 5 target frames; not available to the predictor): B+ = B + "
          "[future contact fraction, T displacement to t+5, T rotation to t+5]; log1p = same fits on log1p(error).", "",
          "| target | B+ | C+ = A + B+ | C+ − A | A [log1p] | B [log1p] | C [log1p] |", "|---|---|---|---|---|---|---|"]
    for t, r in res.items():
        L.append(f"| {t} | {r['B+ (B + 3 future/oracle)']['r2']:+.3f} | {r['C+ = A + B+']['r2']:+.3f} | "
                 f"{r['C+ = A + B+']['r2'] - r['A (DINO 384-d)']['r2']:+.3f} | {r['A (DINO 384-d) [log1p]']['r2']:+.3f} | "
                 f"{r['B (mask 14-d) [log1p]']['r2']:+.3f} | {r['C = A + B [log1p]']['r2']:+.3f} |")
    L += ["", "Targets: step1_pos / step5_pos = `state_pos` of curves.npz (mean of agent and block Euclidean error, world px); "
          "_block / _agent = the two components, re-derived from the same probe on CPU."]
    (out / "r2_table.md").write_text("\n".join(L) + "\n")

    W = ["# Mask-geometry features: standardised ridge coefficients (fit on all windows, alpha by grouped CV) and Spearman ρ with the target\n",
         "Coefficients are per 1 sd of the feature, in px of error; features as computed on the LAST CONTEXT frame (and its predecessor).\n",
         "| feature | mean ± sd | " + " | ".join(f"{t} coef / ρ" for t in weights) + " |", "|---|---|" + "---|" * len(weights)]
    for n, desc in FEATURES:
        row = [f"`{n}`", f"{meta['feature_mean'][n]:.2f} ± {meta['feature_sd'][n]:.2f}"]
        row += [f"{w['coef'][n]:+.2f} / {w['spearman'][n]:+.2f}" for w in weights.values()]
        W.append("| " + " | ".join(row) + " |")
    W += ["", "alpha: " + ", ".join(f"{t} {w['alpha']:.3g}" for t, w in weights.items()), "", "Feature definitions:"]
    W += [f"- `{n}`: {d}" for n, d in FEATURES]
    (out / "feature_weights.md").write_text("\n".join(W) + "\n")


if __name__ == "__main__":
    main()
