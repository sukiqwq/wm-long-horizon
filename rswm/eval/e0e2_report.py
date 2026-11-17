"""Scene-level statistics and figures for the main experiment E0-T0 vs E2-T0 on the Push-T valid split (2026-11-17).

    python -m rswm.eval.e0e2_report --out outputs/figures/e0_vs_e2 [--n_boot 10000] label=<sliding eval dir> ...
      e.g. E0=outputs/pusht/e0_dino/t0_onestep/0_full33k/eval/valid_slide10_h20_step32920 \\
           E2=outputs/pusht/e2_dino_ctrl/t0_onestep/0_full33k/eval/valid_slide10_h20_step32920 \\
           authors=data/checkpoints/dino_wm/outputs/pusht/eval/valid_slide10_h20_latest

Inputs are sliding-start evals (rswm.eval.rollout_sliding → probe apply → baseline_relative): per-window curves with NaN beyond
each window's horizon, `traj_idx` = scene. Statistics: every per-step quantity is first averaged over the windows of a scene, then
over scenes; 95 % CI = bootstrap over scenes (default 10 000 resamples). Paired Δ = E2 − E0 per scene and step, bootstrapped over
scenes. Steps with fewer than 10 scenes are dashed in the figures and flagged in the tables. The skill horizon is reported as a
survival curve S(t) = fraction of windows alive at t whose model error stayed below the copy-last baseline up to t (scene-averaged),
which is horizon-agnostic; medians are given for windows that reach the full horizon.
Figures: fig_curves.png (probe position error with copy-last baseline, latent MSE / copy-last ratio, action sensitivity, n_scenes),
fig_delta.png (Δ E2 − E0 per step with CI), fig_skill.png (survival curves). Table: e0e2_tables.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from rswm import paths
from rswm.eval.presentation import AUTHORS, INK, MUTED, REPEAT, SLOT, _plt

E2_COLOR = "#7b5cd6"
COLORS = {"E0": SLOT["T0"], "E2": E2_COLOR, "authors": AUTHORS}
HS = (1, 5, 10, 15, 20)
MIN_SCENES = 10


def load(d: Path) -> Optional[dict]:
    if not (d / "curves.npz").exists():
        return None
    c = np.load(d / "curves.npz")
    m = json.load(open(d / "metrics.json"))
    out = {k: c[k] for k in c.files}
    out["meta"] = m["meta"]; out["rel_residual"] = m.get("rel_residual", {}).get("mean")
    out["H"] = out["latent_mse"].shape[1]
    out["scene"] = out["traj_idx"]
    return out


def scene_means(x: np.ndarray, scene: np.ndarray) -> np.ndarray:
    """(n_windows, T) -> (n_scenes, T) nan-mean over the windows of each scene (NaN where a scene has no window alive)."""
    uniq = np.unique(scene)
    with np.errstate(all="ignore"):
        return np.stack([np.nanmean(x[scene == u], 0) for u in uniq])


def boot(x_scene: np.ndarray, n_boot: int, seed: int = 0):
    """mean over scenes of (n_scenes, T) with NaN-aware bootstrap CI over scenes. Returns mean, lo, hi, n_scenes(t)."""
    rng = np.random.default_rng(seed)
    S = x_scene.shape[0]
    with np.errstate(all="ignore"):
        m = np.nanmean(x_scene, 0)
        pick = rng.integers(0, S, size=(n_boot, S))
        bs = np.nanmean(x_scene[pick], 1)  # (n_boot, T)
        lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
    return m, lo, hi, (~np.isnan(x_scene)).sum(0)


def survival(err_model: np.ndarray, err_base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """per window: 1 while the model has beaten the baseline at every step so far, 0 after the first loss, NaN beyond h_w."""
    lost = (err_model >= err_base) & mask
    ever = np.cumsum(lost, 1) > 0
    s = (~ever).astype(float)
    s[~mask] = np.nan
    return s


def plot_line(ax, t, m, lo, hi, ns, color, ls, label):
    ok = ns >= MIN_SCENES
    ax.plot(t[ok], m[ok], color=color, ls=ls, label=label)
    ax.plot(t, m, color=color, ls=":", lw=1.2)
    ax.fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+", help="label=eval_dir")
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "e0_vs_e2"))
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    evals = {}
    for item in a.evals:
        lab, _, d = item.partition("=")
        e = load(Path(d))
        if e is None:
            print(f"[e0e2] missing: {d}"); continue
        evals[lab] = e
    if not evals:
        return
    plt = _plt(); plt.rcParams.update({"font.size": 12, "legend.fontsize": 10})
    md: List[str] = ["# E0-T0 vs E2-T0 on the Push-T valid split (sliding starts, scene-level statistics; single seed)", ""]
    H = max(e["H"] for e in evals.values()); t = np.arange(1, H + 1)
    stats: Dict[str, Dict[str, tuple]] = {}
    keys = [("state_pos", "probe position error (px)"), ("latent_ratio", "latent MSE / copy-last MSE"), ("action_sens", "action sensitivity"),
            ("latent_mse", "latent MSE")]
    for lab, e in evals.items():
        sc = e["scene"]; stats[lab] = {}
        for k, _ in keys:
            if k in e:
                stats[lab][k] = boot(scene_means(e[k], sc), a.n_boot)
        if "copy_last_state_pos" in e:
            stats[lab]["copy_last_state_pos"] = boot(scene_means(e["copy_last_state_pos"], sc), a.n_boot)
        for name, (km, kb) in (("surv_pos", ("state_pos", "copy_last_state_pos")), ("surv_lat", ("latent_mse", "copy_last_latent_mse"))):
            if km in e and kb in e:
                stats[lab][name] = boot(scene_means(survival(e[km], e[kb], e["mask"]), sc), a.n_boot)
        ns = stats[lab]["latent_mse"][3]
        md += [f"## {lab}: `{e['meta']['run_dir']}` ckpt {e['meta'].get('ckpt', e['meta'].get('epoch'))}, {e['meta']['n_windows']} windows from "
               f"{len(np.unique(sc))} scenes, stride {e['meta']['stride']}" + (f", E2 relative residual {e['rel_residual']:.4f}" if e["rel_residual"] else ""), "",
               "| step | n_scenes | probe pos err px [95 % CI] | copy-last pos | latent MSE | latent / copy-last [CI] | action sens [CI] | S_pos(t) | S_lat(t) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for h in [x for x in HS if x <= e["H"]]:
            i = h - 1; row = [f"{h}{' †' if ns[i] < MIN_SCENES else ''}", f"{ns[i]}"]
            for k in ("state_pos", "copy_last_state_pos", "latent_mse", "latent_ratio", "action_sens", "surv_pos", "surv_lat"):
                if k in stats[lab]:
                    m, lo, hi, _ = stats[lab][k]
                    fmt = ".1f" if "pos" in k and "surv" not in k else ".3f" if k == "latent_mse" else ".2f"
                    row.append(f"{m[i]:{fmt}} [{lo[i]:{fmt}}, {hi[i]:{fmt}}]" if k in ("state_pos", "latent_ratio", "action_sens") else f"{m[i]:{fmt}}")
                else:
                    row.append("–")
            md.append("| " + " | ".join(row) + " |")
        md.append("")
    md.append("† fewer than 10 scenes reach this step; dashed in the figures.\n")

    # paired Δ E2 − E0 by scene -------------------------------------------------------------------------------------
    rows = []
    if "E0" in evals and "E2" in evals:
        e0, e2 = evals["E0"], evals["E2"]
        s0, s2 = np.unique(e0["scene"]), np.unique(e2["scene"])
        assert np.array_equal(s0, s2), "E0 and E2 evaluated on different scenes"
        md += ["## Paired Δ = E2 − E0 (per scene, 95 % CI over scenes; negative = E2 better)", "", "| metric | step | n_scenes | Δ [95 % CI] | E2 | E0 |", "|---|---|---|---|---|---|"]
        for k, _ in keys[:3]:
            if k not in e0 or k not in e2:
                continue
            d = scene_means(e2[k], e2["scene"]) - scene_means(e0[k], e0["scene"])
            m, lo, hi, ns = boot(d, a.n_boot)
            rows.append((k, m, lo, hi, ns))
            for h in [x for x in HS if x <= min(e0["H"], e2["H"])]:
                i = h - 1
                md.append(f"| {k} | {h}{' †' if ns[i] < MIN_SCENES else ''} | {ns[i]} | {m[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}] | "
                          f"{stats['E2'][k][0][i]:.3f} | {stats['E0'][k][0][i]:.3f} |")
        md.append("")

    # figures ----------------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    panels = [("state_pos", "probe position error (px)"), ("latent_ratio", "latent MSE / copy-last MSE (own encoder)"), ("action_sens", "action sensitivity (foreign-scene actions)")]
    for ax, (k, yl) in zip(axes.flat, panels):
        for lab, st in stats.items():
            if k in st:
                m, lo, hi, ns = st[k]; tt = np.arange(1, len(m) + 1)
                plot_line(ax, tt, m, lo, hi, ns, COLORS.get(lab, INK), "-", lab)
        if k == "state_pos":
            for lab, st in stats.items():
                if "copy_last_state_pos" in st:
                    m, lo, hi, ns = st["copy_last_state_pos"]; ax.plot(np.arange(1, len(m) + 1), m, color=REPEAT, ls=":", lw=2.5, label="copy last context frame (true state)"); break
        if k == "latent_ratio":
            ax.axhline(1, color=REPEAT, lw=1.5)
        ax.set_ylabel(yl); ax.legend(fontsize=10)
    ax = axes[1, 1]
    for lab, st in stats.items():
        ns = st["latent_mse"][3]; ax.plot(np.arange(1, len(ns) + 1), ns, color=COLORS.get(lab, INK), label=lab)
    ax.axhline(MIN_SCENES, color=REPEAT, ls="--", lw=1.2); ax.set_ylabel("n_scenes(t)"); ax.legend(fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("rollout step (dotted = fewer than 10 scenes)")
    fig.suptitle("Push-T valid split, sliding starts every 10 raw steps; mean over scenes, 95 % scene-bootstrap CI; single seed", x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_curves.png", dpi=150); plt.close(fig)

    if rows:
        fig, axes = plt.subplots(1, len(rows), figsize=(6 * len(rows), 5))
        for ax, (k, m, lo, hi, ns) in zip(np.atleast_1d(axes), rows):
            tt = np.arange(1, len(m) + 1)
            plot_line(ax, tt, m, lo, hi, ns, E2_COLOR, "-", "Δ E2 − E0")
            ax.axhline(0, color=REPEAT, lw=1.5); ax.set_xlabel("rollout step"); ax.set_ylabel(f"Δ {k} (E2 − E0)"); ax.set_title(k, loc="left")
        fig.suptitle("Paired per-scene differences E2 − E0 with 95 % scene-bootstrap CI (negative = E2 better)", x=0.01, ha="left", fontsize=13, color=INK)
        fig.tight_layout(); fig.savefig(out / "fig_delta.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (k, title) in zip(axes, (("surv_pos", "probe position vs copy-last state"), ("surv_lat", "latent MSE vs copy-last latent"))):
        for lab, st in stats.items():
            if k in st:
                m, lo, hi, ns = st[k]; plot_line(ax, np.arange(1, len(m) + 1), m, lo, hi, ns, COLORS.get(lab, INK), "-", lab)
        ax.set_ylim(0, 1.02); ax.set_xlabel("rollout step"); ax.set_ylabel("S(t): fraction still beating the baseline"); ax.set_title(title, loc="left"); ax.legend(fontsize=10)
    fig.suptitle("Skill-horizon survival (scene-averaged, 95 % scene-bootstrap CI)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_skill.png", dpi=150); plt.close(fig)
    (out / "e0e2_tables.md").write_text("\n".join(md))
    print("\n".join(md)); print(f"[e0e2] -> {out}")


if __name__ == "__main__":
    main()
