"""RQ1 (steps 3–5, 2026-11-17): paired, scene-clustered bootstrap statistics and figures for the baseline-relative metrics.

    python -m rswm.eval.rq1_report [--out outputs/figures/rq1] [--n_boot 10000] [--epoch latest]

Inputs: the scene-level Push-T evals (`<run>/eval/scenes_h20_n216_e<epoch>`, `scenes_h40_n202_e<epoch>`; rswm.eval.pusht_scenes,
scripts/server/rq1_eval.sh) and the cross-environment evals of the authors' checkpoints (Push-T scenes, Wall valid h9, PointMaze
valid h17) plus our Wall T0/T2 e6 on the same Wall set. Missing evals are skipped, so the script can be run while the queue runs.

Statistics. Every variant with several seeds is first averaged over seeds per trajectory (same trajectories for every run), then
Δ = A − B is formed per trajectory and its mean is bootstrapped (default 10 000 resamples) by resampling SCENES with replacement
(replays of one scene are not independent; see experiments.md 2026-11-17 step 1). Sets with fewer than 10 scenes (the h40 set:
2 scenes × 101 replays) fall back to trajectory-level resampling and are flagged "n_scene = 2" in every table.

Outputs (outputs/figures/rq1/): fig_curves_<set>.png (latent_gain(t) and probe position error with the copy-last baseline, 95 % CI
bands), fig_skill_horizon.png (ECDFs), fig_forest.png (paired Δ with 95 % CI at h10 / h20 / h40), fig_cross_env.png (authors'
Push-T / Wall / PointMaze), rq1_tables.md (everything quoted in notes/eval_tables.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from rswm import paths
from rswm.eval.presentation import AUTHORS, INK, MUTED, REPEAT, SLOT, _plt

E2_COLOR = "#7b5cd6"
GROUPS: Dict[str, Tuple[List[str], str, str]] = {  # label -> (run dirs, colour, linestyle)
    "authors": (["data/checkpoints/dino_wm/outputs/pusht"], AUTHORS, "-"),
    "T0": ([f"outputs/pusht/e0_dino/t0_onestep/{s}_r1000e10" for s in (0, 1, 2)], SLOT["T0"], "-"),
    "T1": (["outputs/pusht/e0_dino/t1_unroll/0_r1000e10"], SLOT["T1"], "-"),
    "T2": ([f"outputs/pusht/e0_dino/t2_consistency/{s}_r1000e10" for s in (0, 1, 2)], SLOT["T2"], "-"),
    "T2-v2": (["outputs/pusht/e0_dino/t2v2_consistency/0_r1000e10"], SLOT["T2-v2"], "-"),
    "T3": (["outputs/pusht/e0_dino/t3_perturb/0_r1000e10"], SLOT["T3"], "-"),
    "E2+T0": ([f"outputs/pusht/e2_dino_ctrl/t0_onestep/{s}_r1000e10" for s in (0, 1, 2)], SLOT["T0"], "--"),
    "E2+T3": ([f"outputs/pusht/e2_dino_ctrl/t3_perturb/{s}_r1000e10" for s in (0, 1, 2)], SLOT["T3"], "--"),
    "transfer(E2+T3)+T0": (["outputs/pusht/e2frozen_t3/t0_onestep/0_r1000e10"], E2_COLOR, "--"),
}
SETS = {"h20": ("scenes_h20_n216_e{epoch}", "configs/eval_sets/pusht_scenes_h20.json"),
        "h40": ("scenes_h40_n202_e{epoch}", "configs/eval_sets/pusht_scenes_h40.json")}
COMPARISONS = [("T0", "authors"), ("T3", "T0"), ("T1", "T0"), ("T2", "T0"), ("T2-v2", "T0"), ("E2+T0", "T0"), ("E2+T3", "T3"),
               ("transfer(E2+T3)+T0", "T0")]
HORIZONS = (10, 20, 40)
CROSS_ENV = {  # label -> (eval dir, colour, ls)
    "Push-T (authors, 108 scenes, h20)": ("data/checkpoints/dino_wm/outputs/pusht/eval/scenes_h20_n216_e{epoch}", SLOT["T0"], "-"),
    "Push-T (authors, 2 scenes, h40)": ("data/checkpoints/dino_wm/outputs/pusht/eval/scenes_h40_n202_e{epoch}", SLOT["T0"], ":"),
    "Wall (authors, valid, h9)": ("data/checkpoints/dino_wm/outputs/wall_single/eval/valid_h9_n192_e{epoch}", SLOT["T2"], "-"),
    "PointMaze (authors, valid, h17)": ("data/checkpoints/dino_wm/outputs/point_maze/eval/valid_h17_n200_e{epoch}", SLOT["T1"], "-"),
    "Wall (ours T0 e6)": ("outputs/wall/e0_dino/t0_onestep/0_full_e6/eval/valid_h9_n192_e{epoch}", SLOT["T2"], "--"),
    "Wall (ours T2 e6)": ("outputs/wall/e0_dino/t2_consistency/0_full_e6/eval/valid_h9_n192_e{epoch}", SLOT["T2"], "-."),
}
KEYS = ["latent_mse", "copy_last_latent_mse", "latent_gain", "latent_ratio", "state_pos", "copy_last_state_pos", "state_pos_gain",
        "state_pos_ratio", "skill_horizon_latent", "skill_horizon_pos", "action_sens", "state_pos_floor"]


# ----------------------------------------------------------------------------- loading
def load_eval(d: Path) -> Optional[Dict[str, np.ndarray]]:
    if not (d / "curves.npz").exists() or not (d / "metrics.json").exists():
        return None
    c = np.load(d / "curves.npz")
    if "latent_gain" not in c or "state_pos" not in c:
        return None  # rq1_eval.sh not finished for this dir
    out = {k: c[k] for k in KEYS if k in c}
    out["traj_idx"] = c["traj_idx"]
    out["meta"] = json.load(open(d / "metrics.json"))["meta"]
    return out


def load_group(run_dirs: List[str], eval_name: str, root: Path) -> Optional[Dict[str, np.ndarray]]:
    """Per-trajectory mean over the available seeds of every key; 'n_seeds' and the per-seed arrays for skill horizons."""
    parts = [e for e in (load_eval(root / r / "eval" / eval_name) for r in run_dirs) if e is not None]
    if not parts:
        return None
    ref = parts[0]["traj_idx"]
    assert all(np.array_equal(p["traj_idx"], ref) for p in parts), "seeds evaluated on different trajectories"
    g = {k: np.mean([p[k] for p in parts], 0) for k in KEYS if all(k in p for p in parts)}
    g["per_seed"] = {k: np.stack([p[k] for p in parts]) for k in ("skill_horizon_latent", "skill_horizon_pos") if k in parts[0]}
    g["n_seeds"], g["traj_idx"], g["meta"] = len(parts), ref, parts[0]["meta"]
    return g


def scenes_of(set_file: Path, traj_idx: np.ndarray) -> np.ndarray:
    d = json.load(open(set_file))
    m = dict(zip(d["traj_idx"], d["scene"]))
    return np.array([m[int(i)] for i in traj_idx])


# ----------------------------------------------------------------------------- bootstrap
def cluster_boot_mean(x: np.ndarray, cluster: np.ndarray, n_boot: int, seed: int = 0, min_clusters: int = 10):
    """Bootstrap the mean of x (n,) [or (n, T) column-wise] by resampling clusters (scenes); trajectory-level if there are fewer
    than `min_clusters` clusters. Returns (mean, lo, hi, mode)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    uniq = np.unique(cluster)
    if len(uniq) >= min_clusters:
        groups = [np.where(cluster == u)[0] for u in uniq]
        sums = np.stack([x[g].sum(0) for g in groups]); cnts = np.array([len(g) for g in groups], dtype=float)
        pick = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        means = (sums[pick].sum(1).T / cnts[pick].sum(1)).T
        mode = "scene"
    else:
        pick = rng.integers(0, len(x), size=(n_boot, len(x)))
        means = x[pick].mean(1)
        mode = "trajectory"
    lo, hi = np.percentile(means, 2.5, 0), np.percentile(means, 97.5, 0)
    return x.mean(0), lo, hi, mode


def cluster_boot_ratio_of_means(num: np.ndarray, den: np.ndarray, cluster: np.ndarray, n_boot: int, seed: int = 0, min_clusters: int = 10):
    """mean(num) / mean(den) per column with a cluster (or trajectory) bootstrap CI — robust where single trajectories have a
    near-zero baseline error (mean of per-trajectory ratios explodes there)."""
    rng = np.random.default_rng(seed)
    num, den = np.asarray(num, float), np.asarray(den, float)
    uniq = np.unique(cluster)
    if len(uniq) >= min_clusters:
        groups = [np.where(cluster == u)[0] for u in uniq]
        sn, sd = np.stack([num[g].sum(0) for g in groups]), np.stack([den[g].sum(0) for g in groups])
        pick = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        r = sn[pick].sum(1) / sd[pick].sum(1)
    else:
        pick = rng.integers(0, len(num), size=(n_boot, len(num)))
        r = num[pick].sum(1) / den[pick].sum(1)
    return num.mean(0) / den.mean(0), np.percentile(r, 2.5, 0), np.percentile(r, 97.5, 0)


def ecdf(v: np.ndarray):
    s = np.sort(v)
    return s, np.arange(1, len(s) + 1) / len(s)


# ----------------------------------------------------------------------------- figures
def fig_curves(groups: Dict[str, dict], scene: np.ndarray, set_name: str, n_boot: int, out: Path, plt) -> List[str]:
    T = next(iter(groups.values()))["latent_mse"].shape[1]
    t = np.arange(1, T + 1)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    lines: List[str] = []
    for col, labels in enumerate([[l for l in groups if not l.startswith("E2") and not l.startswith("transfer")],
                                  [l for l in groups if l.startswith("E2") or l.startswith("transfer") or l == "T0"]]):
        ax_g, ax_p = axes[0, col], axes[1, col]
        if not labels:
            ax_g.axis("off"); ax_p.axis("off"); continue
        for lab in labels:
            g = groups[lab]; color, ls = GROUPS[lab][1], GROUPS[lab][2]
            m, lo, hi, mode = cluster_boot_mean(g["latent_gain"], scene, n_boot)
            ax_g.plot(t, m, color=color, ls=ls, label=f"{lab} ({g['n_seeds']} seed{'s' if g['n_seeds'] > 1 else ''})"); ax_g.fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)
            m, lo, hi, _ = cluster_boot_mean(g["state_pos"], scene, n_boot)
            ax_p.plot(t, m, color=color, ls=ls, label=lab); ax_p.fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)
        base = groups[labels[0]]
        m, lo, hi, _ = cluster_boot_mean(base["copy_last_state_pos"], scene, n_boot)
        ax_p.plot(t, m, color=REPEAT, ls=":", lw=2.5, label="copy last context frame (true state)"); ax_p.fill_between(t, lo, hi, color=REPEAT, alpha=0.15, lw=0)
        if "state_pos_floor" in base:
            ax_p.plot(t, base["state_pos_floor"].mean(0), color=REPEAT, ls="--", lw=1.2, label="probe floor (true latents)")
        ax_g.axhline(0, color=REPEAT, lw=1.5); ax_g.text(T, 0, "copy-last baseline ", ha="right", va="bottom", color=MUTED, fontsize=11)
        ax_g.set_ylabel("latent gain = MSE(copy-last) − MSE(model)"); ax_p.set_ylabel("probe position error (px)")
        ax_g.set_title(["E0 (frozen DINOv2): objectives", "E2 (trainable bypass) vs E0+T0"][col], loc="left")
        ax_p.set_xlabel("rollout step"); ax_g.legend(fontsize=11, loc="upper left"); ax_p.legend(fontsize=10, loc="upper left")
    sc = len(np.unique(scene)); n = len(scene)
    fig.suptitle(f"Push-T, {set_name} set: {n} trajectories from {sc} scene{'s' if sc > 1 else ''}; bands = 95 % bootstrap CI over "
                 f"{'scenes' if sc >= 10 else 'trajectories (n_scene = ' + str(sc) + ')'}", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(); fig.savefig(out / f"fig_curves_{set_name}.png", dpi=150); plt.close(fig)
    return lines


def fig_skill(groups: Dict[str, dict], set_name: str, out: Path, plt) -> None:
    T = next(iter(groups.values()))["latent_mse"].shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, key, title in zip(axes, ("skill_horizon_latent", "skill_horizon_pos"),
                              ("latent space: first step with MSE(model) ≥ MSE(copy-last)", "probe position: first step with err(model) ≥ err(copy-last state)")):
        for lab, g in groups.items():
            v = g["per_seed"][key].ravel()  # pooled over seeds × trajectories
            x, y = ecdf(v)
            never = (v > T).mean()
            ax.step(np.append(x, T + 1), np.append(y, 1.0), where="post", color=GROUPS[lab][1], ls=GROUPS[lab][2],
                    label=f"{lab}: median {np.median(v):.0f}, never {never:.0%} (n {len(v)})")
        ax.axvline(T + 0.5, color=REPEAT, lw=1); ax.text(T + 0.6, 0.02, "never\n(T + 1)", color=MUTED, fontsize=10)
        ax.set_xlabel("skill horizon (rollout steps)"); ax.set_ylabel("fraction of trajectories (ECDF)"); ax.set_title(title, loc="left", fontsize=13)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle(f"Skill horizon vs the copy-last-frame baseline, Push-T {set_name} set (per trajectory, pooled over seeds)", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(); fig.savefig(out / f"fig_skill_horizon_{set_name}.png", dpi=150); plt.close(fig)


def paired_rows(groups: Dict[str, dict], scene: np.ndarray, set_name: str, n_boot: int) -> List[dict]:
    rows = []
    T = next(iter(groups.values()))["latent_mse"].shape[1]
    for a, b in COMPARISONS:
        if a not in groups or b not in groups:
            continue
        for key, unit in (("state_pos", "px"), ("latent_ratio", "ratio"), ("skill_horizon_pos", "steps"), ("skill_horizon_latent", "steps")):
            if key.startswith("skill"):
                d = groups[a][key] - groups[b][key]
                m, lo, hi, mode = cluster_boot_mean(d, scene, n_boot)
                rows.append({"set": set_name, "A": a, "B": b, "metric": key, "h": T, "unit": unit, "delta": m, "lo": lo, "hi": hi, "mode": mode,
                             "n": len(d), "n_scene": len(np.unique(scene)), "seeds": f"{groups[a]['n_seeds']}/{groups[b]['n_seeds']}",
                             "A_mean": groups[a][key].mean(), "B_mean": groups[b][key].mean()})
                continue
            for h in HORIZONS:
                if h > T:
                    continue
                d = groups[a][key][:, h - 1] - groups[b][key][:, h - 1]
                m, lo, hi, mode = cluster_boot_mean(d, scene, n_boot)
                rows.append({"set": set_name, "A": a, "B": b, "metric": key, "h": h, "unit": unit, "delta": m, "lo": lo, "hi": hi, "mode": mode,
                             "n": len(d), "n_scene": len(np.unique(scene)), "seeds": f"{groups[a]['n_seeds']}/{groups[b]['n_seeds']}",
                             "A_mean": groups[a][key][:, h - 1].mean(), "B_mean": groups[b][key][:, h - 1].mean()})
    return rows


def fig_forest(rows: List[dict], out: Path, plt) -> None:
    sets = sorted({r["set"] for r in rows})
    fig, axes = plt.subplots(1, 2 * len(sets), figsize=(9 * len(sets), 7.5), squeeze=False)
    for si, s in enumerate(sets):
        for mi, (key, xl) in enumerate([("state_pos", "Δ probe position error (px), A − B"), ("latent_ratio", "Δ latent MSE / copy-last MSE, A − B")]):
            ax = axes[0, 2 * si + mi]
            rr = [r for r in rows if r["set"] == s and r["metric"] == key]
            labels, y = [], 0
            for a, b in COMPARISONS:
                sub = [r for r in rr if r["A"] == a and r["B"] == b]
                if not sub:
                    continue
                for r in sub:
                    off = {10: 0.25, 20: 0.0, 40: -0.25}[r["h"]]; col = {10: "#9ec1f0", 20: SLOT["T0"], 40: "#0b3f8a"}[r["h"]]
                    ax.errorbar(r["delta"], y + off, xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]], fmt="o", color=col, ms=6, capsize=3, lw=1.5)
                labels.append(f"{a} − {b}  (seeds {sub[0]['seeds']})"); y += 1
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=11); ax.invert_yaxis()
            ax.axvline(0, color=REPEAT, lw=1.5); ax.set_xlabel(xl, fontsize=12)
            n_sc = rr[0]["n_scene"] if rr else 0
            ax.set_title(f"{s} set: n = {rr[0]['n'] if rr else 0}, {n_sc} scene{'s' if n_sc != 1 else ''}\n({rr[0]['mode'] if rr else ''}-level bootstrap)", loc="left", fontsize=11)
            lim = max(abs(v) for r in rr for v in (r["lo"], r["hi"])) * 1.1 if rr else 1
            ax.set_xlim(-lim, lim)
    handles = [plt.Line2D([], [], ls="none", marker="o", color=col, label=f"h{h}") for h, col in ((10, "#9ec1f0"), (20, SLOT["T0"]), (40, "#0b3f8a"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=12, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Paired differences (per trajectory, seeds averaged first) with 95 % bootstrap CI; negative = A better", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out / "fig_forest.png", dpi=150); plt.close(fig)


def fig_cross_env(evals: Dict[str, dict], n_boot: int, out: Path, plt) -> List[str]:
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    lines = []
    for lab, e in evals.items():
        color, ls = CROSS_ENV[lab][1], CROSS_ENV[lab][2]
        T = e["latent_mse"].shape[1]; t = np.arange(1, T + 1); n = e["latent_mse"].shape[0]
        clusters = e.get("scene", np.arange(n))
        m, lo, hi, _ = cluster_boot_mean(e["latent_mse"], clusters, n_boot)
        axes[0].plot(t, m, color=color, ls=ls, label=lab); axes[0].fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)
        for ax, (num, den) in zip(axes[1:3], (("latent_mse", "copy_last_latent_mse"), ("state_pos", "copy_last_state_pos"))):
            m, lo, hi = cluster_boot_ratio_of_means(e[num], e[den], clusters, n_boot)
            ax.plot(t, m, color=color, ls=ls, label=lab); ax.fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)
        v = e["skill_horizon_latent"]; x, y = ecdf(v / T)  # normalised by the set's horizon
        axes[3].step(np.append(x, 1.05), np.append(y, 1.0), where="post", color=color, ls=ls, label=f"{lab}: never {(v > T).mean():.0%}")
        sh, sp = e["skill_horizon_latent"], e["skill_horizon_pos"]
        lines.append(f"| {lab} | {n} | {T} | " + " / ".join(f"{e['latent_mse'][:, h - 1].mean():.3f}" for h in (1, 5, 10, min(20, T), T) if h <= T) +
                     " | " + " / ".join(f"{e['latent_ratio'][:, h - 1].mean():.2f}" for h in (1, 5, 10, min(20, T), T) if h <= T) +
                     " | " + " / ".join(f"{e['state_pos'][:, h - 1].mean():.1f}" for h in (1, 5, 10, min(20, T), T) if h <= T) +
                     " | " + " / ".join(f"{e['copy_last_state_pos'][:, h - 1].mean():.1f}" for h in (1, 5, 10, min(20, T), T) if h <= T) +
                     f" | {sh.mean():.1f} / {np.median(sh):.0f} / {(sh > T).mean():.0%} | {sp.mean():.1f} / {np.median(sp):.0f} / {(sp > T).mean():.0%} |")
    axes[0].set_yscale("log"); axes[0].set_ylabel("latent MSE (log; absolute, same encoder)"); axes[1].set_ylabel("mean latent MSE / mean copy-last")
    axes[2].set_ylabel("mean pos. error / mean copy-last pos. error"); axes[3].set_ylabel("ECDF of skill horizon / horizon")
    axes[1].axhline(1, color=REPEAT, lw=1.5); axes[2].axhline(1, color=REPEAT, lw=1.5)
    for ax in axes[:3]:
        ax.set_xlabel("rollout step")
    axes[3].set_xlabel("latent skill horizon / horizon (> 1 = never)")
    axes[0].legend(fontsize=9); axes[3].legend(fontsize=9, loc="upper left")
    fig.suptitle("Authors' checkpoints across environments (+ our Wall runs): absolute and baseline-relative error vs step, 95 % CI bands", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_cross_env.png", dpi=150); plt.close(fig)
    return lines


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "rq1"))
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--epoch", default="latest")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = paths.REPO_ROOT
    plt = _plt(); plt.rcParams.update({"font.size": 12, "legend.fontsize": 10})
    md: List[str] = []
    all_rows: List[dict] = []
    for set_name, (eval_pat, set_file) in SETS.items():
        eval_name = eval_pat.format(epoch=a.epoch)
        groups = {lab: g for lab, g in ((lab, load_group(dirs, eval_name, root)) for lab, (dirs, _, _) in GROUPS.items()) if g is not None}
        if not groups:
            md.append(f"\n(no evals yet for {eval_name})"); continue
        scene = scenes_of(root / set_file, next(iter(groups.values()))["traj_idx"])
        T = next(iter(groups.values()))["latent_mse"].shape[1]
        n_sc = len(np.unique(scene)); mode = "scene" if n_sc >= 10 else "trajectory"
        md += [f"\n### {set_name} set: `{eval_name}`, n = {len(scene)} trajectories from {n_sc} scene(s); CI = 95 % bootstrap over {'scenes' if mode == 'scene' else 'trajectories'} ({a.n_boot} resamples)", "",
               "| variant | seeds | latent MSE h1/5/10/20/40 | copy-last MSE | latent ratio h10/20/40 | pos err px h1/10/20/40 [95 % CI at h20] | copy-last pos | skill_h latent mean/median/never | skill_h pos mean/median/never | action sens h10/h20 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        hs = [h for h in (1, 5, 10, 20, 40) if h <= T]
        for lab, g in groups.items():
            m, lo, hi, _ = cluster_boot_mean(g["state_pos"][:, min(20, T) - 1], scene, a.n_boot)
            shl, shp = g["per_seed"]["skill_horizon_latent"].ravel(), g["per_seed"]["skill_horizon_pos"].ravel()
            md.append(f"| {lab} | {g['n_seeds']} | " + " / ".join(f"{g['latent_mse'][:, h - 1].mean():.3f}" for h in hs) +
                      " | " + " / ".join(f"{g['copy_last_latent_mse'][:, h - 1].mean():.3f}" for h in hs) +
                      " | " + " / ".join(f"{g['latent_ratio'][:, h - 1].mean():.2f}" for h in hs if h >= 10) +
                      " | " + " / ".join(f"{g['state_pos'][:, h - 1].mean():.1f}" for h in hs if h != 5) + f" [{lo:.1f}, {hi:.1f}]" +
                      " | " + " / ".join(f"{g['copy_last_state_pos'][:, h - 1].mean():.1f}" for h in hs if h != 5) +
                      f" | {shl.mean():.1f} / {np.median(shl):.0f} / {(shl > T).mean():.0%} | {shp.mean():.1f} / {np.median(shp):.0f} / {(shp > T).mean():.0%}" +
                      f" | {g['action_sens'][:, 9].mean():.2f} / {g['action_sens'][:, min(20, T) - 1].mean():.2f} |")
        if n_sc < 10:  # few scenes: show the per-scene means so that the between-scene spread is visible
            md += ["", f"Per-scene mean probe position error (px) at h20 / h{T} (scenes {', '.join(str(u) for u in np.unique(scene))}); the trajectory-level CI above ignores this spread:", ""]
            for lab, g in groups.items():
                cells = [f"scene {u}: {g['state_pos'][scene == u, min(20, T) - 1].mean():.1f} / {g['state_pos'][scene == u, T - 1].mean():.1f}" for u in np.unique(scene)]
                md.append(f"- {lab}: " + "; ".join(cells))
        rows = paired_rows(groups, scene, set_name, a.n_boot); all_rows += rows
        md += ["", f"Paired Δ (A − B, per trajectory after averaging seeds; negative = A better; 95 % CI over {'scenes' if mode == 'scene' else 'trajectories'}):", "",
               "| A − B | seeds A/B | metric | h | Δ [95 % CI] | A mean | B mean |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            md.append(f"| {r['A']} − {r['B']} | {r['seeds']} | {r['metric']} | {r['h']} | {r['delta']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['A_mean']:.2f} | {r['B_mean']:.2f} |")
        fig_curves(groups, scene, set_name, a.n_boot, out, plt)
        fig_skill(groups, set_name, out, plt)
    if all_rows:
        fig_forest(all_rows, out, plt)
    # cross-environment
    evals = {}
    for lab, (d, _, _) in CROSS_ENV.items():
        e = load_eval(root / d.format(epoch=a.epoch))
        if e is not None:
            if "scenes_" in d:
                e["scene"] = scenes_of(root / SETS["h20" if "h20" in d else "h40"][1], e["traj_idx"])
            evals[lab] = e
    if evals:
        md += ["", "### Cross-environment (authors' checkpoints; our Wall runs on the same Wall set)", "",
               "| eval | n | T | latent MSE h1/5/10/20/T | latent ratio | pos err | copy-last pos | skill_h latent mean/median/never | skill_h pos | ", "|---|---|---|---|---|---|---|---|---|"]
        md += fig_cross_env(evals, a.n_boot, out, plt)
    (out / "rq1_tables.md").write_text("\n".join(md))
    print("\n".join(md)); print(f"[rq1_report] -> {out}")


if __name__ == "__main__":
    main()
