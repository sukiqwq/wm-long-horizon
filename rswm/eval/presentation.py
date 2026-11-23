"""Presentation figures (plan of 2026-11-11 §6) -> outputs/figures/presentation/. Run daily; every figure is produced
only when its runs exist (missing ones are listed), so the same command works from 11-13 to the deadline.

    python -m rswm.eval.presentation [--out $RSWM_OUTPUT_DIR/figures/presentation] [--epoch latest]

Figures (large fonts for projection, one categorical hue per objective, fixed slot order; E2 runs = dashed):
  1 fig1_error_accumulation.png  latent MSE + probe position error vs step: E0+T0 (3 seeds, mean ± std), authors' model,
                                 repeat-last-frame baseline (latent MSE of the last context frame vs the true frame)
  2 fig2_bars_h20.png            h20 probe position error and h20 action sensitivity per objective (bar = mean, dots = seeds)
  3 fig3_e2_t0.png               E2+T0: relative residual norm vs epoch (train log) + error curves vs E0+T0
  4 fig4_e2_t1_and_t2v2.png      E2+T1 vs E0+T1 error curves; E0+T2-v2 action sensitivity (monitor) vs epoch
  5 fig5_transfer.png            transfer test(s) vs E0+T0 error curves
Push-T only; eval set = train-heldout h40 n50 (`<run>/eval/train_h40_n50_e<epoch>`)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from rswm import paths

SLOT = {"T0": "#2a78d6", "T1": "#eb6834", "T2": "#1baf7a", "T3": "#eda100", "T2-v2": "#e87ba4"}  # dataviz palette, fixed order
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
AUTHORS, REPEAT = "#52514e", "#8a8a86"
OBJ = {"t0_onestep": "T0", "t1_unroll": "T1", "t2_consistency": "T2", "t3_perturb": "T3", "t2v2_consistency": "T2-v2"}
ENC = {"e0_dino": "E0", "e2_dino_ctrl": "E2"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 16, "legend.fontsize": 14, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2.0})
    return plt


# ----------------------------------------------------------------------------- data discovery
class Run:
    def __init__(self, run_dir: Path, epoch: str):
        self.run_dir = run_dir
        self.enc_tag, self.obj, seed_tag = run_dir.parts[-3], run_dir.parts[-2], run_dir.parts[-1]
        self.seed = int(seed_tag.split("_")[0])
        self.eval_dir = run_dir / "eval" / f"train_h40_n50_e{epoch}"
        self.ok = (self.eval_dir / "curves.npz").exists() and (self.eval_dir / "metrics.json").exists()
        self.curves = dict(np.load(self.eval_dir / "curves.npz")) if self.ok else {}
        self.metrics = json.load(open(self.eval_dir / "metrics.json")) if self.ok else {}

    @property
    def enc(self) -> str:
        if self.enc_tag.startswith("e2frozen"):
            return "transfer(" + self.enc_tag.split("_", 1)[1] + ")"
        return ENC.get(self.enc_tag, self.enc_tag)

    @property
    def objective(self) -> str:
        return OBJ.get(self.obj, self.obj)

    @property
    def label(self) -> str:
        return f"{self.enc}+{self.objective}"


def discover(out_root: Path, epoch: str) -> List[Run]:
    runs = [Run(p, epoch) for p in sorted(out_root.glob("pusht/*/*/*_r1000e10")) if (p / "hydra.yaml").exists()]
    return [r for r in runs if r.ok]


def group(runs: List[Run], enc: str, obj: str) -> List[Run]:
    return [r for r in runs if r.enc == enc and r.objective == obj]


def authors_eval() -> Optional[Path]:
    p = paths.data_dir() / "checkpoints/dino_wm/outputs/pusht/eval/train_h40_n50_elatest"
    return p if (p / "curves.npz").exists() else None


def repeat_last_latent_mse(eval_dir: Path) -> Optional[np.ndarray]:
    """latent MSE (per trajectory, per step) of 'predict the last context frame forever' from the eval's true latents."""
    import torch
    f = eval_dir / "latents.pt"
    if not f.exists():
        return None
    d = torch.load(f, map_location="cpu", weights_only=False)
    z = d["z_true"].float()  # (n, n_frames, N, E), frames 0..num_hist-1 = context
    n_ctx = int(json.load(open(eval_dir / "metrics.json"))["meta"]["num_hist"])
    last = z[:, n_ctx - 1 : n_ctx]
    return ((z[:, n_ctx:] - last) ** 2).mean(dim=(2, 3)).numpy()


def parse_train_log(run_dir: Path) -> Dict[str, List[float]]:
    """Per-epoch series from <run>/train.log: val_rel_residual, train_rel_residual, mon_action_sens_h10, mon_state_pos_h1,
    mon_latent_frame_var, mon_rel_residual (whatever the log holds)."""
    out: Dict[str, List[float]] = {}
    f = run_dir / "train.log"
    if not f.exists():
        return out
    for line in f.read_text(errors="ignore").splitlines():
        m = re.search(r"Epoch (\d+) components: (.*)$", line)
        if m:
            for k, v in re.findall(r"(\w+)=([-+0-9.eE]+)", m.group(2)):
                out.setdefault(k, []).append(float(v))
        m = re.search(r"Epoch (\d+) monitor \(valid\) .*?: (.*)$", line)
        if m:
            for k, v in re.findall(r"(\w+)=([-+0-9.eE]+)", m.group(2)):
                out.setdefault("mon_" + k, []).append(float(v))
    return out


# ----------------------------------------------------------------------------- drawing helpers
def band(ax, runs: List[Run], key: str, color: str, label: str, ls: str = "-"):
    arrs = [r.curves[key] for r in runs if key in r.curves]
    if not arrs:
        return
    T = min(a.shape[1] for a in arrs)
    seed_means = np.stack([a[:, :T].mean(0) for a in arrs])  # (seeds, T)
    x = np.arange(1, T + 1)
    m = seed_means.mean(0)
    ax.plot(x, m, color=color, ls=ls, label=label + (f" ({len(arrs)} seeds)" if len(arrs) > 1 else ""))
    if len(arrs) > 1:
        s = seed_means.std(0, ddof=1)
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)


def finish(ax, xlabel: str, ylabel: str, title: str, log: bool = False):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", color=INK)
    if log:
        ax.set_yscale("log")
    ax.legend(loc="best")


def save(fig, out: Path, name: str, made: List[str]):
    fig.tight_layout()
    fig.savefig(out / name, dpi=160)
    made.append(name)


# ----------------------------------------------------------------------------- figures
def fig1(plt, runs, out, made, missing):
    t0 = group(runs, "E0", "T0")
    if not t0:
        missing.append("fig1: no E0+T0 eval"); return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    band(axes[0], t0, "latent_mse", SLOT["T0"], "E0+T0, our budget")
    band(axes[1], t0, "state_pos", SLOT["T0"], "E0+T0, our budget")
    a = authors_eval()
    if a is not None:
        c = dict(np.load(a / "curves.npz"))
        x = np.arange(1, c["latent_mse"].shape[1] + 1)
        axes[0].plot(x, c["latent_mse"].mean(0), color=AUTHORS, ls="--", label="authors' public ckpt (123 858 updates = 2x ours)")
        if "state_pos" in c:
            axes[1].plot(x, c["state_pos"].mean(0), color=AUTHORS, ls="--", label="authors' model")
    rl = repeat_last_latent_mse(t0[0].eval_dir)
    if rl is not None:
        axes[0].plot(np.arange(1, rl.shape[1] + 1), rl.mean(0), color=REPEAT, ls=":", label="repeat last context frame")
    floor = t0[0].curves.get("state_pos_floor")
    if floor is not None:
        axes[1].axhline(floor.mean(), color=REPEAT, ls=":", label="probe floor (true latents)")
    finish(axes[0], "rollout step (×5 env steps)", "latent MSE", "Error accumulates over the rollout", log=True)
    finish(axes[1], "rollout step (×5 env steps)", "T-block position error (px)", "… and so does the decoded state")
    save(fig, out, "fig1_error_accumulation.png", made)


def fig2(plt, runs, out, made, missing):
    order = ["T0", "T1", "T2", "T2-v2", "T3"]
    groups = [(o, group(runs, "E0", o)) for o in order]
    groups = [(o, g) for o, g in groups if g]
    if not groups:
        missing.append("fig2: no E0 evals"); return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, key, h, ylabel, title in [(axes[0], "state_pos", 20, "position error at h=20 (px)", "Long-horizon state error (h = 20)"),
                                      (axes[1], "action_sens", 20, "action sensitivity at h=20", "Does the model still react to actions?")]:
        xs = np.arange(len(groups))
        for i, (o, g) in enumerate(groups):
            vals = [float(r.metrics[key][str(h)]["mean"]) for r in g if key in r.metrics]
            if not vals:
                continue
            ax.bar(i, np.mean(vals), width=0.6, color=SLOT[o], alpha=0.85, label=o)
            ax.scatter([i] * len(vals), vals, color=INK, s=36, zorder=3)
            mv = np.mean(vals)
            ax.text(i, mv, f" {mv:.0f}" if mv >= 10 else f" {mv:.2g}", ha="left", va="bottom", fontsize=13, color=MUTED)
        ax.set_xticks(xs); ax.set_xticklabels([f"{o}\n({len(g)} seed{'s' if len(g) > 1 else ''})" for o, g in groups])
        ax.set_ylabel(ylabel); ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
        if key == "action_sens":
            ax.axhline(0.3, color=REPEAT, ls=":", lw=1.5); ax.text(len(groups) - 0.5, 0.3, "gate 0.3", ha="right", va="bottom", fontsize=12, color=MUTED)
    fig.suptitle("E0 (frozen DINOv2), Push-T, epoch 10, dots = seeds", x=0.01, ha="left", fontsize=14, color=MUTED)
    save(fig, out, "fig2_bars_h20.png", made)


def fig3(plt, runs, out, made, missing):
    """Left: relative residual ‖Δ‖/‖z_dino‖ per epoch of every E2 run (validation monitor). Right: E2+T0 vs E0+T0 probe error."""
    e2 = group(runs, "E2", "T0"); e0 = group(runs, "E0", "T0")
    OBJ = {"t0_onestep": "T0", "t1_unroll": "T1", "t2v2_consistency": "T2-v2", "t3_perturb": "T3"}
    logs = {}
    for obj, short in OBJ.items():
        for d in sorted(paths.output_dir().glob(f"pusht/e2_dino_ctrl/{obj}/*_r1000e10")):
            l = parse_train_log(d)
            if l.get("val_rel_residual"):
                logs[d] = (short, l)
    if not logs and not e2:
        missing.append("fig3: no E2 run (train.log / eval)"); return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.subplots_adjust(wspace=0.3)
    for d, (short, l) in logs.items():
        y = l["val_rel_residual"]; axes[0].plot(np.arange(1, len(y) + 1), y, color=SLOT[short], ls="--", marker="o", ms=7,
                                                 label=f"E2+{short} seed {d.name.split('_')[0]}")
    axes[0].axhline(0.10, color=REPEAT, ls=":", lw=1.5); axes[0].text(1, 0.10, "H5 limit 10 %", va="bottom", fontsize=12, color=MUTED)
    finish(axes[0], "epoch", "‖Δ‖ / ‖z_dino‖ (validation)", "How far the objective moves the representation")
    if e0:
        band(axes[1], e0, "state_pos", SLOT["T0"], "E0+T0")
    if e2:
        band(axes[1], e2, "state_pos", SLOT["T0"], "E2+T0", ls="--")
    finish(axes[1], "rollout step", "T-block position error (px)", "E2+T0 vs E0+T0 (probe error)")
    save(fig, out, "fig3_e2_t0.png", made)


def fig4(plt, runs, out, made, missing):
    """Left: the second E2 run of the T1 gate (E2+T1, or E2+T3 if T1 collapsed) against its E0 twin and E0+T0.
    Right: E0+T2-v2's per-epoch monitor action sensitivity (the T2-v2 gate)."""
    second = "T1" if group(runs, "E2", "T1") or not group(runs, "E2", "T3") else "T3"
    e0, e2 = group(runs, "E0", second), group(runs, "E2", second)
    v2_dirs = sorted(paths.output_dir().glob("pusht/e0_dino/t2v2_consistency/*_r1000e10"))
    v2_logs = {d: parse_train_log(d) for d in v2_dirs}
    v2_logs = {d: l for d, l in v2_logs.items() if l.get("mon_action_sens_h10")}
    if not e0 and not v2_logs:
        missing.append("fig4: no E0+T1 / E0+T3 eval and no E0+T2-v2 train.log"); return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.subplots_adjust(wspace=0.3)
    if e0:
        band(axes[0], e0, "state_pos", SLOT[second], f"E0+{second}")
    if e2:
        band(axes[0], e2, "state_pos", SLOT[second], f"E2+{second}", ls="--")
    band(axes[0], group(runs, "E0", "T0"), "state_pos", SLOT["T0"], "E0+T0")
    what = "Multi-step unroll" if second == "T1" else "Noise injection (T1 gate → T3)"
    finish(axes[0], "rollout step", "T-block position error (px)", f"{what}: E0 vs E2" + ("" if e2 else "\n(E2 run pending)"))
    for d, l in v2_logs.items():
        y = l["mon_action_sens_h10"]; axes[1].plot(np.arange(1, len(y) + 1), y, color=SLOT["T2-v2"], marker="o", ms=7,
                                                   label=f"E0+T2-v2 seed {d.name.split('_')[0]} (monitor, h=10)")
        if l.get("train_consistency_lambda"):
            lam = l["train_consistency_lambda"]
            axes[1].text(len(lam), y[-1], f" λ={lam[-1]:.2g}", fontsize=12, color=MUTED, va="bottom")
    if v2_logs:
        axes[1].axhline(0.3, color=REPEAT, ls=":", lw=1.5); axes[1].text(1, 0.3, "gate 0.3", va="bottom", fontsize=12, color=MUTED)
        # the monitor (valid split, h10) stays above the gate, but the held-out eval says collapse: print that verdict
        v2 = group(runs, "E0", "T2-v2"); t0 = group(runs, "E0", "T0")
        if v2 and t0:
            m = lambda r, k, h: r.metrics[k][str(h)]["mean"]
            h1 = np.mean([m(r, "state_pos", 1) for r in v2]); h1_t0 = np.mean([m(r, "state_pos", 1) for r in t0])
            h20 = np.mean([m(r, "state_pos", 20) for r in v2]); a20 = np.mean([m(r, "action_sens", 20) for r in v2])
            axes[1].set_ylim(0, max(0.55, axes[1].get_ylim()[1] * 1.1))
            axes[1].text(0.97, 0.03, f"held-out eval, epoch 10: yes, it collapses\n"
                         f"h1 position {h1:.0f} px (T0 {h1_t0:.0f} px), h20 {h20:.0f} px, action sens h20 {a20:.3f}",
                         transform=axes[1].transAxes, va="bottom", ha="right", fontsize=12, color=INK,
                         bbox=dict(boxstyle="round", fc="white", ec=MUTED, alpha=0.9))
        finish(axes[1], "epoch", "action sensitivity (validation, h=10)", "T2-v2: does it still collapse?")
        axes[1].legend(loc="upper left")
    else:
        axes[1].set_title("E0+T2-v2: pending (training)", loc="left"); axes[1].axis("off")
    save(fig, out, "fig4_e2_t1_and_t2v2.png", made)


def fig5(plt, runs, out, made, missing):
    tr = [r for r in runs if r.enc.startswith("transfer")]
    if not tr:
        missing.append("fig5: no transfer-test eval"); return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    band(ax, group(runs, "E0", "T0"), "state_pos", SLOT["T0"], "E0+T0")
    for r in tr:
        src = r.enc[len("transfer("):-1].upper().replace("T2V2", "T2-v2")
        band(ax, [r], "state_pos", SLOT.get(src, SLOT["T3"]), f"frozen E2 encoder from E2+{src} + new T0 predictor", ls="--")
    finish(ax, "rollout step", "T-block position error (px)", "Is the representation itself better? (transfer test)")
    save(fig, out, "fig5_transfer.png", made)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "presentation"))
    ap.add_argument("--epoch", default="latest")
    a = ap.parse_args(argv)
    paths.export_env_defaults()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    runs = discover(paths.output_dir(), a.epoch)
    print("[presentation] evals found:", ", ".join(f"{r.label} s{r.seed}" for r in runs) or "none")
    made: List[str] = []; missing: List[str] = []
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(plt, runs, out, made, missing)
        plt.close("all")
    print("[presentation] written:", ", ".join(made) or "nothing", "->", out)
    for m in missing:
        print("[presentation] pending:", m)


if __name__ == "__main__":
    main()
