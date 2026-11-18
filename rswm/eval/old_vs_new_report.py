"""Old-setting E0-T0 (1000 trajectories = scenes 0-9, 10 epochs, seeds 0/1/2) vs full-data E0-T0 (32 920 steps) on the valid split,
same sliding-start pipeline, same E0 probe (n* = 1600). Scene means, scene bootstrap, paired Δ(new − old) per scene."""
import sys, json, numpy as np
from pathlib import Path
from rswm import paths
from rswm.eval.e0e2_report import load, scene_means, boot, HS
R = (paths.REPO_ROOT / "outputs/pusht/e0_dino/t0_onestep")
evs = {f"old_s{s}": load(R / f"{s}_r1000e10/eval/valid_slide10_h20_latest") for s in (0, 1, 2)}
evs["new_full33k"] = load(R / "0_full33k/eval/valid_slide10_h20_step32920")
evs["authors"] = load((paths.REPO_ROOT / "data/checkpoints/dino_wm/outputs/pusht/eval/valid_slide10_h20_latest"))
missing = [k for k, v in evs.items() if v is None]
assert not missing, missing
probes = {k: v["meta"].get("probe") for k, v in evs.items()}
print("probes:", probes)
sc = {k: scene_means(np.ones_like(v["state_pos"]) * v["state_pos"], v["scene"]) for k, v in evs.items()}
lr = {k: scene_means(v["latent_ratio"], v["scene"]) for k, v in evs.items()}
idx = [h - 1 for h in HS]
lines = ["| model | " + " | ".join(f"h{h}" for h in HS) + " |", "|---|" + "---|" * len(HS)]
for k in evs:
    m, lo, hi, ns = boot(sc[k], 10000)
    lines.append(f"| {k} pos px | " + " | ".join(f"{m[i]:.1f} [{lo[i]:.1f}, {hi[i]:.1f}] ({ns[i]})" for i in idx) + " |")
for k in evs:
    m, lo, hi, ns = boot(lr[k], 10000)
    lines.append(f"| {k} latent ratio | " + " | ".join(f"{m[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]" for i in idx) + " |")
old_mean = np.nanmean(np.stack([sc[f"old_s{s}"] for s in (0, 1, 2)]), 0)
for name, ref in [("Δ new − mean(old s0..s2)", old_mean)] + [(f"Δ new − old_s{s}", sc[f"old_s{s}"]) for s in (0, 1, 2)]:
    m, lo, hi, ns = boot(sc["new_full33k"] - ref, 10000)
    lines.append(f"| {name} pos px | " + " | ".join(f"{m[i]:+.1f} [{lo[i]:+.1f}, {hi[i]:+.1f}]" for i in idx) + " |")
m, lo, hi, ns = boot(lr["new_full33k"] - np.nanmean(np.stack([lr[f"old_s{s}"] for s in (0, 1, 2)]), 0), 10000)
lines.append(f"| Δ new − mean(old) latent ratio | " + " | ".join(f"{m[i]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]" for i in idx) + " |")
out = "\n".join(lines)
print(out)
(paths.REPO_ROOT / "outputs/figures/e0_vs_e2/old_vs_new_tables.md").write_text(
    "# Old-setting E0-T0 (scenes 0-9, 1000 traj × 10 ep, seeds 0/1/2) vs full-data E0-T0 (32 920 steps, seed 0) on valid\n"
    "sliding starts stride 10, h20, 229 windows / 21 scenes, same E0 probe (n* = 1600); scene mean [95 % scene bootstrap] (n_scenes)\n\n" + out + "\n")
