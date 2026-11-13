"""Diagnostic (2026-11-13, after T1 collapsed): is the unroll implementation a re-implementation of T0 at K = 1?

Trains two copies of the same freshly initialised model on the same batches for N steps:
  A: objective=t0_onestep (rswm loop)    B: objective=t1_unroll with K = 1
and additionally evaluates dino_wm's own VWorldModel.forward loss on model A's parameters for every batch (the
upstream E0+T0 loop). Dropout masks are aligned by re-seeding torch before each forward pass. Writes
<out>/unroll_k1_vs_t0.csv (step, total losses of A / B / upstream, z_loss of A / B / upstream, decoder_loss_pred of A) and prints
the max abs / rel differences. Expected: |A − B| at float precision (~1e-6); z_loss of A == upstream; the upstream total
is smaller by exactly decoder_loss_pred (the rswm loop adds that decoder-only term, notes/dino_wm_patches.md #9).

    CUDA_VISIBLE_DEVICES=7 python scripts/diag/unroll_k1_vs_t0.py env=pusht experiment=pusht_budget objective=t1_unroll \
        objective.K=1 objective.checkpoint=false env.dataset.n_rollout=150 tag=_diag_k1 +diag.steps=500
"""
from __future__ import annotations

import copy
import csv
import os
import sys
import time

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rswm import compat, objectives  # noqa: E402

compat.setup_upstream()


def _optims(trainer, model):
    """fresh optimisers for `model` with the trainer's learning rates (mirrors Trainer.init_optimizers)."""
    import itertools

    cfg = trainer.cfg.training
    opt = [torch.optim.AdamW(model.predictor.parameters(), lr=cfg.predictor_lr),
           torch.optim.AdamW(itertools.chain(model.action_encoder.parameters(), model.proprio_encoder.parameters()), lr=cfg.action_encoder_lr)]
    if model.decoder is not None:
        opt.append(torch.optim.Adam(model.decoder.parameters(), lr=cfg.decoder_lr))
    return opt


@hydra.main(config_path="../../configs", config_name="train", version_base="1.2")
def main(cfg: DictConfig) -> None:
    from rswm.train import _trainer_cls

    steps = int(cfg.diag.steps)
    assert cfg.objective.name == "t1_unroll" and int(cfg.objective.K) == 1, "run with objective=t1_unroll objective.K=1"
    trainer = _trainer_cls()(cfg)  # builds datasets (windows of num_hist + 1 frames since K = 1), model A, optimisers
    model_a = trainer.model
    model_b = copy.deepcopy(model_a)
    opt_a, opt_b = _optims(trainer, model_a), _optims(trainer, model_b)
    cfg_t0 = OmegaConf.create({"objective": {"name": "t0_onestep"}})
    cfg_k1 = cfg
    out = os.path.join(os.getcwd(), "unroll_k1_vs_t0.csv")
    rows = []
    t0 = time.time()
    for i, (obs, act, _) in enumerate(trainer.dataloaders["train"]):
        if i >= steps:
            break
        model_a.train(); model_b.train()
        # A: t0_onestep forward/backward/step; then the upstream forward on the *pre-step* parameters is not possible
        # any more, so evaluate upstream first (no_grad, same seed -> same dropout masks as A's forward).
        with torch.no_grad():
            torch.manual_seed(10_000 + i); _, _, _, loss_up, cu = model_a(obs, act)
        torch.manual_seed(10_000 + i); loss_a, ca = objectives.compute_loss(model_a, obs, act, cfg_t0)
        for o in opt_a: o.zero_grad()
        loss_a.backward()
        for o in opt_a: o.step()
        la_, za_, dp_ = loss_a.item(), ca["z_loss"].item(), ca["decoder_loss_pred"].item(); del loss_a, ca
        # B: t1_unroll K = 1 on its own copy (graph of A already freed)
        torch.manual_seed(10_000 + i); loss_b, cb = objectives.compute_loss(model_b, obs, act, cfg_k1)
        for o in opt_b: o.zero_grad()
        loss_b.backward()
        for o in opt_b: o.step()
        lb_, zb_ = loss_b.item(), cb["z_loss"].item(); del loss_b, cb
        rows.append((i, la_, lb_, loss_up.item(), za_, zb_, cu["z_loss"].item(), dp_))
        if i % 50 == 0 or i == steps - 1:
            print(f"step {i}: t0 {la_:.6f}  k1 {lb_:.6f}  upstream {loss_up.item():.6f}  ({time.time() - t0:.0f} s)", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "loss_t0", "loss_k1", "loss_upstream", "z_loss_t0", "z_loss_k1", "z_loss_upstream", "decoder_loss_pred_t0"]); w.writerows(rows)
    la = torch.tensor([r[1] for r in rows]); lb = torch.tensor([r[2] for r in rows]); lu = torch.tensor([r[3] for r in rows])
    print(f"wrote {out}")
    za = torch.tensor([r[4] for r in rows]); zb = torch.tensor([r[5] for r in rows]); zu = torch.tensor([r[6] for r in rows]); dp = torch.tensor([r[7] for r in rows])
    print(f"total loss: max |t0 - k1| = {(la - lb).abs().max():.3e} (rel {((la - lb).abs() / la.abs()).max():.3e})")
    print(f"z_loss:     max |t0 - k1| = {(za - zb).abs().max():.3e};  max |t0 - upstream| = {(za - zu).abs().max():.3e}")
    print(f"upstream total = rswm total - decoder_loss_pred (patches.md #9): max |(t0 - dec_pred) - upstream| = {(la - dp - lu).abs().max():.3e}")
    # parameter drift between the two trained copies
    d = max((pa - pb).abs().max().item() for pa, pb in zip(model_a.predictor.parameters(), model_b.predictor.parameters()))
    print(f"max |param_A - param_B| in the predictor after {len(rows)} steps = {d:.3e}")


if __name__ == "__main__":
    main()
