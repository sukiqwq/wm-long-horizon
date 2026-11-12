"""Training entry point.  Always run as a module from the repo root:

    python -m rswm.train experiment=smoke_test
    python -m rswm.train env=pusht objective=t0_onestep experiment=pusht_budget training.seed=0
    python -m rswm.train env=pusht objective=t2_consistency experiment=pusht_budget training.seed=0

`RswmTrainer` subclasses dino_wm's Trainer. E0+T0 (objective=t0_onestep, frozen encoder) runs the unmodified
upstream loop; T1/T2/T3 (and T0 on a trainable encoder, E2) replace the per-batch loss by
rswm.objectives.compute_loss and feed the trainer windows of num_hist + K frames. Everything else (datasets, model, optimisers, checkpoints, wandb,
open-loop rollout validation) is upstream's. Deviations are listed in notes/dino_wm_patches.md.
"""
import os

import hydra
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from tqdm import tqdm

from rswm import compat, objectives

compat.setup_upstream()


def _trainer_cls():
    from train import Trainer, log  # dino_wm/train.py (on sys.path via compat.setup_upstream)

    class RswmTrainer(Trainer):
        def __init__(self, cfg):
            self.upstream_objective = objectives.is_upstream(cfg)
            k_pred = objectives.window_pred_frames(cfg)
            # dino_wm sizes a training slice as num_hist + num_pred frames; unroll objectives need num_hist + K.
            # cfg.model.num_pred interpolates ${num_pred}, so swap it only while upstream builds datasets + model.
            with open_dict(cfg):
                cfg.num_pred = k_pred
            super().__init__(cfg)
            with open_dict(cfg):
                cfg.num_pred = 1
            self.model.num_pred = 1  # the model itself stays a one-step predictor (plan.py / eval semantics)
            if self.accelerator.is_main_process:
                with open(os.path.join(os.getcwd(), "hydra.yaml"), "w") as f:  # re-write with num_pred = 1
                    f.write(OmegaConf.to_yaml(cfg, resolve=True))
            log.info(f"objective: {cfg.objective.name} (training window = {cfg.num_hist} + {k_pred} frames)")

        # ---- T0: upstream training loop; validation under no_grad (patches.md #6) ----------------------
        def train(self):
            if self.upstream_objective:
                return super().train()
            return self._train_objective()

        @torch.no_grad()
        def val(self):
            if self.upstream_objective:
                return super().val()
            return self._val_objective()

        # ---- T1 / T2 / T3 ---------------------------------------------------------------------------
        def _step_optimizers(self, loss):
            self.encoder_optimizer.zero_grad()
            if self.cfg.has_decoder:
                self.decoder_optimizer.zero_grad()
            if self.cfg.has_predictor:
                self.predictor_optimizer.zero_grad()
                self.action_encoder_optimizer.zero_grad()
            self.accelerator.backward(loss)
            if self.model.train_encoder:
                self.encoder_optimizer.step()
            if self.cfg.has_decoder and self.model.train_decoder:
                self.decoder_optimizer.step()
            if self.cfg.has_predictor and self.model.train_predictor:
                self.predictor_optimizer.step()
                self.action_encoder_optimizer.step()

        def _log_components(self, loss, components, phase):
            loss = self.accelerator.gather_for_metrics(loss).mean()
            components = self.accelerator.gather_for_metrics(components)
            self.logs_update({f"{phase}_{k}": [v.mean().item()] for k, v in components.items()})

        def _train_objective(self):
            n_batches = max(len(self.dataloaders["train"]), 1)
            for i, data in enumerate(tqdm(self.dataloaders["train"], desc=f"Epoch {self.epoch} Train")):
                obs, act, _ = data
                self.model.train()
                t_epoch = (self.epoch - 1) + i / n_batches  # continuous training time for scheduled objectives (T2-v2)
                loss, comps = objectives.compute_loss(self.model, obs, act, self.cfg, train=True, t_epoch=t_epoch)
                self._step_optimizers(loss)
                self._log_components(loss, comps, "train")
            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_allocated() / 2**30
                log.info(f"Epoch {self.epoch} peak GPU memory (allocated): {peak:.1f} GiB")
                self.logs_update({"train_peak_gpu_gib": [peak]})

        def _val_objective(self):
            self.model.eval()
            if len(self.train_traj_dset) > 0 and self.cfg.has_predictor:  # upstream's latent rollout check
                for dset, mode in [(self.train_traj_dset, "train"), (self.val_traj_dset, "val")]:
                    logs = self.openloop_rollout(dset, mode=mode)
                    self.logs_update({f"{mode}_{k}": [v] for k, v in logs.items()})
            self.accelerator.wait_for_everyone()
            for data in tqdm(self.dataloaders["valid"], desc=f"Epoch {self.epoch} Valid"):
                obs, act, _ = data
                loss, comps = objectives.compute_loss(self.model, obs, act, self.cfg, train=False, t_epoch=float(self.epoch))
                self._log_components(loss, comps, "val")
            self._monitor_epoch()

        # ---- per-epoch collapse monitor (objective.monitor or top-level monitor; T2-v2, E2) -------------
        def _monitor_epoch(self):
            mon = self.cfg.objective.get("monitor") or self.cfg.get("monitor")
            if not mon or not mon.get("every_epoch", False) or not self.accelerator.is_main_process:
                return
            from rswm.eval.monitor import format_monitor, monitor_validation

            probe = mon.get("probe")
            if probe and not os.path.exists(str(probe)):
                log.warning(f"monitor: probe {probe} not found; state error skipped")
                probe = None
            m = monitor_validation(self.model, self.val_traj_dset, int(self.cfg.num_hist), int(self.cfg.frameskip),
                                   int(mon.get("horizon", 10)), int(mon.get("n_traj", 20)), probe, str(self.device),
                                   int(mon.get("batch_size", 10)))
            log.info(f"Epoch {self.epoch} monitor (valid) " + format_monitor(m))
            self.logs_update({f"mon_{k}": [v] for k, v in m.items() if k not in ("n_traj", "horizon")})

        def logs_flash(self, step):
            keys = []
            if self.cfg.objective.name in objectives.CONSISTENCY_OBJECTIVES:  # unroll and consistency terms, separately
                keys += ["train_unroll_loss", "train_consistency_loss", "train_consistency_lambda", "val_unroll_loss", "val_consistency_loss"]
            keys += ["train_residual_penalty", "train_rel_residual", "val_rel_residual"]  # E2 only
            parts = []
            for k in keys:
                if k in self.epoch_log:
                    count, total = self.epoch_log[k]
                    parts.append(f"{k}={total / count:.4f}")
            if parts:
                log.info(f"Epoch {self.epoch} components: " + "  ".join(parts))
            return super().logs_flash(step)

    return RswmTrainer


@hydra.main(config_path="../configs", config_name="train", version_base="1.2")
def main(cfg: DictConfig) -> None:
    _trainer_cls()(cfg).run()


if __name__ == "__main__":
    if __package__ in (None, ""):
        raise SystemExit("Run as `python -m rswm.train ...` from the repo root (not `python rswm/train.py`).")
    main()
