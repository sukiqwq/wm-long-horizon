"""Training entry point.  Always run as a module from the repo root:

    python -m rswm.train experiment=smoke_test
    python -m rswm.train env=pusht objective=t0_onestep experiment=pusht_budget training.seed=0
    python -m rswm.train env=pusht objective=t2_consistency experiment=pusht_budget training.seed=0

`RswmTrainer` subclasses dino_wm's Trainer. E0+T0 (objective=t0_onestep, frozen encoder) runs the unmodified
upstream loop; T1/T2/T3 (and T0 on a trainable encoder, E2) replace the per-batch loss by
rswm.objectives.compute_loss and feed the trainer windows of num_hist + K frames. Everything else (datasets, model, optimisers, checkpoints, wandb,
open-loop rollout validation) is upstream's. Deviations are listed in notes/dino_wm_patches.md.
"""
import hashlib
import json
import os
import random
import time

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from tqdm import tqdm

from rswm import compat, objectives

compat.setup_upstream()


def _trainer_cls():
    from train import Trainer, log  # dino_wm/train.py (on sys.path via compat.setup_upstream)

    class RswmTrainer(Trainer):
        def __init__(self, cfg):
            tr = cfg.training
            self.max_steps = int(tr.get("max_steps") or 0)                       # step-budget training (patches.md #10)
            self.save_at_steps = sorted(int(x) for x in (tr.get("save_at_steps") or []))
            # patches.md #10: with a step budget EVERY objective (E0+T0 included) runs the rswm loop, so that E0 and E2 share
            # one loop, one loss definition and one batch sequence.
            self.upstream_objective = objectives.is_upstream(cfg) and not self.max_steps
            self.global_step = 0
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
            log.info(f"objective: {cfg.objective.name} (training window = {cfg.num_hist} + {k_pred} frames)"
                     + (f"; step budget {self.max_steps}, checkpoints at {self.save_at_steps}, loop = rswm" if self.max_steps else ""))
            if tr.get("data_seed") is not None:
                self._reseed_slices(int(tr.data_seed))
            self._restore_optimizers()
            if self.max_steps and self.cfg.has_predictor and "action_encoder_optimizer" not in self._keys_to_save:
                self._keys_to_save.append("action_encoder_optimizer")  # upstream never saves it; needed for a faithful resume

        # ---- resume from a step checkpoint (patches.md #10) ------------------------------------------------
        def load_ckpt(self, filename="model_latest.pth"):
            """upstream loads every saved object into self.__dict__ and then re-creates the optimizers (fresh Adam moments);
            keep the saved optimizers aside so that _restore_optimizers can copy their state into the new ones."""
            ckpt = torch.load(filename, weights_only=False)
            self._saved_optimizers = {k: v for k, v in ckpt.items() if k.endswith("_optimizer")}
            # upstream init_models re-instantiates action_encoder / proprio_encoder unconditionally after this load (their
            # saved weights would be lost on resume); keep them and copy the weights into the fresh modules afterwards
            self._saved_small = {k: ckpt[k] for k in ("action_encoder", "proprio_encoder") if k in ckpt}
            for k, v in ckpt.items():
                self.__dict__[k] = v
            self.global_step = int(ckpt.get("global_step", 0))
            self._saved_rng = ckpt.get("rng")  # RNG states captured at the save (restored right before the first resumed step)
            log.info(f"resume: loaded {filename} (epoch {ckpt.get('epoch')}, global_step {self.global_step}"
                     + ("; RNG states present" if self._saved_rng else "; no RNG states in this checkpoint") + ")")

        def _restore_optimizers(self):
            for k, m_saved in (getattr(self, "_saved_small", None) or {}).items():
                m = getattr(self, k, None)
                if m is not None and m is not m_saved:
                    m.load_state_dict(m_saved.state_dict())
                    log.info(f"resume: weights of {k} restored into the re-instantiated module")
            self._saved_small = {}
            saved = getattr(self, "_saved_optimizers", None) or {}
            for k, opt_saved in saved.items():
                opt = getattr(self, k, None)
                if opt is None or opt_saved is None:
                    continue
                try:
                    target = opt.optimizer if hasattr(opt, "optimizer") else opt  # AcceleratedOptimizer wrapper
                    target.load_state_dict(opt_saved.state_dict())
                    log.info(f"resume: optimizer state restored for {k}")
                except Exception as e:  # noqa: BLE001
                    log.warning(f"resume: could not restore {k}: {e}")
            self._saved_optimizers = {}

        # ---- deterministic batch order, independent of model initialisation (patches.md #10) -------------
        def _reseed_slices(self, data_seed: int):
            """dino_wm permutes the training slices with numpy's GLOBAL RNG at dataset construction (TrajSlicerDataset) and the
            DataLoader iterates them in that order (shuffle=False). Re-permute from a canonical (sorted) order with a dedicated
            generator so that the batch sequence depends only on data_seed and the dataset, never on anything that touched the
            global RNGs (encoder / model construction differs between E0 and E2)."""
            ds = self.datasets["train"]
            canon = np.array(sorted(map(tuple, np.asarray(ds.slices).tolist())), dtype=np.int64)
            perm = canon[np.random.default_rng(data_seed).permutation(len(canon))]
            self.slice_order_hash = hashlib.sha1(perm.tobytes()).hexdigest()[:16]
            skip = int(self.global_step) * int(self.cfg.gpu_batch_size)  # resume: continue at the same position of the same permutation
            ds.slices = perm[skip:]
            log.info(f"train slices re-permuted with data_seed={data_seed}: {len(canon)} slices, order sha1 {self.slice_order_hash}"
                     + (f"; resuming at global_step {self.global_step} -> skipping the first {skip} slices" if skip else ""))

        def _module_hash(self, name: str) -> str:
            m = getattr(self, name, None)
            if m is None:
                return ""
            m = self.accelerator.unwrap_model(m) if hasattr(m, "module") else m
            h = hashlib.sha1()
            for k, v in m.state_dict().items():
                h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
            return h.hexdigest()[:16]

        def save_ckpt(self):
            """Upstream's epoch-end save, but with the optimizers unwrapped (see _save_step_ckpt): after a step-budget break the
            prepared DataLoader is still registered in accelerate's GradientState and the wrapped optimizer cannot be pickled."""
            if not self.max_steps:
                return super().save_ckpt()
            self._save_step_ckpt(names=("model_latest.pth", f"model_{self.epoch}.pth"))
            ckpt_path = os.path.join(os.getcwd(), f"checkpoints/model_{self.epoch}.pth") if self.accelerator.is_main_process else None
            return ckpt_path, self.cfg["saved_folder"].split("outputs/")[-1], self.epoch

        def _save_step_ckpt(self, names=None):
            """checkpoints/model_step{N}.pth (+ model_latest.pth), same payload as upstream save_ckpt plus global_step."""
            self.accelerator.wait_for_everyone()
            if not self.accelerator.is_main_process:
                return
            names = names or ("model_latest.pth", f"model_step{self.global_step}.pth")
            os.makedirs("checkpoints", exist_ok=True)
            from accelerate.optimizer import AcceleratedOptimizer
            ckpt = {}
            for k in self._keys_to_save:
                v = self.__dict__[k]
                if isinstance(v, AcceleratedOptimizer):
                    # mid-epoch the wrapper's GradientState references the live DataLoader iterator (worker weakrefs) and cannot be
                    # pickled; the plain optimizer is what a resume / eval needs anyway (upstream re-creates optimizers on load)
                    v = v.optimizer
                ckpt[k] = self.accelerator.unwrap_model(v) if hasattr(v, "module") else v
            ckpt["global_step"] = self.global_step
            ckpt["rng"] = self._rng_states()  # dropout masks / T3 noise continue bitwise-identically after a resume
            for nm in names:  # atomic: a crash during the save must not leave a truncated model_latest.pth (resume would fail)
                torch.save(ckpt, f"checkpoints/{nm}.tmp")
                os.replace(f"checkpoints/{nm}.tmp", f"checkpoints/{nm}")
            log.info(f"Saved checkpoint at step {self.global_step}: {os.getcwd()}/checkpoints/{names[-1]}")

        @staticmethod
        def _rng_states():
            return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "numpy": np.random.get_state(), "python": random.getstate()}

        def _restore_rng(self):
            st = getattr(self, "_saved_rng", None)
            self._saved_rng = None
            if not st:
                return
            torch.set_rng_state(st["torch"])
            if torch.cuda.is_available() and st.get("cuda"):
                if len(st["cuda"]) != torch.cuda.device_count():
                    log.warning(f"resume: {len(st['cuda'])} saved CUDA RNG states but {torch.cuda.device_count()} visible devices; restoring the first")
                    torch.cuda.set_rng_state(st["cuda"][0])
                else:
                    torch.cuda.set_rng_state_all(st["cuda"])
            np.random.set_state(st["numpy"]); random.setstate(st["python"])
            log.info(f"resume: RNG states (torch / cuda / numpy / python) restored to those saved at step {self.global_step}")

        @torch.no_grad()
        def _ckpt_monitor(self):
            """Quick valid-split monitor at every step checkpoint (rswm/eval/monitor.py: action sensitivity, probe position
            error, between-frame latent variance, E2 relative residual) -> log + checkpoints/monitor_step{N}.json."""
            if not self.accelerator.is_main_process:
                return
            from rswm.eval.monitor import format_monitor, monitor_validation
            mon = self.cfg.get("monitor") or {}
            probe = mon.get("probe")
            if probe and not os.path.exists(str(probe)):
                probe = None
            os.makedirs("checkpoints", exist_ok=True)  # the monitor now runs before the first save of the run
            self.model.eval()
            m = monitor_validation(self.model, self.val_traj_dset, int(self.cfg.num_hist), int(self.cfg.frameskip),
                                   int(mon.get("horizon", 10)), int(mon.get("n_traj", 20)), probe, str(self.device), int(mon.get("batch_size", 10)))
            m["global_step"] = self.global_step
            log.info(f"step {self.global_step} monitor (valid) " + format_monitor(m))
            with open(f"checkpoints/monitor_step{self.global_step}.json", "w") as f:
                json.dump(m, f, indent=1)
            self.model.train()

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
            tr = self.cfg.training
            dump_n, bs = int(tr.get("dump_batch_hashes") or 0), int(self.cfg.gpu_batch_size)
            log_every = int(tr.get("log_every_steps") or 100)
            hashes = {"init": {k: self._module_hash(k) for k in ("predictor", "decoder", "action_encoder", "proprio_encoder", "encoder")},
                      "slice_order_sha1": getattr(self, "slice_order_hash", ""), "batches": []}
            t0 = time.time(); t_last = t0; step_last = self.global_step
            for i, data in enumerate(tqdm(self.dataloaders["train"], desc=f"Epoch {self.epoch} Train")):
                if i == 0:
                    self._restore_rng()
                obs, act, state = data
                if dump_n and len(hashes["batches"]) < dump_n and self.accelerator.is_main_process:
                    sl = np.asarray(self.datasets["train"].slices[i * bs : (i + 1) * bs])
                    hashes["batches"].append({"step": self.global_step, "slices_sha1": hashlib.sha1(sl.tobytes()).hexdigest()[:16],
                                              "state_sha1": hashlib.sha1(state.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16],
                                              "first_slices": sl[:3].tolist()})
                    if len(hashes["batches"]) == dump_n:
                        with open(f"batch_hashes_from{hashes['batches'][0]['step']}.json", "w") as f:
                            json.dump(hashes, f, indent=1)
                        log.info(f"batch hashes written ({dump_n} batches from step {hashes['batches'][0]['step']})")
                self.model.train()
                t_epoch = (self.epoch - 1) + i / n_batches  # continuous training time for scheduled objectives (T2-v2)
                loss, comps = objectives.compute_loss(self.model, obs, act, self.cfg, train=True, t_epoch=t_epoch)
                self._step_optimizers(loss)
                self._log_components(loss, comps, "train")
                self.global_step += 1
                if self.global_step % log_every == 0 and self.accelerator.is_main_process:
                    now = time.time(); sit = (now - t_last) / max(self.global_step - step_last, 1); t_last, step_last = now, self.global_step
                    total = self.max_steps or n_batches
                    mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                    log.info(f"step {self.global_step}/{total}  loss {loss.item():.4f}  {sit:.3f} s/it  elapsed {(now - t0) / 3600:.2f} h  "
                             f"ETA {(total - self.global_step) * sit / 3600:.2f} h  peak GPU {mem:.1f} GiB")
                if self.global_step in self.save_at_steps:
                    self._ckpt_monitor()   # before the save: the checkpoint's RNG states must be the ones the next step uses
                    self._save_step_ckpt()
                if self.max_steps and self.global_step >= self.max_steps:
                    log.info(f"step budget {self.max_steps} reached after {(time.time() - t0) / 3600:.2f} h; ending the epoch")
                    break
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
