"""Training entry point.  Always run as a module from the repo root:

    python -m rswm.train experiment=smoke_test
    python -m rswm.train env=pusht objective=t0_onestep training.seed=0

Phase 0: this is a thin wrapper around dino_wm's Trainer so that the unmodified upstream
training loop runs with our configs/ and output layout. Phase 2 swaps in rswm's own Trainer
subclass (multi-step unroll / consistency / perturbation objectives).
"""
import hydra
import torch
from omegaconf import DictConfig

from rswm import compat

compat.setup_upstream()


def _trainer_cls():
    from train import Trainer  # dino_wm/train.py (on sys.path via compat.setup_upstream)

    class RswmTrainer(Trainer):
        """Upstream Trainer with one behavioural fix (notes/dino_wm_patches.md #6): the validation
        loop runs `self.model(obs, act)` without `torch.no_grad()`, so at batch 32 the autograd
        graph of the VQ-VAE decoder pushes a 48 GB A6000 into OOM after the training epoch.
        Nothing in `val` back-propagates, so disabling grad is numerically a no-op."""

        @torch.no_grad()
        def val(self):
            return super().val()

    return RswmTrainer


@hydra.main(config_path="../configs", config_name="train", version_base="1.2")
def main(cfg: DictConfig) -> None:
    _trainer_cls()(cfg).run()


if __name__ == "__main__":
    if __package__ in (None, ""):
        raise SystemExit("Run as `python -m rswm.train ...` from the repo root (not `python rswm/train.py`).")
    main()
