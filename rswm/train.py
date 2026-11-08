"""Training entry point.  Always run as a module from the repo root:

    python -m rswm.train experiment=smoke_test
    python -m rswm.train env=pusht objective=t0_onestep training.seed=0

Phase 0: this is a thin wrapper around dino_wm's Trainer so that the unmodified upstream
training loop runs with our configs/ and output layout. Phase 2 swaps in rswm's own Trainer
subclass (multi-step unroll / consistency / perturbation objectives).
"""
import hydra
from omegaconf import DictConfig

from rswm import compat

compat.setup_upstream()


@hydra.main(config_path="../configs", config_name="train", version_base="1.2")
def main(cfg: DictConfig) -> None:
    from train import Trainer  # dino_wm/train.py (on sys.path via compat.setup_upstream)

    Trainer(cfg).run()


if __name__ == "__main__":
    if __package__ in (None, ""):
        raise SystemExit("Run as `python -m rswm.train ...` from the repo root (not `python rswm/train.py`).")
    main()
