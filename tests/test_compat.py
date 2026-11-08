"""Cheap checks that the dino_wm glue works (no GPU, no data needed). Run: pytest -q tests/test_compat.py"""
from rswm import compat, paths


def test_upstream_pinned_and_present():
    assert (paths.UPSTREAM_ROOT / "train.py").exists(), "run: git submodule update --init"


def test_upstream_modules_importable():
    compat.setup_upstream()
    import models.visual_world_model  # noqa: F401
    import datasets.traj_dset  # noqa: F401
    import planning.cem  # noqa: F401
    import train as upstream_train  # must resolve to dino_wm/train.py, not rswm/train.py

    assert upstream_train.__file__.startswith(str(paths.UPSTREAM_ROOT))


def test_gym_envs_register_without_mujoco():
    compat.setup_upstream()
    import gym
    import env  # noqa: F401  (dino_wm's registry; needs the mujoco/d4rl stubs when they are absent)

    for name in ("pusht", "point_maze", "wall"):
        assert name in gym.envs.registry.env_specs


def test_hydra_sees_upstream_config_groups(tmp_path, monkeypatch):
    monkeypatch.setenv("RSWM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RSWM_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("DATASET_DIR", raising=False)
    compat.setup_upstream()
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(paths.REPO_ROOT / "configs"), version_base="1.2"):
        cfg = compose(config_name="train", overrides=["experiment=smoke_test"])
        cfg_cli = compose(config_name="train", overrides=["experiment=smoke_test", "env=pusht"])
    assert cfg.env.name == "point_maze"  # smoke_test selects PointMaze ...
    assert cfg_cli.env.name == "pusht"  # ... but an explicit CLI override still wins
    assert cfg.encoder_tag == "e0_dino" and cfg.objective.name == "t0_onestep"
    assert cfg.predictor._target_ == "models.vit.ViTPredictor"  # resolved from third_party/dino_wm/conf
    assert cfg.env.dataset.data_path.startswith(str(tmp_path / "data"))
    assert cfg.training.epochs == 1 and cfg.env.dataset.n_rollout == 40


def test_torch_load_compat_env():
    import os

    compat.setup_upstream()
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
