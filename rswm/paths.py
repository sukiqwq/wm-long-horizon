"""Machine-specific paths. Nothing in the repo hard-codes a data or output location:
everything goes through RSWM_DATA_DIR / RSWM_OUTPUT_DIR (see .env.example)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = REPO_ROOT / "third_party" / "dino_wm"


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines, # comments). Shell env vars win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = os.path.expandvars(value)


def data_dir() -> Path:
    return Path(os.environ.get("RSWM_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()


def output_dir() -> Path:
    return Path(os.environ.get("RSWM_OUTPUT_DIR", REPO_ROOT / "outputs")).expanduser().resolve()


def export_env_defaults() -> None:
    """Populate the env vars that configs interpolate (ours and dino_wm's `DATASET_DIR`)."""
    load_dotenv()
    os.environ.setdefault("RSWM_DATA_DIR", str(data_dir()))
    os.environ.setdefault("RSWM_OUTPUT_DIR", str(output_dir()))
    os.environ.setdefault("DATASET_DIR", os.environ["RSWM_DATA_DIR"])  # used by dino_wm conf/env/*.yaml
    os.environ.setdefault("WANDB_PROJECT", "rswm")
