"""Hydra search-path plugin: make dino_wm's config groups (env/, encoder/, predictor/, ...)
visible to our configs without copying them.

Hydra auto-discovers any package under the `hydra_plugins` namespace. The upstream
conf dir is appended *after* our own configs/ dir, so a file with the same group/name in
configs/ always wins.
"""
from pathlib import Path

from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin

UPSTREAM_CONF = Path(__file__).resolve().parents[2] / "third_party" / "dino_wm" / "conf"


class RswmSearchPathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        search_path.append(provider="rswm-dino-wm", path=f"file://{UPSTREAM_CONF}")
