from __future__ import annotations

from sabg.config.base import ConfigModel


class RuntimeConfig(ConfigModel):
    device: str = "cuda"