from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load the default config, then an optional user config, then overrides.

    Relative paths inside the config are resolved against the repository root.
    """
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    tuned = ROOT / "configs" / "tuned.yaml"
    if path is None and tuned.exists():      # thresholds tuned on the RDD2022 validation split
        path = tuned
    if path and Path(path).resolve() != DEFAULT_CONFIG:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()))
    cfg = _merge(cfg, overrides or {})
    for section, key in [("detector", "weights"), ("surprise", "stats_path"),
                         ("memory", "db_path"), ("output", "dir"), ("decision", "bn_params")]:
        p = Path(cfg[section][key])
        if not p.is_absolute() and not (section == "detector" and p.suffix == ".pt" and len(p.parts) == 1):
            cfg[section][key] = str(ROOT / p)
    return cfg
