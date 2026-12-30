"""Configuration loading: YAML file + command-line overrides (section.key=value)."""
from __future__ import annotations

import copy
import os
from dataclasses import fields

import yaml

from .kalman_fusion import FusionConfig
from .stereo_vo import VOConfig

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")


def _parse_value(v: str):
    lv = v.lower()
    if lv in ("true", "false"):
        return lv == "true"
    if lv in ("null", "none"):
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def load_config(path: str = None, overrides=None) -> dict:
    with open(path or DEFAULT_CONFIG, "r") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = copy.deepcopy(cfg)
    for kv in overrides or []:
        key, val = kv.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def _fill(dc_cls, section: dict):
    names = {f.name for f in fields(dc_cls)}
    unknown = set(section or {}) - names
    if unknown:
        raise KeyError(f"unknown {dc_cls.__name__} keys: {sorted(unknown)}")
    return dc_cls(**(section or {}))


def vo_config(cfg: dict) -> VOConfig:
    return _fill(VOConfig, cfg.get("vo"))


def fusion_config(cfg: dict) -> FusionConfig:
    return _fill(FusionConfig, cfg.get("fusion"))
