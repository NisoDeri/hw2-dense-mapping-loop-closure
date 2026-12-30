"""HW2 configuration sections -> dataclasses (same YAML file and --set overrides as HW1)."""
from __future__ import annotations

from dataclasses import dataclass, fields

from .dense_mapper import MapConfig
from .depth import DepthConfig
from .keyframes import KeyframeConfig
from .loop_closure import LoopConfig


@dataclass
class GraphConfig:
    # odometry factor noise: random-walk densities, sigma = density * sqrt(dt) per factor
    odo_sigma_rot_deg_per_sqrt_s: float = 0.25
    odo_sigma_trans_m_per_sqrt_s: float = 0.02
    # prior on the first pose (fixes the gauge: the world frame of HW1)
    prior_sigma_rot_deg: float = 0.001
    prior_sigma_trans_m: float = 0.0001
    # robust kernel on loop factors (Huber threshold on the Mahalanobis distance)
    loop_huber_k: float = 3.0
    # loops whose final Mahalanobis distance^2 exceeds this are switched off and the graph is
    # re-optimised (chi2, 6 dof, 99.9 % = 22.46)
    loop_reject_chi2: float = 22.46
    max_iterations: int = 100
    lambda_init: float = 1.0e-4


def _fill(dc_cls, section):
    names = {f.name for f in fields(dc_cls)}
    unknown = set(section or {}) - names
    if unknown:
        raise KeyError(f"unknown {dc_cls.__name__} keys: {sorted(unknown)}")
    return dc_cls(**(section or {}))


def keyframe_config(cfg):
    return _fill(KeyframeConfig, cfg.get("keyframes"))


def depth_config(cfg):
    return _fill(DepthConfig, cfg.get("depth"))


def map_config(cfg):
    return _fill(MapConfig, cfg.get("mapping"))


def loop_config(cfg):
    return _fill(LoopConfig, cfg.get("loops"))


def graph_config(cfg):
    return _fill(GraphConfig, cfg.get("graph"))
