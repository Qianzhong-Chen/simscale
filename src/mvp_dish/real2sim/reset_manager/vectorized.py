"""Batch reset generation and packing for independent environment slots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import (DEFAULT_BACKGROUND_REGISTRY, DEFAULT_CATALOG,
                   ResetPlacementError, generate_reset,
                   resample_reset, verify_reset_scene)

STATUS_CODE = {"pass": 1, "fail": 0, "unknown": -1, "error": -2}


@dataclass
class ResetBatchResult:
    """Successful scenes and failures keyed by stable integer environment ID."""

    scenes: dict[int, dict]
    unplaced: dict[int, dict]
    errors: dict[int, str]


@dataclass
class VerificationBatchResult:
    """Per-environment decisions plus dense status codes in ``env_ids`` order."""

    env_ids: tuple[int, ...]
    results: dict[int, dict]
    status_codes: np.ndarray


@dataclass
class ResetBuffers:
    """Dense world poses with a mask for each environment's active objects."""

    env_ids: tuple[int, ...]
    bin_positions_w_m: np.ndarray  # (N, 3)
    bin_yaw_rad: np.ndarray  # (N,)
    bin_asset_ids: tuple[str, ...]
    bin_usds: tuple[str, ...]
    object_positions_w_m: np.ndarray  # (N, max_objects, 3); NaN when masked
    object_yaw_rad: np.ndarray  # (N, max_objects); NaN when masked
    object_mask: np.ndarray  # (N, max_objects)
    object_instance_ids: tuple[tuple[str | None, ...], ...]
    object_asset_ids: tuple[tuple[str | None, ...], ...]
    object_usds: tuple[tuple[str | None, ...], ...]
    object_mass_kg: np.ndarray  # (N, max_objects); NaN when masked
    object_static_friction: np.ndarray  # (N, max_objects)
    object_dynamic_friction: np.ndarray  # (N, max_objects)
    background_usds: tuple[str | None, ...]
    background_episode_ids: tuple[str | None, ...]


def _per_env(value, num_envs: int, name: str) -> list:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, Path)):
        if len(value) != num_envs:
            raise ValueError(f"{name} must have {num_envs} values")
        return list(value)
    return [value] * num_envs


def generate_reset_batch(num_envs: int, *, number_of_objects: int | Sequence[int] = 3,
                         varying_object_number: bool | Sequence[bool] = True,
                         object_type: str | None | Sequence[str | None] = None,
                         base_seed: int = 42, seeds: Sequence[int] | None = None,
                         randomize_background: bool | Sequence[bool] = True,
                         background_episode: str | None | Sequence[str | None] = None,
                         object_mass_scale: float | Sequence[float] = 1.0,
                         object_static_friction_scale: float | Sequence[float] = 1.0,
                         object_dynamic_friction_scale: float | Sequence[float] = 1.0,
                         catalog_path: Path = DEFAULT_CATALOG,
                         background_registry_path: Path = DEFAULT_BACKGROUND_REGISTRY,
                         max_layout_attempts: int = 100) -> ResetBatchResult:
    """Generate independent deterministic slots; default seed is base + env ID.

    Scalar request fields broadcast across slots. Sequences specify per-slot
    values. One slot's placement failure does not redraw another slot's assets.
    """
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    counts = _per_env(number_of_objects, num_envs, "number_of_objects")
    varying = _per_env(varying_object_number, num_envs, "varying_object_number")
    types = _per_env(object_type, num_envs, "object_type")
    backgrounds_on = _per_env(randomize_background, num_envs, "randomize_background")
    background_ids = _per_env(background_episode, num_envs, "background_episode")
    mass_scales = _per_env(object_mass_scale, num_envs, "object_mass_scale")
    static_scales = _per_env(object_static_friction_scale, num_envs, "object_static_friction_scale")
    dynamic_scales = _per_env(object_dynamic_friction_scale, num_envs, "object_dynamic_friction_scale")
    seed_values = ([base_seed + env_id for env_id in range(num_envs)]
                   if seeds is None else _per_env(seeds, num_envs, "seeds"))
    scenes, unplaced, errors = {}, {}, {}
    for env_id in range(num_envs):
        try:
            scenes[env_id] = generate_reset(
                number_of_objects=counts[env_id], object_type=types[env_id],
                seed=seed_values[env_id], catalog_path=catalog_path,
                max_layout_attempts=max_layout_attempts,
                randomize_background=backgrounds_on[env_id],
                background_episode=background_ids[env_id],
                background_registry_path=background_registry_path,
                object_mass_scale=mass_scales[env_id],
                object_static_friction_scale=static_scales[env_id],
                object_dynamic_friction_scale=dynamic_scales[env_id],
                varying_object_number=varying[env_id])
        except ResetPlacementError as exc:
            unplaced[env_id] = exc.selection_scene
        except (ValueError, OSError, KeyError) as exc:
            errors[env_id] = str(exc)
    return ResetBatchResult(scenes, unplaced, errors)


def resample_reset_batch(batch: ResetBatchResult, failed_env_ids: Sequence[int],
                         *, max_layout_attempts: int = 100) -> ResetBatchResult:
    """Retry only named slots, retaining each slot's assets and background."""
    scenes, unplaced, errors = dict(batch.scenes), dict(batch.unplaced), dict(batch.errors)
    for env_id in failed_env_ids:
        if env_id in errors:
            raise ValueError(f"environment {env_id} has a request error, not a placement failure")
        source = scenes.get(env_id, unplaced.get(env_id))
        if source is None:
            raise KeyError(f"unknown environment {env_id}")
        try:
            scenes[env_id] = resample_reset(source, max_layout_attempts)
            unplaced.pop(env_id, None)
        except ResetPlacementError as exc:
            scenes.pop(env_id, None)
            unplaced[env_id] = exc.selection_scene
    return ResetBatchResult(scenes, unplaced, errors)


def pack_reset_batch(scenes: Mapping[int, dict], *,
                     env_origins_m: Mapping[int, Sequence[float]] | None = None) -> ResetBuffers:
    """Pack accepted station-local poses into world arrays for a vector scene.

    ``env_origins_m`` is added to every bin/object position. Asset USDs remain
    per-slot because different slots may use different meshes and backgrounds.
    """
    if not scenes:
        raise ValueError("no reset scenes to pack")
    env_ids = tuple(sorted(scenes))
    max_objects = max(len(scenes[env_id]["objects"]) for env_id in env_ids)
    n = len(env_ids)
    bins = np.empty((n, 3), dtype=np.float32)
    bin_yaw = np.empty(n, dtype=np.float32)
    objects = np.full((n, max_objects, 3), np.nan, dtype=np.float32)
    yaw = np.full((n, max_objects), np.nan, dtype=np.float32)
    mask = np.zeros((n, max_objects), dtype=bool)
    mass = np.full((n, max_objects), np.nan, dtype=np.float32)
    static = np.full((n, max_objects), np.nan, dtype=np.float32)
    dynamic = np.full((n, max_objects), np.nan, dtype=np.float32)
    bin_ids, bin_usds, obj_instance_ids, obj_ids, obj_usds, bg_usds, bg_ids = [], [], [], [], [], [], []
    for row, env_id in enumerate(env_ids):
        scene = scenes[env_id]
        origin = np.asarray((env_origins_m or {}).get(env_id, (0, 0, 0)), dtype=np.float32)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError(f"invalid origin for environment {env_id}")
        bins[row] = np.asarray(scene["bin"]["position_m"], dtype=np.float32) + origin
        bin_yaw[row] = scene["bin"]["yaw_rad"]
        bin_ids.append(scene["bin"]["asset_id"])
        bin_usds.append(scene["bin"]["usd"])
        ids = [None] * max_objects
        instances = [None] * max_objects
        usds = [None] * max_objects
        for col, entry in enumerate(scene["objects"]):
            objects[row, col] = np.asarray(entry["position_m"], dtype=np.float32) + origin
            yaw[row, col] = entry["yaw_rad"]
            mask[row, col] = True
            instances[col] = entry["instance_id"]
            ids[col], usds[col] = entry["asset_id"], entry["usd"]
            mass[row, col] = entry["physics"]["mass_kg"]
            static[row, col] = entry["physics"]["static_friction"]
            dynamic[row, col] = entry["physics"]["dynamic_friction"]
        obj_instance_ids.append(tuple(instances))
        obj_ids.append(tuple(ids))
        obj_usds.append(tuple(usds))
        bg = scene.get("background") or {}
        bg_usds.append(bg.get("usd"))
        bg_ids.append(bg.get("episode_id"))
    return ResetBuffers(env_ids, bins, bin_yaw, tuple(bin_ids), tuple(bin_usds),
                        objects, yaw, mask, tuple(obj_instance_ids),
                        tuple(obj_ids), tuple(obj_usds), mass, static, dynamic,
                        tuple(bg_usds), tuple(bg_ids))


def _verification_batch(results: dict[int, dict]) -> VerificationBatchResult:
    ids = tuple(sorted(results))
    codes = np.asarray([STATUS_CODE[results[i]["status"]] for i in ids], dtype=np.int8)
    return VerificationBatchResult(ids, results, codes)


def verify_reset_batch(scenes: Mapping[int, dict]) -> VerificationBatchResult:
    """Run the CPU reset precondition for each independent environment slot."""
    results = {}
    for env_id, scene in scenes.items():
        try:
            results[env_id] = verify_reset_scene(scene)
        except (ValueError, KeyError, TypeError) as exc:
            results[env_id] = {"status": "error", "reason": str(exc)}
    return _verification_batch(results)


