"""Bring-Your-Own-Data (BYOD) dataset manager and schema-preserving co-trainer.

Preserves every uploaded file verbatim (schema, columns, units, structure) while
extracting float32 training arrays and learning lightweight input/output adapters
whenever a user dataset's dimensions differ from the active RL policy.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.config import DATASETS_DIR

DEFAULT_USER_DATASETS_DIR = DATASETS_DIR / "user_datasets"
DEFAULT_EXPORTS_DIR = DATASETS_DIR / "exports"

SUPPORTED_FORMATS = {"jsonl", "ndjson", "json", "csv", "parquet", "npz", "zip"}
TRAINING_MODES = {"bc_aux", "offline_rl_cql", "hybrid_bc_rl"}

_OBS_VECTOR_ALIASES = (
    "obs",
    "observation",
    "observation.state",
    "observations",
    "state",
    "states",
    "s",
)
_ACTION_VECTOR_ALIASES = (
    "action",
    "actions",
    "act",
    "cmd",
    "cmds",
    "command",
    "commands",
    "u",
    "control",
    "controls",
)
_REWARD_ALIASES = ("reward", "rewards", "rew", "r")
_NEXT_OBS_ALIASES = (
    "next_obs",
    "next_observation",
    "next_state",
    "observation.next_state",
    "obs_next",
    "next_observations",
)
_DONE_ALIASES = ("done", "dones", "terminated", "terminal", "is_done")
_EPISODE_ALIASES = (
    "episode",
    "episode_id",
    "episode_index",
    "ep",
    "traj_id",
    "trajectory_id",
)
_INDEX_LIKE_ALIASES = {
    "index",
    "idx",
    "step",
    "episode_step",
    "frame_index",
    "timestamp",
    "time",
    "t",
    "sim_time_s",
    "dt_s",
    "dt",
}

_STATE_SCALAR_EXACT = {
    "x", "y", "z", "px", "py", "pz", "vx", "vy", "vz", "ax", "ay", "az",
    "roll", "pitch", "yaw", "phi", "theta", "psi", "wx", "wy", "wz", "p", "q",
    "qw", "qx", "qy", "qz", "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
    "acc_x", "acc_y", "acc_z", "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "lat", "lon", "alt", "altitude", "speed", "heading", "battery", "soc",
    "voltage", "dist_goal", "dist_goal_m", "min_lidar_m", "lidar", "power_w",
}
_STATE_SCALAR_PREFIXES = (
    "obs_", "obs.", "observation_", "observation.", "state_", "pos_", "vel_",
    "acc_", "ang_vel_", "lidar_", "sensor_", "imu_", "gps_", "baro_", "speed_",
    "alt_",
)

_ACTION_SCALAR_EXACT = {
    "throttle", "thrust", "steer", "steering", "brake",
    "roll_cmd", "pitch_cmd", "yaw_cmd", "throttle_cmd", "thrust_cmd",
    "u0", "u1", "u2", "u3", "u4", "u5", "a0", "a1", "a2", "a3", "a4", "a5",
}
_ACTION_SCALAR_PREFIXES = (
    "action_", "action.", "act_", "cmd_", "command_", "ctrl_", "control_",
    "motor_", "rotor_", "wheel_", "torque_", "force_", "pwm_", "servo_",
    "thruster_",
)


def _safe_filename(name: str) -> str:
    clean = Path(name or "dataset.jsonl").name
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", clean)
    return clean or "dataset.jsonl"


def _safe_module_key(dataset_id: str) -> str:
    return "ds_" + re.sub(r"[^a-zA-Z0-9_]", "_", dataset_id)


def _to_json_compatible(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.floating,)):
        v = float(val)
        return v if np.isfinite(v) else None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, dict):
        return {str(k): _to_json_compatible(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_compatible(v) for v in val]
    if isinstance(val, float) and not np.isfinite(val):
        return None
    return val


def _maybe_parse_value(raw: Any) -> Any:
    """Parse CSV stringified numbers / JSON arrays while keeping native values intact."""
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if s == "":
        return None
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except Exception:
            return raw
    try:
        if any(c in s for c in (".", "e", "E")):
            v = float(s)
            return v if np.isfinite(v) else None
        return int(s)
    except ValueError:
        return raw


def _parse_numeric_vector(val: Any) -> Optional[np.ndarray]:
    if val is None or isinstance(val, bool):
        return None
    parsed = _maybe_parse_value(val) if isinstance(val, str) else val
    if isinstance(parsed, (list, tuple, np.ndarray)):
        if len(parsed) == 0:
            return None
        try:
            arr = np.asarray(parsed, dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if arr.ndim == 0:
            return arr.reshape(1)
        if arr.ndim == 1:
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    return None


def _parse_numeric_scalar(val: Any) -> Optional[float]:
    if val is None or isinstance(val, (list, tuple, dict, np.ndarray)):
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    parsed = _maybe_parse_value(val) if isinstance(val, str) else val
    if isinstance(parsed, bool):
        return 1.0 if parsed else 0.0
    if isinstance(parsed, (int, float, np.integer, np.floating)):
        v = float(parsed)
        return v if np.isfinite(v) else None
    return None


def _parse_bool_scalar(val: Any) -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float, np.integer, np.floating)):
        return 1.0 if float(val) != 0.0 else 0.0
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "y", "t"):
            return 1.0
    return 0.0


def _detect_format(filename: str) -> str:
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported dataset format '.{ext}'. Supported: "
            + ", ".join(f".{f}" for f in sorted(SUPPORTED_FORMATS))
        )
    return "jsonl" if ext == "ndjson" else ext


def _rows_from_arrow(table: pa.Table) -> List[Dict[str, Any]]:
    pydict = table.to_pydict()
    if not pydict:
        return []
    cols = list(pydict.keys())
    n = table.num_rows
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        rows.append({c: _to_json_compatible(pydict[c][i]) for c in cols})
    return rows


def _rows_from_npz(content: bytes) -> Tuple[List[Dict[str, Any]], List[str]]:
    with np.load(io.BytesIO(content), allow_pickle=False) as npz:
        keys = list(npz.files)
        if not keys:
            raise ValueError("NPZ file contains no arrays.")
        arrays = {k: npz[k] for k in keys}
    lengths = [int(a.shape[0]) for a in arrays.values() if a.ndim >= 1 and a.shape[0] > 0]
    if not lengths:
        raise ValueError("NPZ file contains no non-empty 1D/2D arrays.")
    n_rows = min(lengths)
    keep_keys = [k for k in keys if arrays[k].ndim >= 1 and int(arrays[k].shape[0]) >= n_rows]
    rows: List[Dict[str, Any]] = []
    for i in range(n_rows):
        row: Dict[str, Any] = {}
        for k in keep_keys:
            row[k] = _to_json_compatible(arrays[k][i])
        rows.append(row)
    return rows, keep_keys


def _parse_raw_bytes(fmt: str, content: bytes) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse raw uploaded bytes into native row dicts + exact ordered original column names."""
    if not content:
        raise ValueError("Uploaded file is empty.")

    if fmt == "jsonl":
        text = content.decode("utf-8-sig", errors="replace")
        rows: List[Dict[str, Any]] = []
        col_order: List[str] = []
        seen_cols = set()
        for line_no, line in enumerate(text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL line {line_no} is not a JSON object.")
            rows.append(obj)
            for k in obj.keys():
                if k not in seen_cols:
                    seen_cols.add(k)
                    col_order.append(k)
        return rows, col_order

    if fmt == "json":
        obj = json.loads(content.decode("utf-8-sig", errors="replace"))
        if isinstance(obj, list):
            rows = [r for r in obj if isinstance(r, dict)]
        elif isinstance(obj, dict):
            rows = []
            for container_key in ("data", "rows", "transitions", "records", "samples", "episodes"):
                val = obj.get(container_key)
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    rows = [r for r in val if isinstance(r, dict)]
                    break
            if not rows:
                list_vals = {k: v for k, v in obj.items() if isinstance(v, list) and len(v) > 0}
                if list_vals:
                    n = min(len(v) for v in list_vals.values())
                    cols = list(list_vals.keys())
                    rows = [{c: list_vals[c][i] for c in cols} for i in range(n)]
                else:
                    rows = [obj]
        else:
            raise ValueError("JSON root must be an array of objects or a dataset object.")
        col_order = []
        seen_cols = set()
        for r in rows:
            for k in r.keys():
                if k not in seen_cols:
                    seen_cols.add(k)
                    col_order.append(k)
        return rows, col_order

    if fmt == "csv":
        text = content.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        col_order = [str(c) for c in (reader.fieldnames or [])]
        rows = []
        for raw_row in reader:
            if not raw_row:
                continue
            if all(v is None or str(v).strip() == "" for v in raw_row.values()):
                continue
            parsed_row = {str(k): _maybe_parse_value(v) for k, v in raw_row.items() if k is not None}
            rows.append(parsed_row)
        return rows, col_order

    if fmt == "parquet":
        table = pq.read_table(io.BytesIO(content))
        cols = [str(c) for c in table.column_names]
        return _rows_from_arrow(table), cols

    if fmt == "npz":
        return _rows_from_npz(content)

    if fmt == "zip":
        with zipfile.ZipFile(io.BytesIO(content), "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]
            data_pq = sorted(n for n in names if n.startswith("data/") and n.lower().endswith(".parquet"))
            any_pq = data_pq or sorted(n for n in names if n.lower().endswith(".parquet"))
            data_jl = sorted(n for n in names if n.startswith("data/") and n.lower().endswith(".jsonl"))
            any_jl = data_jl or sorted(n for n in names if n.lower().endswith(".jsonl") and "episodes" not in Path(n).name.lower())
            any_csv = sorted(n for n in names if n.lower().endswith(".csv"))

            rows_all: List[Dict[str, Any]] = []
            cols_all: List[str] = []
            seen_cols = set()

            if any_pq:
                for member in any_pq:
                    tbl = pq.read_table(io.BytesIO(zf.read(member)))
                    for c in tbl.column_names:
                        sc = str(c)
                        if sc not in seen_cols:
                            seen_cols.add(sc)
                            cols_all.append(sc)
                    rows_all.extend(_rows_from_arrow(tbl))
            elif any_jl:
                for member in any_jl:
                    sub_rows, sub_cols = _parse_raw_bytes("jsonl", zf.read(member))
                    for c in sub_cols:
                        if c not in seen_cols:
                            seen_cols.add(c)
                            cols_all.append(c)
                    rows_all.extend(sub_rows)
            elif any_csv:
                for member in any_csv:
                    sub_rows, sub_cols = _parse_raw_bytes("csv", zf.read(member))
                    for c in sub_cols:
                        if c not in seen_cols:
                            seen_cols.add(c)
                            cols_all.append(c)
                    rows_all.extend(sub_rows)
            else:
                raise ValueError("ZIP archive contains no data/*.parquet, data/*.jsonl, or *.csv files.")
            return rows_all, cols_all

    raise ValueError(f"Unsupported format: {fmt}")


def _classify_columns(rows: List[Dict[str, Any]], col_order: List[str]) -> Tuple[List[str], List[str]]:
    """Classify columns into numeric vector keys and numeric scalar keys."""
    probe = rows[: min(32, len(rows))]
    vec_keys: List[str] = []
    scalar_keys: List[str] = []
    for k in col_order:
        vec_hits = 0
        scalar_hits = 0
        total_seen = 0
        for r in probe:
            if k not in r or r[k] is None:
                continue
            total_seen += 1
            v = r[k]
            if _parse_numeric_vector(v) is not None:
                vec_hits += 1
            elif _parse_numeric_scalar(v) is not None:
                scalar_hits += 1
        if total_seen == 0:
            continue
        if vec_hits > 0 and vec_hits >= scalar_hits:
            vec_keys.append(k)
        elif scalar_hits > 0:
            scalar_keys.append(k)
    return vec_keys, scalar_keys


def _infer_schema(rows: List[Dict[str, Any]], col_order: List[str]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Dataset contains 0 rows.")
    vec_keys, scalar_keys = _classify_columns(rows, col_order)
    all_num_keys = vec_keys + scalar_keys
    if not all_num_keys:
        raise ValueError("Dataset contains no numeric columns or vector features.")

    low_map = {k.lower(): k for k in col_order}

    def _first_match(aliases: Sequence[str], allowed: Optional[Sequence[str]] = None) -> Optional[str]:
        allowed_set = set(allowed) if allowed is not None else None
        for alias in aliases:
            k = low_map.get(alias)
            if k is not None and (allowed_set is None or k in allowed_set):
                return k
        return None

    reward_key = _first_match(_REWARD_ALIASES, scalar_keys)
    next_obs_key = _first_match(_NEXT_OBS_ALIASES, vec_keys)
    done_key = _first_match(_DONE_ALIASES, all_num_keys)
    episode_key = _first_match(_EPISODE_ALIASES, col_order)

    reserved = {k for k in (reward_key, next_obs_key, done_key, episode_key) if k is not None}

    obs_keys: List[str] = []
    action_keys: List[str] = []

    obs_vec = _first_match(_OBS_VECTOR_ALIASES, [k for k in vec_keys if k not in reserved])
    if obs_vec is not None:
        obs_keys.append(obs_vec)
    else:
        for k in scalar_keys:
            if k in reserved:
                continue
            lk = k.lower()
            if lk in _STATE_SCALAR_EXACT or lk.startswith(_STATE_SCALAR_PREFIXES):
                obs_keys.append(k)

    act_vec = _first_match(_ACTION_VECTOR_ALIASES, [k for k in vec_keys if k not in reserved and k not in obs_keys])
    if act_vec is not None:
        action_keys.append(act_vec)
    else:
        for k in scalar_keys:
            if k in reserved or k in obs_keys:
                continue
            lk = k.lower()
            if lk in _ACTION_SCALAR_EXACT or lk.startswith(_ACTION_SCALAR_PREFIXES):
                action_keys.append(k)

    # Also detect columns named specifically for action if obs got roll/pitch/yaw first and no action found
    if not action_keys:
        action_fallback_candidates = [
            k for k in all_num_keys
            if k not in reserved and k not in obs_keys and k.lower() not in _INDEX_LIKE_ALIASES
        ]
        if not action_fallback_candidates:
            action_fallback_candidates = [k for k in all_num_keys if k not in reserved and k not in obs_keys]
        if obs_keys and action_fallback_candidates:
            action_keys = [k for k in action_fallback_candidates if k in vec_keys][:1] or action_fallback_candidates

    # If action was detected cleanly but obs was not, assign remaining numeric features to obs
    if not obs_keys and action_keys:
        obs_fallback_candidates = [
            k for k in all_num_keys
            if k not in reserved and k not in action_keys and k.lower() not in _INDEX_LIKE_ALIASES
        ]
        if not obs_fallback_candidates:
            obs_fallback_candidates = [k for k in all_num_keys if k not in reserved and k not in action_keys]
        if obs_fallback_candidates:
            obs_keys = [k for k in obs_fallback_candidates if k in vec_keys][:1] or obs_fallback_candidates

    # Neither matched aliases — split numeric columns cleanly without rejecting valid data
    if not obs_keys and not action_keys:
        pool = [k for k in all_num_keys if k not in reserved and k.lower() not in _INDEX_LIKE_ALIASES]
        if len(pool) < 2:
            pool = [k for k in all_num_keys if k not in reserved]
        if len(pool) < 2:
            pool = list(all_num_keys)
        if len(pool) >= 2:
            vec_pool = [k for k in pool if k in vec_keys]
            if len(vec_pool) >= 2:
                obs_keys = [vec_pool[0]]
                action_keys = [vec_pool[1]]
            else:
                split_act = min(4, max(1, len(pool) // 2))
                split_idx = max(1, len(pool) - split_act)
                obs_keys = pool[:split_idx]
                action_keys = pool[split_idx:]
        else:
            # Single column: check if it is a vector column of dim >= 2, else report clearly
            k0 = pool[0]
            if k0 in vec_keys:
                obs_keys = [k0]
                action_keys = [k0]
            else:
                raise ValueError(
                    "Need at least 2 numeric columns (observations and actions) to ingest dataset."
                )

    # Last safeguard if only one side ended up populated with >=2 keys
    if obs_keys and not action_keys and len(obs_keys) >= 2:
        action_keys = [obs_keys.pop()]
    elif action_keys and not obs_keys and len(action_keys) >= 2:
        obs_keys = [action_keys.pop(0)]

    return {
        "obs_keys": obs_keys,
        "action_keys": action_keys,
        "reward_key": reward_key,
        "next_obs_key": next_obs_key,
        "done_key": done_key,
        "episode_key": episode_key,
    }


def _row_keys_to_vector(row: Dict[str, Any], keys: Sequence[str]) -> Optional[np.ndarray]:
    parts: List[np.ndarray] = []
    for k in keys:
        if k not in row or row[k] is None:
            return None
        vec = _parse_numeric_vector(row[k])
        if vec is not None:
            parts.append(vec)
            continue
        sc = _parse_numeric_scalar(row[k])
        if sc is None:
            return None
        parts.append(np.asarray([sc], dtype=np.float32))
    if not parts:
        return None
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def _extract_arrays(
    rows: List[Dict[str, Any]],
    schema: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    obs_keys = list(schema.get("obs_keys") or [])
    act_keys = list(schema.get("action_keys") or [])
    reward_key = schema.get("reward_key")
    next_obs_key = schema.get("next_obs_key")
    done_key = schema.get("done_key")
    episode_key = schema.get("episode_key")

    if not obs_keys or not act_keys:
        raise ValueError("Both obs_keys and action_keys must be non-empty.")

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    rew_list: List[float] = []
    nobs_list: List[np.ndarray] = []
    done_list: List[float] = []
    ep_list: List[int] = []

    use_reward = bool(reward_key)
    use_next_obs = bool(next_obs_key)
    use_done = bool(done_key)
    use_ep = bool(episode_key)

    expected_obs_dim: Optional[int] = None
    expected_act_dim: Optional[int] = None

    for r in rows:
        o = _row_keys_to_vector(r, obs_keys)
        a = _row_keys_to_vector(r, act_keys)
        if o is None or a is None:
            continue
        if expected_obs_dim is None:
            expected_obs_dim = int(o.shape[0])
            expected_act_dim = int(a.shape[0])
        elif int(o.shape[0]) != expected_obs_dim or int(a.shape[0]) != expected_act_dim:
            continue

        obs_list.append(o)
        act_list.append(a)

        if use_reward:
            rv = _parse_numeric_scalar(r.get(reward_key))
            rew_list.append(0.0 if rv is None else float(rv))
        if use_next_obs:
            nv = _row_keys_to_vector(r, [next_obs_key])
            if nv is not None and int(nv.shape[0]) == expected_obs_dim:
                nobs_list.append(nv)
            else:
                use_next_obs = False
        if use_done:
            done_list.append(_parse_bool_scalar(r.get(done_key)))
        if use_ep:
            ev = _parse_numeric_scalar(r.get(episode_key))
            ep_list.append(0 if ev is None else int(ev))

    if not obs_list:
        raise ValueError("Could not extract any valid numeric (obs, action) rows with the selected schema mapping.")

    obs_arr = np.nan_to_num(np.stack(obs_list, axis=0).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    act_arr = np.nan_to_num(np.stack(act_list, axis=0).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    out: Dict[str, np.ndarray] = {
        "obs": obs_arr,
        "action": act_arr,
        "obs_mean": obs_arr.mean(axis=0).astype(np.float32),
        "obs_std": np.maximum(obs_arr.std(axis=0), 1e-6).astype(np.float32),
        "action_mean": act_arr.mean(axis=0).astype(np.float32),
        "action_std": np.maximum(act_arr.std(axis=0), 1e-6).astype(np.float32),
    }
    if use_reward and len(rew_list) == obs_arr.shape[0]:
        out["reward"] = np.asarray(rew_list, dtype=np.float32)
    if use_next_obs and len(nobs_list) == obs_arr.shape[0]:
        out["next_obs"] = np.nan_to_num(np.stack(nobs_list, axis=0).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if use_done and len(done_list) == obs_arr.shape[0]:
        out["done"] = np.asarray(done_list, dtype=np.float32)
    if use_ep and len(ep_list) == obs_arr.shape[0]:
        out["episode"] = np.asarray(ep_list, dtype=np.int32)
    return out


def _fit_vector_dim(vec: Sequence[float], target_dim: int) -> List[float]:
    arr = [float(x) if np.isfinite(float(x)) else 0.0 for x in vec]
    if target_dim <= 0:
        return arr
    if len(arr) >= target_dim:
        return arr[:target_dim]
    return arr + [0.0] * (target_dim - len(arr))


def _semantic_scalar_value(
    col_name: str,
    sim_row: Dict[str, Any],
    fallback_vec: List[float],
    fallback_idx: int,
) -> float:
    low = col_name.lower()
    pos = sim_row.get("position") or [0.0, 0.0, 0.0]
    vel = sim_row.get("velocity") or [0.0, 0.0, 0.0]
    acc = sim_row.get("acceleration") or [0.0, 0.0, 0.0]
    quat = sim_row.get("quaternion") or [1.0, 0.0, 0.0, 0.0]
    ang_v = sim_row.get("angular_velocity") or [0.0, 0.0, 0.0]
    act = sim_row.get("action") or []
    outs = sim_row.get("actuator_outputs") or act

    exact_map: Dict[str, Optional[float]] = {
        "x": float(pos[0]) if len(pos) > 0 else 0.0,
        "x_m": float(pos[0]) if len(pos) > 0 else 0.0,
        "px": float(pos[0]) if len(pos) > 0 else 0.0,
        "pos_x": float(pos[0]) if len(pos) > 0 else 0.0,
        "y": float(pos[1]) if len(pos) > 1 else 0.0,
        "y_m": float(pos[1]) if len(pos) > 1 else 0.0,
        "py": float(pos[1]) if len(pos) > 1 else 0.0,
        "pos_y": float(pos[1]) if len(pos) > 1 else 0.0,
        "z": float(pos[2]) if len(pos) > 2 else 0.0,
        "z_m": float(pos[2]) if len(pos) > 2 else 0.0,
        "pz": float(pos[2]) if len(pos) > 2 else 0.0,
        "pos_z": float(pos[2]) if len(pos) > 2 else 0.0,
        "alt": float(pos[2]) if len(pos) > 2 else 0.0,
        "alt_m": float(pos[2]) if len(pos) > 2 else 0.0,
        "altitude": float(pos[2]) if len(pos) > 2 else 0.0,
        "altitude_m": float(pos[2]) if len(pos) > 2 else 0.0,
        "vx": float(vel[0]) if len(vel) > 0 else 0.0,
        "vx_mps": float(vel[0]) if len(vel) > 0 else 0.0,
        "vel_x": float(vel[0]) if len(vel) > 0 else 0.0,
        "vy": float(vel[1]) if len(vel) > 1 else 0.0,
        "vy_mps": float(vel[1]) if len(vel) > 1 else 0.0,
        "vel_y": float(vel[1]) if len(vel) > 1 else 0.0,
        "vz": float(vel[2]) if len(vel) > 2 else 0.0,
        "vz_mps": float(vel[2]) if len(vel) > 2 else 0.0,
        "vel_z": float(vel[2]) if len(vel) > 2 else 0.0,
        "ax": float(acc[0]) if len(acc) > 0 else 0.0,
        "ay": float(acc[1]) if len(acc) > 1 else 0.0,
        "az": float(acc[2]) if len(acc) > 2 else 0.0,
        "qw": float(quat[0]) if len(quat) > 0 else 1.0,
        "qx": float(quat[1]) if len(quat) > 1 else 0.0,
        "qy": float(quat[2]) if len(quat) > 2 else 0.0,
        "qz": float(quat[3]) if len(quat) > 3 else 0.0,
        "wx": float(ang_v[0]) if len(ang_v) > 0 else 0.0,
        "wy": float(ang_v[1]) if len(ang_v) > 1 else 0.0,
        "wz": float(ang_v[2]) if len(ang_v) > 2 else 0.0,
        "p": float(ang_v[0]) if len(ang_v) > 0 else 0.0,
        "q": float(ang_v[1]) if len(ang_v) > 1 else 0.0,
        "dist_goal_m": float(sim_row.get("dist_goal_m", 0.0) or 0.0),
        "dist_goal": float(sim_row.get("dist_goal_m", 0.0) or 0.0),
        "min_lidar_m": float(sim_row.get("min_lidar_m", 0.0) or 0.0),
        "power_w": float(sim_row.get("power_w", 0.0) or 0.0),
        "throttle": float(act[0]) if len(act) > 0 else 0.0,
        "thrust": float(act[0]) if len(act) > 0 else 0.0,
        "throttle_cmd": float(act[0]) if len(act) > 0 else 0.0,
        "roll_cmd": float(act[1]) if len(act) > 1 else 0.0,
        "pitch_cmd": float(act[2]) if len(act) > 2 else 0.0,
        "yaw_cmd": float(act[3]) if len(act) > 3 else 0.0,
    }
    if low in exact_map and exact_map[low] is not None:
        return round(float(exact_map[low]), 6)
    if low.startswith(("motor_", "rotor_", "wheel_", "thruster_", "u", "a")):
        m = re.search(r"(\d+)$", low)
        if m:
            idx = int(m.group(1))
            if low.startswith(("motor_", "rotor_", "wheel_", "thruster_")) and 1 <= idx <= len(outs) and not any(
                low.endswith(s) for s in ("_0",)
            ):
                return round(float(outs[idx - 1]), 6)
            if 0 <= idx < len(outs):
                return round(float(outs[idx]), 6)
    if 0 <= fallback_idx < len(fallback_vec):
        return round(float(fallback_vec[fallback_idx]), 6)
    return 0.0


class ExternalDatasetManager:
    """Stores user-uploaded datasets verbatim and exposes extracted numpy arrays & exports."""

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        exports_dir: Optional[Path] = None,
    ) -> None:
        self.base_dir = Path(base_dir or DEFAULT_USER_DATASETS_DIR).resolve()
        self.exports_dir = Path(exports_dir or DEFAULT_EXPORTS_DIR).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _dataset_dir(self, dataset_id: str) -> Path:
        clean = re.sub(r"[^a-zA-Z0-9_-]", "", str(dataset_id or ""))
        if not clean:
            raise FileNotFoundError(f"Invalid dataset id: {dataset_id}")
        target = (self.base_dir / clean).resolve()
        if not target.is_relative_to(self.base_dir):
            raise FileNotFoundError(f"Invalid dataset id: {dataset_id}")
        return target

    def _read_meta(self, ds_dir: Path) -> Dict[str, Any]:
        meta_path = ds_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Dataset metadata missing: {ds_dir.name}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def _write_meta(self, ds_dir: Path, meta: Dict[str, Any]) -> None:
        tmp = ds_dir / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(ds_dir / "meta.json")

    def _save_arrays(self, ds_dir: Path, arrays: Dict[str, np.ndarray]) -> None:
        tmp = ds_dir / "arrays.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(ds_dir / "arrays.npz")

    def _episode_count(self, arrays: Dict[str, np.ndarray]) -> int:
        if "episode" in arrays and arrays["episode"].size > 0:
            return int(len(np.unique(arrays["episode"])))
        if "done" in arrays and arrays["done"].size > 0:
            dones = arrays["done"] > 0.5
            count = int(np.sum(dones))
            if not bool(dones[-1]):
                count += 1
            return max(1, count)
        return 1

    def ingest_file(self, filename: str, content: bytes) -> Dict[str, Any]:
        safe_name = _safe_filename(filename)
        fmt = _detect_format(safe_name)
        rows, col_order = _parse_raw_bytes(fmt, content)
        if not rows:
            raise ValueError("Uploaded dataset contains 0 usable rows.")
        if not col_order:
            col_order = list(rows[0].keys())

        schema = _infer_schema(rows, col_order)
        arrays = _extract_arrays(rows, schema)

        ds_id = f"uds_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        sample_rows = [_to_json_compatible(r) for r in rows[:5]]
        meta: Dict[str, Any] = {
            "id": ds_id,
            "name": Path(safe_name).stem,
            "source_format": fmt,
            "filename": safe_name,
            "size_bytes": int(len(content)),
            "row_count": int(arrays["obs"].shape[0]),
            "episode_count": self._episode_count(arrays),
            "original_columns": list(col_order),
            "sample_rows": sample_rows,
            "obs_keys": list(schema["obs_keys"]),
            "action_keys": list(schema["action_keys"]),
            "reward_key": schema["reward_key"],
            "next_obs_key": schema["next_obs_key"],
            "done_key": schema["done_key"],
            "episode_key": schema["episode_key"],
            "obs_dim": int(arrays["obs"].shape[1]),
            "action_dim": int(arrays["action"].shape[1]),
            "active": True,
            "mix_weight": 1.0,
            "training_mode": "bc_aux",
            "created_at": round(time.time(), 4),
            "has_rewards": "reward" in arrays,
            "has_next_obs": "next_obs" in arrays,
        }

        with self._lock:
            ds_dir = self._dataset_dir(ds_id)
            raw_dir = ds_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / safe_name).write_bytes(content)
            self._save_arrays(ds_dir, arrays)
            self._write_meta(ds_dir, meta)
        return dict(meta)

    def list_datasets(self) -> List[Dict[str, Any]]:
        with self._lock:
            items: List[Dict[str, Any]] = []
            for d in self.base_dir.iterdir():
                if not d.is_dir() or not (d / "meta.json").is_file():
                    continue
                try:
                    items.append(self._read_meta(d))
                except Exception:
                    continue
            items.sort(key=lambda m: float(m.get("created_at", 0.0)), reverse=True)
            return items

    def get_dataset(self, dataset_id: str) -> Dict[str, Any]:
        with self._lock:
            return self._read_meta(self._dataset_dir(dataset_id))

    def get_raw_rows(self, dataset_id: str, limit: int = 1000) -> List[Dict[str, Any]]:
        lim = max(1, min(50000, int(limit)))
        with self._lock:
            ds_dir = self._dataset_dir(dataset_id)
            meta = self._read_meta(ds_dir)
            raw_path = ds_dir / "raw" / _safe_filename(meta["filename"])
            if not raw_path.is_file():
                raise FileNotFoundError(f"Raw file missing for dataset {dataset_id}")
            raw_bytes = raw_path.read_bytes()
        rows, _ = _parse_raw_bytes(str(meta["source_format"]), raw_bytes)
        return [_to_json_compatible(r) for r in rows[:lim]]

    def get_sample_rows(self, dataset_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        return self.get_raw_rows(dataset_id, limit=max(1, min(200, int(limit))))

    def update_config(self, dataset_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ds_dir = self._dataset_dir(dataset_id)
            meta = self._read_meta(ds_dir)
            remap_fields = ("obs_keys", "action_keys", "reward_key", "next_obs_key", "done_key", "episode_key")
            needs_reextract = False

            if "active" in patch and patch["active"] is not None:
                meta["active"] = bool(patch["active"])
            if "mix_weight" in patch and patch["mix_weight"] is not None:
                meta["mix_weight"] = float(max(0.0, min(100.0, float(patch["mix_weight"]))))
            if "training_mode" in patch and patch["training_mode"] is not None:
                mode = str(patch["training_mode"])
                if mode not in TRAINING_MODES:
                    raise ValueError(f"Invalid training_mode '{mode}'. Must be one of {sorted(TRAINING_MODES)}")
                meta["training_mode"] = mode

            new_schema = {k: meta.get(k) for k in remap_fields}
            for fk in remap_fields:
                if fk in patch:
                    val = patch[fk]
                    if fk in ("obs_keys", "action_keys"):
                        if val is not None:
                            new_list = [str(x) for x in val if str(x).strip()]
                            if not new_list:
                                raise ValueError(f"{fk} cannot be empty.")
                            if new_list != list(meta.get(fk) or []):
                                new_schema[fk] = new_list
                                needs_reextract = True
                    else:
                        new_val = str(val).strip() if val not in (None, "") else None
                        if new_val != meta.get(fk):
                            new_schema[fk] = new_val
                            needs_reextract = True

            if needs_reextract:
                raw_path = ds_dir / "raw" / _safe_filename(meta["filename"])
                rows, _ = _parse_raw_bytes(str(meta["source_format"]), raw_path.read_bytes())
                arrays = _extract_arrays(rows, new_schema)
                self._save_arrays(ds_dir, arrays)
                meta.update(new_schema)
                meta["row_count"] = int(arrays["obs"].shape[0])
                meta["episode_count"] = self._episode_count(arrays)
                meta["obs_dim"] = int(arrays["obs"].shape[1])
                meta["action_dim"] = int(arrays["action"].shape[1])
                meta["has_rewards"] = "reward" in arrays
                meta["has_next_obs"] = "next_obs" in arrays

            self._write_meta(ds_dir, meta)
            return dict(meta)

    def delete_dataset(self, dataset_id: str) -> Dict[str, Any]:
        with self._lock:
            ds_dir = self._dataset_dir(dataset_id)
            if not ds_dir.exists():
                raise FileNotFoundError(f"User dataset not found: {dataset_id}")
            shutil.rmtree(ds_dir, ignore_errors=False)
        return {"ok": True, "deleted_id": dataset_id}

    def load_arrays(self, dataset_id: str) -> Dict[str, np.ndarray]:
        with self._lock:
            ds_dir = self._dataset_dir(dataset_id)
            arr_path = ds_dir / "arrays.npz"
            if not arr_path.is_file():
                raise FileNotFoundError(f"Parsed arrays missing for dataset {dataset_id}")
            with np.load(arr_path, allow_pickle=False) as npz:
                return {k: npz[k].astype(npz[k].dtype, copy=True) for k in npz.files}

    def export_in_user_schema(
        self,
        dataset_id: str,
        sim_rows: Sequence[Dict[str, Any]],
        *,
        exports_dir: Optional[Path] = None,
        filename_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Re-map simulation rollout rows into the exact user dataset schema & format."""
        meta = self.get_dataset(dataset_id)
        fmt = str(meta["source_format"]).lower()
        orig_cols: List[str] = list(meta.get("original_columns") or [])
        obs_keys: List[str] = list(meta.get("obs_keys") or [])
        act_keys: List[str] = list(meta.get("action_keys") or [])
        reward_key: Optional[str] = meta.get("reward_key")
        next_obs_key: Optional[str] = meta.get("next_obs_key")
        done_key: Optional[str] = meta.get("done_key")
        episode_key: Optional[str] = meta.get("episode_key")
        user_obs_dim = int(meta.get("obs_dim", 0))
        user_act_dim = int(meta.get("action_dim", 0))
        samples = meta.get("sample_rows") or []
        sample0 = samples[0] if samples and isinstance(samples[0], dict) else {}

        # Detect which keys were vector lists in user's native schema
        vec_key_set = set()
        for k in obs_keys + act_keys:
            if k in sample0 and _parse_numeric_vector(sample0[k]) is not None:
                vec_key_set.add(k)

        mapped_rows: List[Dict[str, Any]] = []
        for idx, sr in enumerate(sim_rows):
            sim_obs = [float(x) for x in (sr.get("obs") or [])]
            sim_nobs = [float(x) for x in (sr.get("next_obs") or sim_obs)]
            sim_act = [float(x) for x in (sr.get("action") or [])]
            row_out: Dict[str, Any] = {}

            obs_is_single_vec = len(obs_keys) == 1 and obs_keys[0] in vec_key_set
            act_is_single_vec = len(act_keys) == 1 and act_keys[0] in vec_key_set

            for c in orig_cols:
                if obs_is_single_vec and c == obs_keys[0]:
                    row_out[c] = [round(v, 6) for v in _fit_vector_dim(sim_obs, user_obs_dim)]
                elif act_is_single_vec and c == act_keys[0]:
                    row_out[c] = [round(v, 6) for v in _fit_vector_dim(sim_act, user_act_dim)]
                elif c in obs_keys:
                    if c in vec_key_set:
                        svec = _parse_numeric_vector(sample0.get(c))
                        dim = int(svec.shape[0]) if svec is not None else 1
                        row_out[c] = [round(v, 6) for v in _fit_vector_dim(sim_obs, dim)]
                    else:
                        row_out[c] = _semantic_scalar_value(c, sr, sim_obs, obs_keys.index(c))
                elif c in act_keys:
                    if c in vec_key_set:
                        svec = _parse_numeric_vector(sample0.get(c))
                        dim = int(svec.shape[0]) if svec is not None else 1
                        row_out[c] = [round(v, 6) for v in _fit_vector_dim(sim_act, dim)]
                    else:
                        row_out[c] = _semantic_scalar_value(c, sr, sim_act, act_keys.index(c))
                elif reward_key and c == reward_key:
                    row_out[c] = round(float(sr.get("reward", 0.0) or 0.0), 6)
                elif next_obs_key and c == next_obs_key:
                    row_out[c] = [round(v, 6) for v in _fit_vector_dim(sim_nobs, user_obs_dim)]
                elif done_key and c == done_key:
                    row_out[c] = bool(sr.get("done", sr.get("crashed", False)))
                elif episode_key and c == episode_key:
                    row_out[c] = int(sr.get("episode", 0) or 0)
                else:
                    lc = c.lower()
                    if lc in ("step", "frame_index", "index", "idx"):
                        row_out[c] = int(sr.get("step", idx) or idx)
                    elif lc in ("episode_step",):
                        row_out[c] = int(sr.get("episode_step", idx) or idx)
                    elif lc in ("timestamp", "time", "t", "sim_time_s"):
                        row_out[c] = sr.get(lc, sr.get("timestamp", sr.get("sim_time_s", idx * 0.033333)))
                    elif lc in ("control_source",):
                        row_out[c] = str(sr.get("control_source", "ai_policy"))
                    else:
                        row_out[c] = sr.get(c)
            mapped_rows.append(row_out)

        out_dir = Path(exports_dir or self.exports_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", filename_prefix or f"{meta['name']}_sim_export")
        ts = int(time.time())
        cols = orig_cols or list(mapped_rows[0].keys() if mapped_rows else [])

        if fmt == "csv":
            out_name = f"{safe_prefix}_{ts}.csv"
            out_path = out_dir / out_name
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=cols)
                writer.writeheader()
                for r in mapped_rows:
                    writer.writerow(
                        {c: json.dumps(r.get(c)) if isinstance(r.get(c), (list, dict)) else ("" if r.get(c) is None else r.get(c)) for c in cols}
                    )
        elif fmt == "jsonl":
            out_name = f"{safe_prefix}_{ts}.jsonl"
            out_path = out_dir / out_name
            out_path.write_text(
                "\n".join(json.dumps(r) for r in mapped_rows) + ("\n" if mapped_rows else ""),
                encoding="utf-8",
            )
        elif fmt == "json":
            out_name = f"{safe_prefix}_{ts}.json"
            out_path = out_dir / out_name
            out_path.write_text(json.dumps(mapped_rows, indent=2), encoding="utf-8")
        elif fmt == "parquet":
            out_name = f"{safe_prefix}_{ts}.parquet"
            out_path = out_dir / out_name
            pq.write_table(_rows_to_arrow(mapped_rows, cols), out_path)
        elif fmt == "npz":
            out_name = f"{safe_prefix}_{ts}.npz"
            out_path = out_dir / out_name
            npz_dict: Dict[str, np.ndarray] = {}
            for c in cols:
                vals = [r.get(c) for r in mapped_rows]
                if not vals:
                    npz_dict[c] = np.zeros((0,), dtype=np.float32)
                elif all(isinstance(v, list) for v in vals):
                    npz_dict[c] = np.asarray(vals, dtype=np.float32)
                elif all(isinstance(v, bool) for v in vals):
                    npz_dict[c] = np.asarray(vals, dtype=np.bool_)
                elif all(isinstance(v, (int, float)) or v is None for v in vals):
                    npz_dict[c] = np.asarray([0.0 if v is None else float(v) for v in vals], dtype=np.float32)
                else:
                    npz_dict[c] = np.asarray(["" if v is None else str(v) for v in vals])
            np.savez_compressed(out_path, **npz_dict)
        elif fmt == "zip":
            out_name = f"{safe_prefix}_{ts}_lerobot.zip"
            out_path = out_dir / out_name
            pq_buf = io.BytesIO()
            pq.write_table(_rows_to_arrow(mapped_rows, cols), pq_buf)
            info = {
                "source_user_dataset_id": dataset_id,
                "total_frames": len(mapped_rows),
                "features": cols,
                "obs_keys": obs_keys,
                "action_keys": act_keys,
            }
            with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("meta/info.json", json.dumps(info, indent=2))
                zf.writestr("data/transitions.parquet", pq_buf.getvalue())
                zf.writestr(
                    "data/transitions.jsonl",
                    "\n".join(json.dumps(r) for r in mapped_rows) + ("\n" if mapped_rows else ""),
                )
        else:
            raise ValueError(f"Unsupported export format: {fmt}")

        return {
            "ok": True,
            "dataset_id": dataset_id,
            "filename": out_name,
            "format": fmt,
            "rows": len(mapped_rows),
            "columns": cols,
            "size_bytes": int(out_path.stat().st_size),
            "download_url": f"/api/dataset/download/{out_name}",
            "path": str(out_path),
        }


def _rows_to_arrow(rows: List[Dict[str, Any]], cols: List[str]) -> pa.Table:
    if not rows:
        return pa.table({c: pa.array([], type=pa.string()) for c in (cols or ["step"])})
    data: Dict[str, Any] = {}
    for c in cols:
        vals = [r.get(c) for r in rows]
        if all(v is None or isinstance(v, bool) for v in vals):
            data[c] = pa.array([bool(v) if v is not None else False for v in vals], type=pa.bool_())
        elif all(v is None or (isinstance(v, int) and not isinstance(v, bool)) for v in vals):
            data[c] = pa.array([int(v) if v is not None else 0 for v in vals], type=pa.int64())
        elif all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in vals):
            data[c] = pa.array([float(v) if v is not None else 0.0 for v in vals], type=pa.float64())
        elif all(isinstance(v, list) for v in vals):
            data[c] = pa.array([[float(x) for x in v] for v in vals], type=pa.list_(pa.float32()))
        else:
            data[c] = pa.array(
                [json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else str(v)) for v in vals],
                type=pa.string(),
            )
    return pa.table(data)


class UserSchemaCoTrainer(nn.Module):
    """Jointly trains a shared RL policy with learnable schema adapters for BYOD datasets."""

    def __init__(self) -> None:
        super().__init__()
        self.obs_adapters = nn.ModuleDict()
        self.act_adapters = nn.ModuleDict()
        self._datasets: Dict[str, Dict[str, Any]] = {}
        self._sync_signature: Tuple[Any, ...] = ()
        self._policy_obs_dim: int = 0
        self._policy_act_dim: int = 0

    def active_count(self) -> int:
        return len(self._datasets)

    def sync_datasets(
        self,
        manager: Optional[ExternalDatasetManager],
        policy_obs_dim: int,
        policy_action_dim: int,
        device: Optional[torch.device] = None,
        *,
        force: bool = False,
    ) -> bool:
        """Lazy-sync active user datasets and adapter modules. Returns True if params changed."""
        if manager is None:
            changed = bool(self._datasets or len(self.obs_adapters) > 0)
            self._datasets.clear()
            self.obs_adapters = nn.ModuleDict()
            self.act_adapters = nn.ModuleDict()
            self._sync_signature = ()
            return changed

        metas = [m for m in manager.list_datasets() if bool(m.get("active", True)) and int(m.get("row_count", 0)) > 0]
        sig = (
            int(policy_obs_dim),
            int(policy_action_dim),
            tuple(
                (
                    str(m["id"]),
                    int(m.get("obs_dim", 0)),
                    int(m.get("action_dim", 0)),
                    float(m.get("mix_weight", 1.0)),
                    str(m.get("training_mode", "bc_aux")),
                    int(m.get("row_count", 0)),
                )
                for m in metas
            ),
        )
        if not force and sig == self._sync_signature:
            return False

        params_changed = False
        keep_ids = {str(m["id"]) for m in metas}
        keep_mod_keys = {_safe_module_key(did) for did in keep_ids}

        # Prune inactive datasets
        for did in list(self._datasets.keys()):
            if did not in keep_ids:
                del self._datasets[did]
        for mk in list(self.obs_adapters.keys()):
            if mk not in keep_mod_keys:
                del self.obs_adapters[mk]
                params_changed = True
        for mk in list(self.act_adapters.keys()):
            if mk not in keep_mod_keys:
                del self.act_adapters[mk]
                params_changed = True

        dev = device or torch.device("cpu")
        for m in metas:
            did = str(m["id"])
            u_obs = int(m["obs_dim"])
            u_act = int(m["action_dim"])
            mk = _safe_module_key(did)
            needs_adapter = (u_obs != int(policy_obs_dim)) or (u_act != int(policy_action_dim))

            # Reload arrays if dataset is new or dims/rows changed
            cached = self._datasets.get(did)
            if (
                cached is None
                or cached["obs_dim"] != u_obs
                or cached["action_dim"] != u_act
                or cached["row_count"] != int(m["row_count"])
                or force
            ):
                arrs = manager.load_arrays(did)
                self._datasets[did] = {
                    "id": did,
                    "name": str(m.get("name", did)),
                    "source_format": str(m.get("source_format", "")),
                    "obs_keys": list(m.get("obs_keys") or []),
                    "action_keys": list(m.get("action_keys") or []),
                    "obs_dim": u_obs,
                    "action_dim": u_act,
                    "row_count": int(arrs["obs"].shape[0]),
                    "obs": arrs["obs"],
                    "action": arrs["action"],
                    "obs_mean": arrs["obs_mean"],
                    "obs_std": arrs["obs_std"],
                    "reward": arrs.get("reward"),
                    "next_obs": arrs.get("next_obs"),
                    "done": arrs.get("done"),
                }
            entry = self._datasets[did]
            entry["mix_weight"] = float(m.get("mix_weight", 1.0))
            entry["training_mode"] = str(m.get("training_mode", "bc_aux"))

            if needs_adapter:
                rebuild = mk not in self.obs_adapters or mk not in self.act_adapters
                if not rebuild:
                    first_lin = self.obs_adapters[mk][0]
                    act_lin = self.act_adapters[mk]
                    if (
                        first_lin.in_features != u_obs
                        or first_lin.out_features != int(policy_obs_dim)
                        or act_lin.in_features != int(policy_action_dim)
                        or act_lin.out_features != u_act
                    ):
                        rebuild = True
                if rebuild:
                    self.obs_adapters[mk] = nn.Sequential(
                        nn.Linear(u_obs, int(policy_obs_dim)),
                        nn.LayerNorm(int(policy_obs_dim)),
                        nn.Tanh(),
                    ).to(dev)
                    self.act_adapters[mk] = nn.Linear(int(policy_action_dim), u_act).to(dev)
                    params_changed = True
            else:
                if mk in self.obs_adapters:
                    del self.obs_adapters[mk]
                    params_changed = True
                if mk in self.act_adapters:
                    del self.act_adapters[mk]
                    params_changed = True

        self._policy_obs_dim = int(policy_obs_dim)
        self._policy_act_dim = int(policy_action_dim)
        self._sync_signature = sig
        return params_changed

    def compute_loss(
        self,
        policy: nn.Module,
        critic: Optional[nn.Module] = None,
        batch_size: int = 32,
        device: Optional[torch.device] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        """Sample active user datasets and compute BC / offline RL co-training loss."""
        if not self._datasets:
            return None, {"user_data_loss": 0.0, "user_data_samples": 0, "active_user_datasets": 0, "datasets": {}}

        dev = device
        if dev is None:
            try:
                dev = next(policy.parameters()).device
            except StopIteration:
                dev = torch.device("cpu")

        total_loss: Optional[torch.Tensor] = None
        total_weight = 0.0
        total_samples = 0
        per_ds: Dict[str, float] = {}

        for did, ds in self._datasets.items():
            w = float(ds.get("mix_weight", 1.0))
            if w <= 0.0:
                continue
            n = int(ds["row_count"])
            k = min(max(1, int(batch_size)), n)
            idx = np.random.randint(0, n, size=k)

            obs_raw = ds["obs"][idx]
            obs_norm = np.clip((obs_raw - ds["obs_mean"]) / ds["obs_std"], -10.0, 10.0).astype(np.float32)
            act_raw = ds["action"][idx].astype(np.float32)

            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=dev)
            act_t = torch.as_tensor(act_raw, dtype=torch.float32, device=dev)

            mk = _safe_module_key(did)
            use_adapter = mk in self.obs_adapters and mk in self.act_adapters
            if use_adapter:
                p_obs = self.obs_adapters[mk](obs_t)
                pred_p_act, pred_val = policy(p_obs)
                pred_u_act = self.act_adapters[mk](pred_p_act)
            else:
                p_obs = obs_t
                pred_p_act, pred_val = policy(p_obs)
                pred_u_act = pred_p_act

            mode = str(ds.get("training_mode", "bc_aux"))
            bc_loss = F.mse_loss(pred_u_act, act_t)

            if mode == "bc_aux":
                ds_loss = bc_loss
            else:
                rl_terms: List[torch.Tensor] = []
                if critic is not None:
                    # Actor-side conservative offline RL objective (gradients flow through p_obs & pred_p_act)
                    q1_pi, q2_pi = critic(p_obs, pred_p_act)
                    q_pi = torch.minimum(q1_pi, q2_pi)
                    rand_act = torch.empty(
                        (k, 4, pred_p_act.shape[-1]), dtype=pred_p_act.dtype, device=dev
                    ).uniform_(-1.0, 1.0)
                    p_obs_exp = p_obs.unsqueeze(1).expand(-1, 4, -1).reshape(k * 4, -1)
                    q1_r, q2_r = critic(p_obs_exp, rand_act.reshape(k * 4, -1))
                    q_rand = torch.minimum(q1_r, q2_r).view(k, 4)
                    # Encourage policy actions to achieve Q above uniform OOD actions without destabilizing critic
                    cql_margin = 0.05 * (torch.logsumexp(q_rand, dim=1) - q_pi).mean()
                    rl_terms.append(cql_margin)

                if ds["reward"] is not None:
                    rew_t = torch.as_tensor(ds["reward"][idx], dtype=torch.float32, device=dev)
                    val_align = 0.2 * F.smooth_l1_loss(pred_val.squeeze(-1), rew_t)
                    rl_terms.append(val_align)

                if rl_terms:
                    rl_loss = sum(rl_terms)
                    if mode == "offline_rl_cql":
                        ds_loss = rl_loss + 0.25 * bc_loss
                    else:  # hybrid_bc_rl
                        ds_loss = bc_loss + 0.5 * rl_loss
                else:
                    ds_loss = bc_loss

            weighted = w * ds_loss
            total_loss = weighted if total_loss is None else (total_loss + weighted)
            total_weight += w
            total_samples += k
            per_ds[did] = round(float(ds_loss.item()), 6)

        if total_loss is None:
            return None, {
                "user_data_loss": 0.0,
                "user_data_samples": 0,
                "active_user_datasets": len(self._datasets),
                "datasets": {},
            }

        if total_weight > 0.0:
            total_loss = total_loss / total_weight

        return total_loss, {
            "user_data_loss": float(total_loss.item()),
            "user_data_samples": int(total_samples),
            "active_user_datasets": len(self._datasets),
            "datasets": per_ds,
        }

    def export_metadata(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for did, ds in self._datasets.items():
            mk = _safe_module_key(did)
            out.append({
                "id": did,
                "name": ds.get("name", did),
                "source_format": ds.get("source_format", ""),
                "obs_keys": list(ds.get("obs_keys") or []),
                "action_keys": list(ds.get("action_keys") or []),
                "obs_dim": int(ds["obs_dim"]),
                "action_dim": int(ds["action_dim"]),
                "mix_weight": float(ds.get("mix_weight", 1.0)),
                "training_mode": str(ds.get("training_mode", "bc_aux")),
                "uses_adapter": mk in self.obs_adapters,
                "module_key": mk,
                "policy_obs_dim": int(self._policy_obs_dim),
                "policy_action_dim": int(self._policy_act_dim),
            })
        return out

    def load_adapter_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if not state_dict:
            return
        cur = self.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in cur and cur[k].shape == v.shape}
        if filtered:
            self.load_state_dict(filtered, strict=False)


__all__ = [
    "ExternalDatasetManager",
    "UserSchemaCoTrainer",
    "SUPPORTED_FORMATS",
    "TRAINING_MODES",
]
