"""Thread-safe live RL transition DatasetPipeline with 5-format export."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import threading
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backend.config import DATASETS_DIR
from backend.schemas.models import ExportConfig

LIVE_SESSION_FILE = DATASETS_DIR / "live_session.jsonl"
EXPORTS_DIR = DATASETS_DIR / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _flatten_value(val: Any) -> str:
    if isinstance(val, (list, dict)):
        return json.dumps(val)
    return "" if val is None else str(val)


def _apply_custom_mapping(rows: List[Dict[str, Any]], mapping_json: Optional[str]) -> List[Dict[str, Any]]:
    if not mapping_json or not mapping_json.strip():
        return rows
    try:
        mapping = json.loads(mapping_json)
        if not isinstance(mapping, dict):
            return rows
    except Exception:
        return rows
    mapped_rows: List[Dict[str, Any]] = []
    for row in rows:
        out: Dict[str, Any] = {}
        for k, v in row.items():
            target_k = str(mapping.get(k, k))
            out[target_k] = v
        mapped_rows.append(out)
    return mapped_rows


_CORE_REQUIRED_FIELDS = (
    "step",
    "episode",
    "episode_step",
    "obs",
    "action",
    "reward",
    "control_source",
)

_LIDAR_VIOLATION_M = 0.75


def _as_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _action_l2(action: Any) -> float:
    ok, arr = _is_finite_seq(action)
    if not ok or arr is None:
        return 0.0
    return float(np.linalg.norm(arr))


def episode_completion_pct(ep_stat: Dict[str, Any]) -> float:
    """Progress toward task completion in [0, 100], derived from recorded episode stats."""
    if bool(ep_stat.get("success") or ep_stat.get("task_completed")):
        return 100.0
    total_wp = int(ep_stat.get("total_waypoints") or 0)
    done_wp = max(0, int(ep_stat.get("waypoints_completed") or 0))
    start_d = _as_float(ep_stat.get("start_dist_goal_m"), 0.0)
    last_d = _as_float(ep_stat.get("last_dist_goal_m"), start_d)
    local = 0.0
    if start_d > 1e-3:
        local = max(0.0, min(0.99, 1.0 - (last_d / start_d)))
    if total_wp > 0:
        frac = min(1.0, (done_wp + local) / float(total_wp))
        return round(100.0 * frac, 1)
    return round(100.0 * local, 1)


def _refresh_episode_metrics(ep_stat: Dict[str, Any]) -> None:
    steps = max(1, int(ep_stat.get("steps") or 0))
    ep_stat["mean_reward"] = round(_as_float(ep_stat.get("total_reward")) / steps, 4)
    ep_stat["mean_tracking_error_m"] = round(_as_float(ep_stat.get("sum_tracking_error_m")) / steps, 3)
    ep_stat["mean_control_effort"] = round(_as_float(ep_stat.get("sum_control_effort")) / steps, 4)
    ep_stat["mean_power_w"] = round(_as_float(ep_stat.get("sum_power_w")) / steps, 2)
    ep_stat["completion_pct"] = episode_completion_pct(ep_stat)
    ep_stat["success"] = bool(ep_stat.get("success") or ep_stat.get("task_completed"))

_V2_REQUIRED_FIELDS = (
    "schema_version",
    "env_id",
    "sim_time_s",
    "dt_s",
    "timestamp",
    "task",
    "next_obs",
    "done",
    "terminated",
    "truncated",
    "position",
    "velocity",
    "quaternion",
    "angular_velocity",
    "actuator_outputs",
    "motor_rpms",
    "lidar_ranges",
    "min_lidar_m",
    "dist_goal_m",
    "power_w",
    "sensors",
    "contacts",
    "events",
    "domain_randomization",
)


def _is_finite_seq(seq: Any) -> Tuple[bool, Optional[np.ndarray]]:
    if not isinstance(seq, (list, tuple, np.ndarray)):
        return False, None
    try:
        arr = np.asarray(seq, dtype=np.float64)
    except Exception:
        return False, None
    if arr.ndim != 1 or arr.size == 0:
        return False, None
    if not np.all(np.isfinite(arr)):
        return False, arr
    return True, arr


def validate_dataset_integrity(
    rows_or_path: Union[str, Path, Iterable[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Validate transition schema, finite numerics, contiguous episode steps, and next_obs continuity."""
    errors: List[str] = []
    warnings: List[str] = []
    rows: List[Dict[str, Any]] = []

    if isinstance(rows_or_path, (str, Path)):
        path = Path(rows_or_path)
        if not path.exists():
            return {
                "valid": False,
                "total_transitions": 0,
                "episodes": 0,
                "env_ids": [],
                "obs_dim": None,
                "action_dim": None,
                "schema_versions": [],
                "errors": [f"Dataset file not found: {path}"],
                "warnings": [],
            }
        try:
            with path.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, start=1):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                        if isinstance(rec, dict):
                            rows.append(rec)
                        else:
                            errors.append(f"Line {line_no}: expected JSON object")
                    except Exception as exc:
                        errors.append(f"Line {line_no}: invalid JSON ({exc})")
        except OSError as exc:
            return {
                "valid": False,
                "total_transitions": 0,
                "episodes": 0,
                "env_ids": [],
                "obs_dim": None,
                "action_dim": None,
                "schema_versions": [],
                "errors": [f"Failed reading dataset file: {exc}"],
                "warnings": [],
            }
    else:
        for item in rows_or_path:
            if isinstance(item, dict):
                rows.append(item)
            else:
                errors.append("Encountered non-dict transition record")

    if not rows:
        if not errors:
            errors.append("Dataset is empty (0 transitions)")
        return {
            "valid": False,
            "total_transitions": 0,
            "episodes": 0,
            "env_ids": [],
            "obs_dim": None,
            "action_dim": None,
            "schema_versions": [],
            "errors": errors,
            "warnings": warnings,
        }

    obs_dim: Optional[int] = None
    action_dim: Optional[int] = None
    groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)

    for idx, rec in enumerate(rows):
        missing_core = [k for k in _CORE_REQUIRED_FIELDS if k not in rec]
        if missing_core:
            errors.append(f"Row {idx}: missing core fields {missing_core}")

        is_v2 = str(rec.get("schema_version", "")) == "2.0"
        if is_v2:
            missing_v2 = [k for k in _V2_REQUIRED_FIELDS if k not in rec]
            if missing_v2:
                errors.append(f"Row {idx}: missing v2.0 fields {missing_v2}")

        ok_obs, obs_arr = _is_finite_seq(rec.get("obs"))
        if not ok_obs or obs_arr is None:
            errors.append(f"Row {idx}: invalid or non-finite 'obs'")
        else:
            if obs_dim is None:
                obs_dim = int(obs_arr.shape[0])
            elif int(obs_arr.shape[0]) != obs_dim:
                errors.append(
                    f"Row {idx}: obs dim {obs_arr.shape[0]} != expected {obs_dim}"
                )

        ok_act, act_arr = _is_finite_seq(rec.get("action"))
        if not ok_act or act_arr is None:
            errors.append(f"Row {idx}: invalid or non-finite 'action'")
        else:
            if action_dim is None:
                action_dim = int(act_arr.shape[0])
            elif int(act_arr.shape[0]) != action_dim:
                errors.append(
                    f"Row {idx}: action dim {act_arr.shape[0]} != expected {action_dim}"
                )

        if "next_obs" in rec:
            ok_nobs, nobs_arr = _is_finite_seq(rec.get("next_obs"))
            if not ok_nobs or nobs_arr is None:
                errors.append(f"Row {idx}: invalid or non-finite 'next_obs'")
            elif obs_dim is not None and int(nobs_arr.shape[0]) != obs_dim:
                errors.append(
                    f"Row {idx}: next_obs dim {nobs_arr.shape[0]} != expected {obs_dim}"
                )

        for scalar_k in ("reward", "min_lidar_m", "dist_goal_m", "power_w", "sim_time_s", "dt_s"):
            if scalar_k in rec and rec[scalar_k] is not None:
                try:
                    val = float(rec[scalar_k])
                    if not np.isfinite(val):
                        errors.append(f"Row {idx}: non-finite '{scalar_k}'")
                except Exception:
                    errors.append(f"Row {idx}: non-numeric '{scalar_k}'")

        for vec_k in ("position", "velocity", "quaternion", "angular_velocity"):
            if vec_k in rec and rec[vec_k] is not None:
                ok_v, _ = _is_finite_seq(rec[vec_k])
                if not ok_v:
                    errors.append(f"Row {idx}: invalid or non-finite '{vec_k}'")

        if "domain_context" in rec and rec["domain_context"] is not None and not isinstance(rec["domain_context"], dict):
            errors.append(f"Row {idx}: 'domain_context' must be a dict when present")

        env_id = int(rec.get("env_id", 0))
        ep = int(rec.get("episode", 0))
        groups[(env_id, ep)].append(rec)

    for (env_id, ep), ep_rows in sorted(groups.items()):
        ep_rows.sort(key=lambda r: int(r.get("episode_step", 0)))
        ep_steps = [int(r.get("episode_step", 0)) for r in ep_rows]
        if ep_steps and ep_steps[0] > 1:
            warnings.append(
                f"(env_id={env_id}, episode={ep}): starts at episode_step={ep_steps[0]}"
            )

        for k in range(len(ep_rows) - 1):
            r0 = ep_rows[k]
            r1 = ep_rows[k + 1]
            s0 = ep_steps[k]
            s1 = ep_steps[k + 1]
            if s1 == s0:
                errors.append(
                    f"(env_id={env_id}, episode={ep}): duplicate episode_step {s0}"
                )
            elif s1 != s0 + 1:
                errors.append(
                    f"(env_id={env_id}, episode={ep}): non-contiguous episode_step {s0} -> {s1}"
                )

            if "sim_time_s" in r0 and "sim_time_s" in r1:
                t0 = float(r0["sim_time_s"])
                t1 = float(r1["sim_time_s"])
                dt_s = float(r1.get("dt_s", r0.get("dt_s", 1.0 / 30.0)))
                if t1 <= t0:
                    errors.append(
                        f"(env_id={env_id}, episode={ep}, step={s0}): non-increasing sim_time_s {t0} -> {t1}"
                    )
                elif abs((t1 - t0) - dt_s) > 0.01:
                    errors.append(
                        f"(env_id={env_id}, episode={ep}, step={s0}): sim_time_s jump {t0} -> {t1} (dt={dt_s})"
                    )

            if not bool(r0.get("done", False)) and "next_obs" in r0 and "obs" in r1:
                n0 = np.asarray(r0["next_obs"], dtype=np.float64)
                o1 = np.asarray(r1["obs"], dtype=np.float64)
                if n0.shape == o1.shape and not np.allclose(n0, o1, atol=1e-4, rtol=1e-4):
                    max_diff = float(np.max(np.abs(n0 - o1)))
                    errors.append(
                        f"(env_id={env_id}, episode={ep}, step={s0}): next_obs != next obs (max_diff={max_diff:.6f})"
                    )

    return {
        "valid": len(errors) == 0,
        "total_transitions": len(rows),
        "episodes": len(groups),
        "env_ids": sorted({int(r.get("env_id", 0)) for r in rows}),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "schema_versions": sorted({str(r.get("schema_version", "1.0")) for r in rows}),
        "errors": errors,
        "warnings": warnings,
    }


class DatasetPipeline:
    """Thread-safe ring buffer + persistent JSONL store queryable anytime during or after RL."""

    def __init__(self, jsonl_path: Optional[Path] = None, exports_dir: Optional[Path] = None, max_memory: int = 50000) -> None:
        self.jsonl_path = jsonl_path or LIVE_SESSION_FILE
        self.exports_dir = exports_dir or EXPORTS_DIR
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._rows: Deque[Dict[str, Any]] = deque(maxlen=max_memory)
        self._pending_disk: List[str] = []
        self._total_count: int = 0
        self._human_count: int = 0
        self._ai_count: int = 0
        self._crash_count: int = 0
        self._reward_sum: float = 0.0
        self._reward_count: int = 0
        self._chart_ring: Deque[Dict[str, Any]] = deque(maxlen=300)
        self._episodes: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.jsonl_path.exists():
            return
        try:
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                        if isinstance(rec, dict):
                            self._index_row(rec, append_disk=False)
                    except Exception:
                        continue
        except OSError:
            return

    def _index_row(self, rec: Dict[str, Any], append_disk: bool = True) -> None:
        rec = dict(rec)
        rec.setdefault("index", self._total_count)
        self._rows.append(rec)
        self._total_count += 1
        src = str(rec.get("control_source", "ai_policy"))
        if src == "human_override":
            self._human_count += 1
        elif src == "ai_policy":
            self._ai_count += 1
        if rec.get("crashed"):
            self._crash_count += 1

        env_id = int(rec.get("env_id", 0))
        ep = int(rec.get("episode", 0))
        ep_key = (env_id, ep)
        ep_stat = self._episodes.get(ep_key)
        rew = _as_float(rec.get("reward"), 0.0)
        self._reward_sum += rew
        self._reward_count += 1
        min_l = float(rec.get("min_lidar_m", 25.0))
        dt_s = float(rec.get("dt_s", 1.0 / 30.0))
        dist_goal = _as_float(rec.get("dist_goal_m"), 0.0)
        power_w = _as_float(rec.get("power_w"), 0.0)
        effort = _action_l2(rec.get("action"))
        waypoints_completed = int(rec.get("waypoints_completed") or 0)
        total_waypoints = int(rec.get("total_waypoints") or 0)
        task_completed = bool(rec.get("task_completed"))
        if ep_stat is None:
            ep_stat = {
                "env_id": env_id,
                "episode": ep,
                "steps": 0,
                "total_reward": 0.0,
                "crashed": False,
                "crash_reason": "",
                "human_steps": 0,
                "min_lidar_m": min_l,
                "duration_s": 0.0,
                "success": False,
                "task_completed": False,
                "waypoints_completed": 0,
                "total_waypoints": total_waypoints,
                "start_dist_goal_m": dist_goal,
                "last_dist_goal_m": dist_goal,
                "min_dist_goal_m": dist_goal,
                "sum_tracking_error_m": 0.0,
                "sum_control_effort": 0.0,
                "sum_power_w": 0.0,
                "violation_count": 0,
                "completion_pct": 0.0,
            }
            self._episodes[ep_key] = ep_stat
        prev_wp = int(ep_stat.get("waypoints_completed") or 0)
        ep_stat["steps"] += 1
        ep_stat["total_reward"] = round(ep_stat["total_reward"] + rew, 4)
        if src == "human_override":
            ep_stat["human_steps"] += 1
        if min_l < ep_stat["min_lidar_m"]:
            ep_stat["min_lidar_m"] = round(min_l, 3)
        if rec.get("crashed"):
            ep_stat["crashed"] = True
            ep_stat["crash_reason"] = str(rec.get("crash_reason", ""))
        if rec.get("in_water"):
            ep_stat["in_water"] = True
        ep_stat["duration_s"] = round(ep_stat["steps"] * dt_s, 2)
        ep_stat["last_dist_goal_m"] = round(dist_goal, 3)
        ep_stat["min_dist_goal_m"] = round(min(_as_float(ep_stat.get("min_dist_goal_m"), dist_goal), dist_goal), 3)
        ep_stat["sum_tracking_error_m"] = _as_float(ep_stat.get("sum_tracking_error_m")) + dist_goal
        ep_stat["sum_control_effort"] = _as_float(ep_stat.get("sum_control_effort")) + effort
        ep_stat["sum_power_w"] = _as_float(ep_stat.get("sum_power_w")) + power_w
        if total_waypoints > 0:
            ep_stat["total_waypoints"] = total_waypoints
        if waypoints_completed > prev_wp:
            ep_stat["waypoints_completed"] = waypoints_completed
            ep_stat["start_dist_goal_m"] = dist_goal
        elif waypoints_completed > int(ep_stat.get("waypoints_completed") or 0):
            ep_stat["waypoints_completed"] = waypoints_completed
        if task_completed:
            ep_stat["task_completed"] = True
            ep_stat["success"] = True
        violated = bool(rec.get("crashed") or rec.get("in_water") or min_l < _LIDAR_VIOLATION_M)
        if violated:
            ep_stat["violation_count"] = int(ep_stat.get("violation_count") or 0) + 1
        _refresh_episode_metrics(ep_stat)

        self._chart_ring.append({
            "step": int(rec.get("step", self._total_count) or 0),
            "episode": ep,
            "episode_step": int(rec.get("episode_step", ep_stat["steps"]) or 0),
            "reward": round(rew, 5),
            "episode_reward": round(_as_float(rec.get("episode_reward", ep_stat["total_reward"])), 4),
            "dist_goal_m": round(dist_goal, 3),
            "control_effort": round(effort, 4),
            "policy_loss": round(_as_float(rec.get("policy_loss"), 0.0), 6),
            "value_loss": round(_as_float(rec.get("value_loss"), 0.0), 6),
            "bc_loss": round(_as_float(rec.get("bc_loss"), 0.0), 6),
            "user_data_loss": round(_as_float(rec.get("user_data_loss"), 0.0), 6),
            "completion_pct": round(_as_float(ep_stat.get("completion_pct"), 0.0), 1),
            "control_source": src,
        })

        if append_disk:
            self._pending_disk.append(json.dumps(rec))
            if len(self._pending_disk) >= 32:
                self._flush_unlocked()

    def _flush_unlocked(self, *, strict: bool = False) -> None:
        if not self._pending_disk:
            return
        try:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(self._pending_disk) + "\n")
                if strict:
                    f.flush()
                    os.fsync(f.fileno())
            self._pending_disk.clear()
        except OSError:
            if strict:
                raise

    def record(self, transition: Dict[str, Any]) -> None:
        with self._lock:
            self._index_row(transition, append_disk=True)

    def flush(self, *, strict: bool = False) -> None:
        with self._lock:
            self._flush_unlocked(strict=strict)

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            self._rows.clear()
            self._pending_disk.clear()
            self._total_count = 0
            self._human_count = 0
            self._ai_count = 0
            self._crash_count = 0
            self._reward_sum = 0.0
            self._reward_count = 0
            self._chart_ring.clear()
            self._episodes.clear()
            if self.jsonl_path.exists():
                try:
                    self.jsonl_path.unlink()
                except OSError:
                    self.jsonl_path.write_text("", encoding="utf-8")
        return {"ok": True, "total_transitions": 0}

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            self._flush_unlocked()
            size = self.jsonl_path.stat().st_size if self.jsonl_path.exists() else 0
            episodes = [self._episodes[k] for k in sorted(self._episodes.keys())]
            ep_totals = [_as_float(e.get("total_reward")) for e in episodes]
            completions = [_as_float(e.get("completion_pct")) for e in episodes]
            tracking = [_as_float(e.get("mean_tracking_error_m")) for e in episodes]
            efforts = [_as_float(e.get("mean_control_effort")) for e in episodes]
            successes = sum(1 for e in episodes if e.get("success"))
            violations = sum(int(e.get("violation_count") or 0) for e in episodes)
            reward_sum = self._reward_sum
            reward_n = self._reward_count
            fields = sorted(self._rows[-1].keys()) if self._rows else [
                "index", "step", "episode", "episode_step", "timestamp", "control_source",
                "reward", "action", "obs", "position", "velocity", "quaternion",
                "angular_velocity", "lidar_ranges", "min_lidar_m", "crashed", "in_water", "power_w",
                "domain_context",
            ]
            current = dict(episodes[-1]) if episodes else None
            n_ep = max(1, len(episodes))
            return {
                "total_transitions": self._total_count,
                "human_transitions": self._human_count,
                "ai_transitions": self._ai_count,
                "episodes": len(self._episodes),
                "avg_reward": round(reward_sum / max(1, reward_n), 4) if reward_n else 0.0,
                "avg_episode_reward": round(sum(ep_totals) / max(1, len(ep_totals)), 4) if ep_totals else 0.0,
                "crash_count": self._crash_count,
                "success_count": successes,
                "success_rate": round(successes / n_ep, 4) if episodes else 0.0,
                "avg_completion_pct": round(sum(completions) / n_ep, 2) if episodes else 0.0,
                "avg_tracking_error_m": round(sum(tracking) / n_ep, 3) if episodes else 0.0,
                "avg_control_effort": round(sum(efforts) / n_ep, 4) if episodes else 0.0,
                "violation_count": violations,
                "current_episode": current,
                "dataset_path": str(self.jsonl_path),
                "size_bytes": int(size),
                "available_fields": fields,
            }

    def list_episodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            out: List[Dict[str, Any]] = []
            for k in sorted(self._episodes.keys()):
                item = dict(self._episodes[k])
                _refresh_episode_metrics(item)
                out.append(item)
            return out

    def check_integrity(self) -> Dict[str, Any]:
        with self._lock:
            self._flush_unlocked()
            spilled = self._total_count > len(self._rows) and self.jsonl_path.exists()
            path = self.jsonl_path
            rows = None if spilled else list(self._rows)
        # Validate outside the dataset lock so training record()/flush()/stop() stay responsive.
        if spilled:
            return validate_dataset_integrity(path)
        return validate_dataset_integrity(rows or [])

    def _filter_rows(
        self,
        source: str = "all",
        episode: Optional[int] = None,
        env_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        rows = list(self._rows)
        if source and source != "all":
            rows = [r for r in rows if r.get("control_source") == source]
        if episode is not None:
            rows = [r for r in rows if int(r.get("episode", -1)) == int(episode)]
        if env_id is not None:
            rows = [r for r in rows if int(r.get("env_id", 0)) == int(env_id)]
        return rows

    def get_chart_points(self, limit: int = 240) -> List[Dict[str, Any]]:
        lim = max(1, min(300, int(limit)))
        with self._lock:
            n = len(self._chart_ring)
            if n <= lim:
                return list(self._chart_ring)
            out: List[Dict[str, Any]] = []
            it = reversed(self._chart_ring)
            for _ in range(lim):
                out.append(next(it))
            out.reverse()
            return out

    def query_transitions(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        source: str = "all",
        episode: Optional[int] = None,
        env_id: Optional[int] = None,
        tail: bool = False,
    ) -> Dict[str, Any]:
        limit = max(1, min(1000, int(limit)))
        offset = max(0, int(offset))
        with self._lock:
            if tail and (not source or source == "all") and episode is None and env_id is None:
                total = len(self._rows)
                page_rev: List[Dict[str, Any]] = []
                it = reversed(self._rows)
                # Skip `offset` newest rows, then collect up to `limit`
                skipped = 0
                for row in it:
                    if skipped < offset:
                        skipped += 1
                        continue
                    page_rev.append(row)
                    if len(page_rev) >= limit:
                        break
                page_rev.reverse()
                return {
                    "rows": page_rev,
                    "transitions": page_rev,
                    "total": total,
                    "limit": limit,
                    "offset": offset,
                    "tail": True,
                }
            filtered = self._filter_rows(source=source, episode=episode, env_id=env_id)
            total = len(filtered)
            if tail:
                end = max(0, total - offset)
                start = max(0, end - limit)
                page = filtered[start:end]
            else:
                page = filtered[offset : offset + limit]
            return {
                "rows": page,
                "transitions": page,
                "total": total,
                "limit": limit,
                "offset": offset,
                "tail": bool(tail),
            }

    def export(self, cfg: ExportConfig) -> Dict[str, Any]:
        with self._lock:
            self._flush_unlocked()
            src = "human_override" if cfg.include_human_only else "all"
            raw_rows = self._filter_rows(source=src, episode=cfg.episode)
            episodes_snap = [dict(self._episodes[k]) for k in sorted(self._episodes.keys())]

        processed: List[Dict[str, Any]] = []
        selected_fields = set(cfg.fields) if cfg.fields else None
        for r in raw_rows:
            item: Dict[str, Any] = {}
            for k, v in r.items():
                if not cfg.include_lidar and k == "lidar_ranges":
                    continue
                if selected_fields is not None and k not in selected_fields:
                    continue
                item[k] = v
            processed.append(item)
        processed = _apply_custom_mapping(processed, cfg.custom_mapping_json)

        prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", cfg.filename_prefix or "dronelab_dataset")
        ts = int(time.time())
        fmt = cfg.format.lower()

        if fmt == "jsonl":
            filename = f"{prefix}_{ts}.jsonl"
            out_path = self.exports_dir / filename
            out_path.write_text("\n".join(json.dumps(r) for r in processed) + ("\n" if processed else ""), encoding="utf-8")

        elif fmt == "csv":
            filename = f"{prefix}_{ts}.csv"
            out_path = self.exports_dir / filename
            all_keys = sorted({k for r in processed for k in r.keys()}) or ["step", "episode", "reward", "control_source"]
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=all_keys)
                writer.writeheader()
                for r in processed:
                    writer.writerow({k: _flatten_value(r.get(k)) for k in all_keys})

        elif fmt == "parquet":
            filename = f"{prefix}_{ts}.parquet"
            out_path = self.exports_dir / filename
            table = self._to_arrow_table(processed)
            pq.write_table(table, out_path)

        elif fmt == "npz":
            filename = f"{prefix}_{ts}.npz"
            out_path = self.exports_dir / filename
            if processed:
                obs_list = [np.asarray(r["obs"], dtype=np.float32) for r in processed if "obs" in r and isinstance(r["obs"], list)]
                nobs_list = [np.asarray(r["next_obs"], dtype=np.float32) for r in processed if "next_obs" in r and isinstance(r["next_obs"], list)]
                act_list = [np.asarray(r["action"], dtype=np.float32) for r in processed if "action" in r and isinstance(r["action"], list)]
                arrays: Dict[str, np.ndarray] = {
                    "reward": np.asarray([float(r.get("reward", 0.0)) for r in processed], dtype=np.float32),
                    "episode": np.asarray([int(r.get("episode", 0)) for r in processed], dtype=np.int32),
                    "env_id": np.asarray([int(r.get("env_id", 0)) for r in processed], dtype=np.int32),
                    "step": np.asarray([int(r.get("step", 0)) for r in processed], dtype=np.int32),
                    "crashed": np.asarray([bool(r.get("crashed", False)) for r in processed], dtype=np.bool_),
                    "done": np.asarray([bool(r.get("done", r.get("crashed", False))) for r in processed], dtype=np.bool_),
                    "control_source": np.asarray([str(r.get("control_source", "")) for r in processed]),
                }
                if obs_list and len({a.shape for a in obs_list}) == 1:
                    arrays["obs"] = np.stack(obs_list, axis=0)
                if nobs_list and len(nobs_list) == len(processed) and len({a.shape for a in nobs_list}) == 1:
                    arrays["next_obs"] = np.stack(nobs_list, axis=0)
                if act_list and len({a.shape for a in act_list}) == 1:
                    arrays["action"] = np.stack(act_list, axis=0)
            else:
                arrays = {
                    "reward": np.zeros((0,), dtype=np.float32),
                    "episode": np.zeros((0,), dtype=np.int32),
                    "step": np.zeros((0,), dtype=np.int32),
                }
            np.savez_compressed(out_path, **arrays)

        elif fmt == "lerobot_zip":
            filename = f"{prefix}_{ts}_lerobot.zip"
            out_path = self.exports_dir / filename
            info = {
                "codebase_version": "dronelab-lerobot-v1",
                "fps": 30,
                "total_episodes": len(episodes_snap),
                "total_frames": len(processed),
                "features": sorted({k for r in processed for k in r.keys()}),
                "include_lidar": cfg.include_lidar,
                "include_human_only": cfg.include_human_only,
            }
            pq_buf = io.BytesIO()
            pq.write_table(self._to_arrow_table(processed), pq_buf)
            with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("meta/info.json", json.dumps(info, indent=2))
                zf.writestr(
                    "meta/episodes.jsonl",
                    "\n".join(json.dumps(e) for e in episodes_snap) + ("\n" if episodes_snap else ""),
                )
                zf.writestr("data/transitions.parquet", pq_buf.getvalue())
                zf.writestr(
                    "data/transitions.jsonl",
                    "\n".join(json.dumps(r) for r in processed) + ("\n" if processed else ""),
                )
                zf.writestr(
                    "README.md",
                    "# DroneLab LeRobot Export\n\nContains `meta/info.json`, `meta/episodes.jsonl`, `data/transitions.parquet`, and `data/transitions.jsonl`.\n",
                )
        else:
            raise ValueError(f"Unsupported export format: {cfg.format}")

        return {
            "ok": True,
            "filename": filename,
            "format": fmt,
            "rows": len(processed),
            "size_bytes": int(out_path.stat().st_size),
            "download_url": f"/api/dataset/download/{filename}",
            "path": str(out_path),
        }

    def _to_arrow_table(self, rows: List[Dict[str, Any]]) -> pa.Table:
        if not rows:
            return pa.table({
                "step": pa.array([], type=pa.int64()),
                "episode": pa.array([], type=pa.int64()),
                "reward": pa.array([], type=pa.float64()),
                "control_source": pa.array([], type=pa.string()),
            })
        keys = sorted({k for r in rows for k in r.keys()})
        cols: Dict[str, Any] = {}
        for k in keys:
            vals = [r.get(k) for r in rows]
            if all(v is None or isinstance(v, bool) for v in vals):
                cols[k] = pa.array([bool(v) if v is not None else False for v in vals], type=pa.bool_())
            elif all(v is None or (isinstance(v, int) and not isinstance(v, bool)) for v in vals):
                cols[k] = pa.array([int(v) if v is not None else 0 for v in vals], type=pa.int64())
            elif all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in vals):
                cols[k] = pa.array([float(v) if v is not None else 0.0 for v in vals], type=pa.float64())
            else:
                cols[k] = pa.array([_flatten_value(v) for v in vals], type=pa.string())
        return pa.table(cols)

    def resolve_export_file(self, filename: str) -> Path:
        clean = Path(filename).name
        target = (self.exports_dir / clean).resolve()
        if not target.is_relative_to(self.exports_dir.resolve()) or not target.exists():
            raise FileNotFoundError(f"Export file not found: {clean}")
        return target
