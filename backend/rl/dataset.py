"""Thread-safe live RL transition DatasetPipeline with 5-format export."""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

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
        self._episodes: Dict[int, Dict[str, Any]] = {}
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

        ep = int(rec.get("episode", 0))
        ep_stat = self._episodes.get(ep)
        rew = float(rec.get("reward", 0.0))
        min_l = float(rec.get("min_lidar_m", 25.0))
        if ep_stat is None:
            ep_stat = {
                "episode": ep,
                "steps": 0,
                "total_reward": 0.0,
                "crashed": False,
                "crash_reason": "",
                "human_steps": 0,
                "min_lidar_m": min_l,
                "duration_s": 0.0,
            }
            self._episodes[ep] = ep_stat
        ep_stat["steps"] += 1
        ep_stat["total_reward"] = round(ep_stat["total_reward"] + rew, 4)
        ep_stat["mean_reward"] = round(ep_stat["total_reward"] / max(1, ep_stat["steps"]), 4)
        if src == "human_override":
            ep_stat["human_steps"] += 1
        if min_l < ep_stat["min_lidar_m"]:
            ep_stat["min_lidar_m"] = round(min_l, 3)
        if rec.get("crashed"):
            ep_stat["crashed"] = True
            ep_stat["crash_reason"] = str(rec.get("crash_reason", ""))
        ep_stat["duration_s"] = round(ep_stat["steps"] / 30.0, 2)

        if append_disk:
            self._pending_disk.append(json.dumps(rec))
            if len(self._pending_disk) >= 32:
                self._flush_unlocked()

    def _flush_unlocked(self) -> None:
        if not self._pending_disk:
            return
        try:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(self._pending_disk) + "\n")
            self._pending_disk.clear()
        except OSError:
            pass

    def record(self, transition: Dict[str, Any]) -> None:
        with self._lock:
            self._index_row(transition, append_disk=True)

    def flush(self) -> None:
        with self._lock:
            self._flush_unlocked()

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            self._rows.clear()
            self._pending_disk.clear()
            self._total_count = 0
            self._human_count = 0
            self._ai_count = 0
            self._crash_count = 0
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
            ep_totals = [e["total_reward"] for e in self._episodes.values()]
            all_rews = [float(r.get("reward", 0.0)) for r in self._rows]
            fields = sorted(self._rows[-1].keys()) if self._rows else [
                "index", "step", "episode", "episode_step", "timestamp", "control_source",
                "reward", "action", "obs", "position", "velocity", "quaternion",
                "angular_velocity", "lidar_ranges", "min_lidar_m", "crashed", "in_water", "power_w",
            ]
            return {
                "total_transitions": self._total_count,
                "human_transitions": self._human_count,
                "ai_transitions": self._ai_count,
                "episodes": len(self._episodes),
                "avg_reward": round(sum(all_rews) / max(1, len(all_rews)), 4) if all_rews else 0.0,
                "avg_episode_reward": round(sum(ep_totals) / max(1, len(ep_totals)), 4) if ep_totals else 0.0,
                "crash_count": self._crash_count,
                "dataset_path": str(self.jsonl_path),
                "size_bytes": int(size),
                "available_fields": fields,
            }

    def list_episodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(self._episodes[k]) for k in sorted(self._episodes.keys())]

    def _filter_rows(self, source: str = "all", episode: Optional[int] = None) -> List[Dict[str, Any]]:
        rows = list(self._rows)
        if source and source != "all":
            rows = [r for r in rows if r.get("control_source") == source]
        if episode is not None:
            rows = [r for r in rows if int(r.get("episode", -1)) == int(episode)]
        return rows

    def query_transitions(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        source: str = "all",
        episode: Optional[int] = None,
    ) -> Dict[str, Any]:
        limit = max(1, min(1000, int(limit)))
        offset = max(0, int(offset))
        with self._lock:
            filtered = self._filter_rows(source=source, episode=episode)
            total = len(filtered)
            page = filtered[offset : offset + limit]
            return {
                "rows": page,
                "transitions": page,
                "total": total,
                "limit": limit,
                "offset": offset,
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
                act_list = [np.asarray(r["action"], dtype=np.float32) for r in processed if "action" in r and isinstance(r["action"], list)]
                arrays: Dict[str, np.ndarray] = {
                    "reward": np.asarray([float(r.get("reward", 0.0)) for r in processed], dtype=np.float32),
                    "episode": np.asarray([int(r.get("episode", 0)) for r in processed], dtype=np.int32),
                    "step": np.asarray([int(r.get("step", 0)) for r in processed], dtype=np.int32),
                    "crashed": np.asarray([bool(r.get("crashed", False)) for r in processed], dtype=np.bool_),
                    "control_source": np.asarray([str(r.get("control_source", "")) for r in processed]),
                }
                if obs_list and len({a.shape for a in obs_list}) == 1:
                    arrays["obs"] = np.stack(obs_list, axis=0)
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
            elif all(v is None or isinstance(v, int) for v in vals):
                cols[k] = pa.array([int(v) if v is not None else 0 for v in vals], type=pa.int64())
            elif all(v is None or isinstance(v, (int, float)) for v in vals):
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
