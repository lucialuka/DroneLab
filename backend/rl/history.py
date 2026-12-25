"""Persistent 5-slot simulation run history store.

Saves each run's robot, environment, RL config, metrics curve, user dataset refs,
and model checkpoint under `<root_dir>/entries/<run_id>/`, strictly enforcing
`len(entries) <= max_entries` (default 5) on both index and disk.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from backend.config import RUNS_DIR

DEFAULT_HISTORY_DIR = RUNS_DIR / "history"


def _sanitize_run_id(run_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", str(run_id or "").strip())
    clean = clean.strip("._")
    if not clean or ".." in clean:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return clean


def _to_plain_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return dict(obj)
    return {}


class SimulationHistoryStore:
    """Thread-safe persistent history keeping strictly the newest `max_entries` runs."""

    def __init__(self, root_dir: Optional[Path] = None, max_entries: int = 5) -> None:
        self.root_dir = Path(root_dir or DEFAULT_HISTORY_DIR).resolve()
        self.entries_dir = (self.root_dir / "entries").resolve()
        self.index_path = (self.root_dir / "index.json").resolve()
        self.max_entries = max(1, int(max_entries))
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._seq = 0

    def _entry_dir(self, run_id: str) -> Path:
        clean = _sanitize_run_id(run_id)
        target = (self.entries_dir / clean).resolve()
        if not target.is_relative_to(self.entries_dir):
            raise ValueError(f"Invalid run_id path: {run_id!r}")
        return target

    def _read_index_unlocked(self) -> List[Dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [x for x in data if isinstance(x, dict) and x.get("run_id")]
        except Exception:
            return []
        return []

    def _write_index_unlocked(self, entries: List[Dict[str, Any]]) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.root_dir / "index.json.tmp"
        tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def _prune_unlocked(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Deduplicate by run_id keeping the entry with newest (updated_at, _seq)
        dedup: Dict[str, Dict[str, Any]] = {}
        for item in entries:
            rid = str(item.get("run_id", ""))
            if not rid:
                continue
            prev = dedup.get(rid)
            if prev is None or (
                float(item.get("updated_at", 0.0)),
                int(item.get("_seq", 0)),
            ) >= (
                float(prev.get("updated_at", 0.0)),
                int(prev.get("_seq", 0)),
            ):
                dedup[rid] = item

        ordered = sorted(
            dedup.values(),
            key=lambda e: (float(e.get("updated_at", 0.0)), int(e.get("_seq", 0))),
            reverse=True,
        )
        kept = ordered[: self.max_entries]
        dropped = ordered[self.max_entries :]
        kept_ids = {str(e["run_id"]) for e in kept}

        for item in dropped:
            rid = str(item.get("run_id", ""))
            if rid and rid not in kept_ids:
                try:
                    d = self._entry_dir(rid)
                    if d.exists():
                        shutil.rmtree(d, ignore_errors=True)
                except ValueError:
                    continue

        # Also sweep orphaned entry folders so disk always respects max_entries
        if self.entries_dir.exists():
            for child in self.entries_dir.iterdir():
                if child.is_dir() and child.name not in kept_ids:
                    shutil.rmtree(child, ignore_errors=True)

        return kept

    def save_run(
        self,
        run_id: str,
        robot: Any,
        env: Any,
        rl_config: Any,
        checkpoint_bytes_or_path: Optional[Union[bytes, bytearray, str, Path]] = None,
        stats: Optional[Dict[str, Any]] = None,
        metrics_curve: Optional[Sequence[Dict[str, Any]]] = None,
        user_datasets: Optional[Sequence[Dict[str, Any]]] = None,
        reason: str = "stop",
    ) -> Dict[str, Any]:
        rid = _sanitize_run_id(run_id)
        robot_dict = _to_plain_dict(robot)
        env_dict = _to_plain_dict(env)
        cfg_dict = _to_plain_dict(rl_config)
        st = dict(stats or {})
        curve = list(metrics_curve or [])
        uds = list(user_datasets or [])

        now = time.time()
        with self._lock:
            self._seq += 1
            seq_val = self._seq
            entries = self._read_index_unlocked()
            prev = next((e for e in entries if str(e.get("run_id")) == rid), None)
            created_at = float(prev.get("created_at", now)) if prev else now

            entry_dir = self._entry_dir(rid)
            entry_dir.mkdir(parents=True, exist_ok=True)

            (entry_dir / "robot.json").write_text(json.dumps(robot_dict, indent=2), encoding="utf-8")
            (entry_dir / "env.json").write_text(json.dumps(env_dict, indent=2), encoding="utf-8")
            (entry_dir / "rl_config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
            (entry_dir / "metrics_curve.json").write_text(json.dumps(curve), encoding="utf-8")

            has_checkpoint = False
            ckpt_dest = entry_dir / "model_checkpoint.pt"
            if checkpoint_bytes_or_path is not None:
                if isinstance(checkpoint_bytes_or_path, (bytes, bytearray)):
                    ckpt_dest.write_bytes(bytes(checkpoint_bytes_or_path))
                    has_checkpoint = True
                else:
                    src = Path(checkpoint_bytes_or_path)
                    if src.is_file():
                        shutil.copy2(src, ckpt_dest)
                        has_checkpoint = True
            elif ckpt_dest.is_file():
                has_checkpoint = True

            # Downsample compact metrics preview (up to 40 reward points)
            if len(curve) > 40:
                stride = max(1, len(curve) // 40)
                preview_pts = curve[::stride][-40:]
            else:
                preview_pts = curve
            metrics_preview = [
                {
                    "step": int(p.get("step", 0)),
                    "reward": round(float(p.get("reward", p.get("episode_reward", 0.0)) or 0.0), 4),
                    "user_data_loss": round(float(p.get("user_data_loss", 0.0) or 0.0), 5),
                }
                for p in preview_pts
                if isinstance(p, dict)
            ]

            robot_id = str(robot_dict.get("id", "unknown"))
            robot_name = str(robot_dict.get("name", robot_id))
            env_id = str(env_dict.get("id", "unknown"))
            env_name = str(env_dict.get("name", env_id))
            algo = str(cfg_dict.get("algorithm", "ppo"))
            policy_type = str(cfg_dict.get("policy_type", "edge_mlp"))
            label = str(st.get("label") or f"{robot_name} @ {env_name} ({algo.upper()})")

            meta: Dict[str, Any] = {
                "run_id": rid,
                "label": label,
                "robot_id": robot_id,
                "robot_name": robot_name,
                "env_id": env_id,
                "env_name": env_name,
                "algorithm": algo,
                "policy_type": policy_type,
                "steps": int(st.get("steps", st.get("step", 0)) or 0),
                "episodes": int(st.get("episodes", st.get("episode", 0)) or 0),
                "best_reward": round(float(st.get("best_reward", 0.0) or 0.0), 4),
                "avg_reward": round(float(st.get("avg_reward", 0.0) or 0.0), 4),
                "final_reward": round(float(st.get("final_reward", 0.0) or 0.0), 4),
                "has_checkpoint": has_checkpoint,
                "created_at": round(created_at, 6),
                "updated_at": round(now, 6),
                "reason": str(reason or "stop"),
                "user_datasets_count": int(st.get("user_datasets_count", len(uds))),
                "user_datasets": uds,
                "metrics_preview": metrics_preview,
                "_seq": seq_val,
            }
            (entry_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            entries.append(meta)
            pruned = self._prune_unlocked(entries)
            self._write_index_unlocked(pruned)

            return self._strip_internal(meta)

    def _strip_internal(self, item: Dict[str, Any], *, public: bool = False) -> Dict[str, Any]:
        out = {
            "run_id": item.get("run_id"),
            "label": item.get("label"),
            "robot_id": item.get("robot_id"),
            "robot_name": item.get("robot_name"),
            "env_id": item.get("env_id"),
            "env_name": item.get("env_name"),
            "algorithm": item.get("algorithm"),
            "policy_type": item.get("policy_type"),
            "steps": int(item.get("steps", 0) or 0),
            "episodes": int(item.get("episodes", 0) or 0),
            "best_reward": float(item.get("best_reward", 0.0) or 0.0),
            "avg_reward": float(item.get("avg_reward", 0.0) or 0.0),
            "final_reward": float(item.get("final_reward", 0.0) or 0.0),
            "has_checkpoint": bool(item.get("has_checkpoint", False)),
            "created_at": float(item.get("created_at", 0.0) or 0.0),
            "updated_at": float(item.get("updated_at", 0.0) or 0.0),
            "reason": str(item.get("reason", "stop")),
            "user_datasets_count": int(item.get("user_datasets_count", 0) or 0),
            "metrics_preview": list(item.get("metrics_preview") or []),
        }
        if public:
            # Ensure no absolute paths leak into public responses
            return out
        return out

    def count(self) -> int:
        with self._lock:
            return len(self._read_index_unlocked())

    def list_entries(self, public: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            entries = self._prune_unlocked(self._read_index_unlocked())
            return [self._strip_internal(e, public=public) for e in entries]

    def load_entry(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            entry_dir = self._entry_dir(run_id)
            meta_path = entry_dir / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"History entry not found: {run_id}")

            def _load_json(name: str, default: Any) -> Any:
                p = entry_dir / name
                if not p.is_file():
                    return default
                return json.loads(p.read_text(encoding="utf-8"))

            meta = _load_json("meta.json", {})
            ckpt_path = entry_dir / "model_checkpoint.pt"
            return {
                "meta": self._strip_internal(meta),
                "robot": _load_json("robot.json", {}),
                "env": _load_json("env.json", {}),
                "rl_config": _load_json("rl_config.json", {}),
                "metrics_curve": _load_json("metrics_curve.json", []),
                "user_datasets": list(meta.get("user_datasets") or []),
                "checkpoint_path": str(ckpt_path) if ckpt_path.is_file() else None,
            }

    def delete_entry(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            rid = _sanitize_run_id(run_id)
            entry_dir = self._entry_dir(rid)
            entries = self._read_index_unlocked()
            existed = entry_dir.exists() or any(str(e.get("run_id")) == rid for e in entries)
            if not existed:
                raise FileNotFoundError(f"History entry not found: {rid}")
            if entry_dir.exists():
                shutil.rmtree(entry_dir, ignore_errors=False)
            remaining = [e for e in entries if str(e.get("run_id")) != rid]
            self._write_index_unlocked(remaining)
        return {"ok": True, "deleted_run_id": rid}


__all__ = ["SimulationHistoryStore", "DEFAULT_HISTORY_DIR"]
