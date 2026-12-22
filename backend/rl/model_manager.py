"""Local model folder scanner and Hugging Face Hub search / snapshot download manager."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DRONELAB_HOME, MODELS_DIR

MODELS_CONFIG_FILE = DRONELAB_HOME / "models_config.json"
MODEL_EXTENSIONS = {".pt", ".pth", ".onnx", ".safetensors", ".bin", ".engine", ".tflite", ".hef", ".rknn"}


class ModelManager:
    """Scans DRONELAB_HOME/models + user-connected folders and integrates Hugging Face Hub."""

    def __init__(self, default_dir: Optional[Path] = None, config_file: Optional[Path] = None) -> None:
        self.default_dir = (default_dir or MODELS_DIR).resolve()
        self.default_dir.mkdir(parents=True, exist_ok=True)
        self.config_file = config_file or MODELS_CONFIG_FILE
        self._lock = threading.RLock()
        self._connected_folders: List[str] = self._load_folders()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def _load_folders(self) -> List[str]:
        if not self.config_file.exists():
            return []
        try:
            data = json.loads(self.config_file.read_text(encoding="utf-8"))
            folders = data.get("connected_folders", [])
            return [str(f) for f in folders if isinstance(f, str)]
        except Exception:
            return []

    def _save_folders(self) -> None:
        try:
            self.config_file.write_text(
                json.dumps({"connected_folders": self._connected_folders}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def connect_folder(self, folder_path: str) -> Dict[str, Any]:
        p = Path(folder_path).expanduser().resolve()
        if not p.exists() or not p.is_dir():
            return {"ok": False, "error": f"Folder does not exist or is not a directory: {folder_path}"}
        with self._lock:
            ps = str(p)
            if ps not in self._connected_folders and p != self.default_dir:
                self._connected_folders.append(ps)
                self._save_folders()
        listing = self.list_local_models()
        return {
            "ok": True,
            "folder": str(p),
            "connected_folders": listing["connected_folders"],
            "models": listing["models"],
            "count": len(listing["models"]),
        }

    def list_local_models(self) -> Dict[str, Any]:
        roots = [self.default_dir]
        with self._lock:
            for f in self._connected_folders:
                pf = Path(f)
                if pf.exists() and pf.is_dir() and pf.resolve() not in roots:
                    roots.append(pf.resolve())

        items: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for root in roots:
            try:
                for entry in root.rglob("*"):
                    if not entry.is_file():
                        continue
                    if entry.suffix.lower() not in MODEL_EXTENSIONS:
                        continue
                    # Limit scan depth roughly
                    try:
                        rel = entry.relative_to(root)
                        if len(rel.parts) > 4:
                            continue
                    except ValueError:
                        continue
                    key = str(entry.resolve())
                    if key in seen:
                        continue
                    seen.add(key)
                    st = entry.stat()
                    items.append({
                        "name": entry.name,
                        "path": key,
                        "size_bytes": int(st.st_size),
                        "format": entry.suffix.lower().lstrip("."),
                        "source_folder": str(root),
                        "modified_at": int(st.st_mtime),
                    })
            except OSError:
                continue
        items.sort(key=lambda x: x["modified_at"], reverse=True)
        hf_snapshots: List[Dict[str, Any]] = []
        seen_dirs: set[str] = set()
        for root in roots:
            try:
                for cfg_file in root.rglob("config.json"):
                    snap_dir = cfg_file.parent.resolve()
                    skey = str(snap_dir)
                    if skey in seen_dirs:
                        continue
                    try:
                        rel = snap_dir.relative_to(root)
                        if len(rel.parts) > 3:
                            continue
                    except ValueError:
                        continue
                    has_weights = any(
                        (snap_dir / wname).exists() or list(snap_dir.glob(wglob))
                        for wname, wglob in (
                            ("model.safetensors", "*.safetensors"),
                            ("pytorch_model.bin", "*.bin"),
                            ("adapter_model.safetensors", "*.safetensors"),
                        )
                    )
                    if not has_weights:
                        continue
                    seen_dirs.add(skey)
                    dir_name = snap_dir.name
                    repo_guess = dir_name.replace("__", "/") if "__" in dir_name else dir_name
                    hf_snapshots.append({
                        "name": dir_name,
                        "repo_id": repo_guess,
                        "path": skey,
                        "source_folder": str(root),
                        "modified_at": int(snap_dir.stat().st_mtime),
                    })
            except OSError:
                continue
        hf_snapshots.sort(key=lambda x: x["modified_at"], reverse=True)
        return {
            "models_dir": str(self.default_dir),
            "connected_folders": list(self._connected_folders),
            "models": items,
            "items": items,
            "hf_snapshots": hf_snapshots,
        }

    def resolve_download_file(self, filename: str) -> Path:
        clean = Path(filename).name
        target = (self.default_dir / clean).resolve()
        if target.is_relative_to(self.default_dir) and target.exists() and target.is_file():
            return target
        # Also allow downloading files inside connected folders by basename
        with self._lock:
            for f in self._connected_folders:
                root = Path(f).resolve()
                cand = (root / clean).resolve()
                if cand.is_relative_to(root) and cand.exists() and cand.is_file():
                    return cand
        raise FileNotFoundError(f"Model file not found: {clean}")

    def search_hf(self, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        from huggingface_hub import HfApi

        api = HfApi()
        models = api.list_models(search=query.strip() or "robotics", sort="downloads", direction=-1, limit=max(1, min(40, int(limit))))
        out: List[Dict[str, Any]] = []
        for m in models:
            mid = getattr(m, "id", "") or ""
            out.append({
                "id": mid,
                "repo_id": mid,
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "pipeline_tag": getattr(m, "pipeline_tag", None),
                "tags": list(getattr(m, "tags", []) or [])[:8],
                "author": getattr(m, "author", None) or (mid.split("/")[0] if "/" in mid else ""),
                "last_modified": str(getattr(m, "last_modified", "") or ""),
            })
        return out

    def start_hf_download(self, repo_id: str) -> Dict[str, Any]:
        repo_id = repo_id.strip()
        if not repo_id or "/" not in repo_id:
            return {"error": "Invalid Hugging Face repo_id (expected 'org/model')."}
        try:
            from backend.rl.model_registry import validate_hf_repo_param_cap

            validate_hf_repo_param_cap(repo_id, allow_network=True)
        except ValueError as exc:
            return {"error": str(exc)}
        job_id = uuid.uuid4().hex[:10]
        local_name = repo_id.replace("/", "__")
        target_dir = self.default_dir / local_name
        job: Dict[str, Any] = {
            "job_id": job_id,
            "repo_id": repo_id,
            "status": "queued",
            "progress_pct": 5,
            "message": f"Queued download for {repo_id}",
            "local_path": str(target_dir),
            "error": "",
            "started_at": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            from huggingface_hub import snapshot_download

            with self._lock:
                self._jobs[job_id]["status"] = "downloading"
                self._jobs[job_id]["progress_pct"] = 25
                self._jobs[job_id]["message"] = f"Downloading {repo_id} snapshot..."
            try:
                path = snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(target_dir),
                    local_dir_use_symlinks=False,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                )
                with self._lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["progress_pct"] = 100
                    self._jobs[job_id]["local_path"] = str(path)
                    self._jobs[job_id]["message"] = f"Downloaded {repo_id} to {path}"
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["progress_pct"] = 0
                    self._jobs[job_id]["error"] = str(exc)[:260]
                    self._jobs[job_id]["message"] = f"Download failed: {str(exc)[:180]}"

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return dict(job)

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None


_model_mgr_singleton: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _model_mgr_singleton
    if _model_mgr_singleton is None:
        _model_mgr_singleton = ModelManager()
    return _model_mgr_singleton
