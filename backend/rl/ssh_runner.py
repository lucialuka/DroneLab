"""Paramiko SSH / SFTP pure remote simulation + RL compute runner.

Requirement #3:
- When SSH remote mode is active, 100% of simulation AND RL training execute strictly
  on the remote SSH machine (zero local physics or gradient computation).
- Live simulation frames (`frames.jsonl`), training metrics (`metrics.jsonl`),
  episode rollouts/datasets (`dataset_rollout.jsonl`), and checkpoints (`remote_policy.pt`)
  are streamed/imported back from the remote machine into the local DroneLab backend/UI.
- Enforces the exact same per-task onboard NPU/GPU compute budget remotely.
- Supports immediate remote process-group cancel/kill on Stop Training.
"""

from __future__ import annotations

import base64
import json
import posixpath
import shlex
import threading
import time
import zipfile
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

import paramiko

from backend.config import ENV_ASSETS_DIR, MODELS_DIR, REALWORLD_SCENES_DIR, RUNS_DIR
from backend.rl.compute_budget import (
    ComputeBudgetEnforcer,
    UnrealisticHardwareConfigError,
    derive_onboard_compute_budget,
    validate_hardware_model_realism,
)
from backend.schemas.models import EnvironmentSpec, RLConfig, RobotSpec, SSHConfig

_KEY_LOADERS = (
    getattr(paramiko, "Ed25519Key", None),
    getattr(paramiko, "ECDSAKey", None),
    getattr(paramiko, "RSAKey", None),
    getattr(paramiko, "DSSKey", None),
)


def _redact_ssh_error(exc: BaseException) -> str:
    msg = str(exc)
    lowered = msg.lower()
    if "private" in lowered or "begin " in lowered or "openssh" in lowered:
        return "SSH authentication failed."
    return msg[:240]


def _load_private_key_from_text(raw: str) -> paramiko.PKey:
    text = raw.strip()
    if not text:
        raise ValueError("SSH private key is empty.")
    last_error: Optional[Exception] = None
    for loader in _KEY_LOADERS:
        if loader is None:
            continue
        try:
            return loader.from_private_key(StringIO(text))
        except Exception as exc:
            last_error = exc
            continue
    raise ValueError("Could not parse the pasted SSH private key.") from last_error


_REMOTE_WORKER_SCRIPT = '''import base64
import io
import os
import zipfile
from pathlib import Path

if __name__ == '__main__':
    run = Path(__file__).resolve().parent
    if os.getpid() != os.getpgrp():
        os.setsid()
    archive = base64.b64decode((run / 'runtime.b64').read_bytes())
    with zipfile.ZipFile(io.BytesIO(archive)) as runtime:
        runtime.extractall(run)

    os.environ['DRONELAB_HOME'] = str(run / 'workspace')
    from backend.rl.remote_worker import run_training

    run_training(run)
'''


def _runtime_archive(env: Optional[EnvironmentSpec]) -> str:
    backend = Path(__file__).resolve().parents[1]
    package_bases = [p for p in backend.iterdir() if p.is_dir() and (p / "__init__.py").is_file() and p.name != "tests"]
    files = list(backend.glob("*.py"))
    for package in package_bases:
        files.extend(package.rglob("*.py"))
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            if not path.is_symlink():
                archive.write(path, path.relative_to(backend.parent))
        if env and env.real_world_scene_id:
            scene_root = (REALWORLD_SCENES_DIR / env.real_world_scene_id).resolve()
            if not scene_root.is_relative_to(REALWORLD_SCENES_DIR.resolve()):
                raise ValueError("Invalid real-world scene ID.")
            for name in ("scene.json", "terrain.f32"):
                path = scene_root / name
                archive.write(path, f"workspace/assets/environments/realworld/{scene_root.name}/{name}")
        if env and env.world_asset_url and env.world_asset_url.startswith("/api/assets/environments/"):
            name = Path(env.world_asset_url).name
            path = (ENV_ASSETS_DIR / name).resolve()
            if path.is_relative_to(ENV_ASSETS_DIR.resolve()) and path.is_file():
                archive.write(path, f"workspace/assets/environments/{name}")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class SSHRunner:
    """Manages pure-remote SSH simulation & RL training, live frame streaming, dataset import, and immediate stop."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_cfg: Optional[SSHConfig] = None
        self._remote_mode_active: bool = False
        self._connected: bool = False
        self._remote_host_info: Dict[str, Any] = {}
        self._remote_pid: Optional[int] = None
        self._remote_dir: str = ""
        self._run_id: str = ""
        self._status_state: str = "idle"
        self._last_metrics: List[Dict[str, Any]] = []
        self._last_frame: Optional[Dict[str, Any]] = None
        self._last_error: str = ""
        self._remote_compute_budget: Optional[Dict[str, Any]] = None
        self._streamed_frames: int = 0
        self._imported_transitions: int = 0
        self._imported_keys: Set[str] = set()
        self._frame_callbacks: List[Callable[[Dict[str, Any]], Any]] = []
        self._dataset_sink: Optional[Any] = None
        self._stream_stop_event = threading.Event()
        self._stream_thread: Optional[threading.Thread] = None

    def register_frame_callback(self, cb: Callable[[Dict[str, Any]], Any]) -> None:
        with self._lock:
            if cb not in self._frame_callbacks:
                self._frame_callbacks.append(cb)

    def set_dataset_sink(self, dataset_pipeline: Optional[Any]) -> None:
        with self._lock:
            self._dataset_sink = dataset_pipeline

    def is_remote_mode_active(self) -> bool:
        with self._lock:
            return bool(self._remote_mode_active and self._active_cfg is not None)

    def get_active_config(self) -> Optional[SSHConfig]:
        with self._lock:
            return self._active_cfg

    def _connect(self, cfg: SSHConfig, timeout: float = 10.0) -> paramiko.SSHClient:
        if not cfg.host or not cfg.username:
            raise ValueError("SSH host and username are required.")
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kwargs: Dict[str, Any] = {
            "hostname": cfg.host.strip(),
            "port": int(cfg.port or 22),
            "username": cfg.username.strip(),
            "timeout": timeout,
            "banner_timeout": timeout,
            "auth_timeout": timeout,
        }
        pasted = (cfg.private_key or "").strip()
        if pasted:
            kwargs["pkey"] = _load_private_key_from_text(pasted)
            kwargs["allow_agent"] = False
            kwargs["look_for_keys"] = False
        elif cfg.key_path and cfg.key_path.strip():
            kp = str(Path(cfg.key_path).expanduser())
            if not Path(kp).exists():
                raise FileNotFoundError(f"SSH key file not found: {kp}")
            kwargs["key_filename"] = kp
        elif cfg.password:
            kwargs["password"] = cfg.password
        else:
            kwargs["allow_agent"] = True
            kwargs["look_for_keys"] = True
        client.connect(**kwargs)
        return client

    @staticmethod
    def _exec(client: paramiko.SSHClient, cmd: str, timeout: float = 15.0) -> tuple[int, str, str]:
        _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
        rc = stdout.channel.recv_exit_status()
        out = stdout.read().decode("utf-8", errors="replace").strip()
        err = stderr.read().decode("utf-8", errors="replace").strip()
        return rc, out, err

    def test_connection(self, cfg: SSHConfig, *, activate_remote_mode: bool = False) -> Dict[str, Any]:
        client: Optional[paramiko.SSHClient] = None
        try:
            client = self._connect(cfg, timeout=10.0)
            _, uname_out, _ = self._exec(client, "uname -a")
            _, gpu_out, _ = self._exec(
                client,
                "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no-nvidia-gpu'",
            )
            py_bin = shlex.quote(cfg.python_bin or "python3")
            _, py_out, _ = self._exec(client, f"{py_bin} --version 2>&1")
            _, torch_out, _ = self._exec(
                client,
                f"{py_bin} -c \"import torch; print(torch.__version__, 'cuda=' + str(torch.cuda.is_available()))\" 2>/dev/null || echo 'torch-not-installed'",
            )
            info = {"uname": uname_out, "gpu": gpu_out, "python": py_out, "torch": torch_out}
            with self._lock:
                self._remote_host_info = info
                if activate_remote_mode:
                    self._active_cfg = cfg
                    self._connected = True
                    self._remote_mode_active = True
                    if self._status_state == "idle":
                        self._status_state = "connected"
            return {
                "ok": True,
                "connected": True,
                "remote_mode_active": self.is_remote_mode_active(),
                "execution_mode": "remote_ssh" if self.is_remote_mode_active() else "local",
                "local_compute_pct": 0.0 if self.is_remote_mode_active() else 100.0,
                **info,
                "message": "SSH connection verified." + (" Pure remote SSH execution active (0% local compute)." if activate_remote_mode else ""),
            }
        except Exception as exc:
            return {
                "ok": False,
                "connected": False,
                "remote_mode_active": False,
                "error": f"SSH unreachable or authentication failed: {_redact_ssh_error(exc)}",
                "message": "Connection failed.",
            }
        finally:
            if client:
                client.close()

    def connect_remote_mode(self, cfg: SSHConfig) -> Dict[str, Any]:
        """Verify SSH connection and activate pure-remote execution mode (0% local compute)."""
        return self.test_connection(cfg, activate_remote_mode=True)

    def disconnect_remote_mode(self) -> Dict[str, Any]:
        """Stop any running remote job and return to local execution mode."""
        stop_res = self.stop_remote()
        if not stop_res.get("ok"):
            return stop_res
        with self._lock:
            self._remote_mode_active = False
            self._connected = False
            self._status_state = "idle"
        return {
            "ok": True,
            "connected": False,
            "remote_mode_active": False,
            "execution_mode": "local",
            "local_compute_pct": 100.0,
            "stop_result": stop_res,
            "message": "Disconnected from remote SSH mode.",
        }

    def _emit_remote_frame(self, frame: Dict[str, Any], remote_dir: str) -> bool:
        with self._lock:
            if self._remote_dir != remote_dir or self._status_state not in ("running", "started"):
                return False
            if self._last_frame and int(frame.get("step", 0)) <= int(self._last_frame.get("step", 0)):
                return False
            self._last_frame = frame
            self._streamed_frames += 1
            cbs = list(self._frame_callbacks)
        for cb in cbs:
            try:
                cb(frame)
            except Exception:
                continue
        return True

    def _ingest_remote_transition(self, row: Dict[str, Any]) -> bool:
        key = f"{row.get('run_id', self._run_id)}:{row.get('step', '')}"
        with self._lock:
            if key in self._imported_keys:
                return False
            self._imported_keys.add(key)
            sink = self._dataset_sink
        if sink is not None and hasattr(sink, "record"):
            try:
                sink.record(row)
                with self._lock:
                    self._imported_transitions += 1
                return True
            except Exception:
                with self._lock:
                    self._imported_keys.discard(key)
                return False
        with self._lock:
            self._imported_transitions += 1
        return True

    def _start_stream_poller(self) -> None:
        self._stream_stop_event.set()
        if self._stream_thread is not None and self._stream_thread.is_alive():
            self._stream_thread.join(timeout=0.3)
        self._stream_stop_event = threading.Event()
        stop_event = self._stream_stop_event

        def _poll() -> None:
            while not stop_event.is_set():
                with self._lock:
                    cfg = self._active_cfg
                    rdir = self._remote_dir
                    state = self._status_state
                if not cfg or not rdir or state not in ("running", "started"):
                    break
                try:
                    self.poll_remote_stream()
                except Exception:
                    pass
                stop_event.wait(0.35)

        t = threading.Thread(target=_poll, daemon=True)
        self._stream_thread = t
        t.start()

    def poll_remote_stream(self, max_lines: int = 20) -> Dict[str, Any]:
        """Pull latest simulation frames and rollout transitions from remote SSH host."""
        with self._lock:
            cfg = self._active_cfg
            rdir = self._remote_dir
        if not cfg or not rdir:
            return {"ok": False, "frames": 0, "transitions": 0}
        client: Optional[paramiko.SSHClient] = None
        frames_read = 0
        trans_read = 0
        try:
            client = self._connect(cfg, timeout=6.0)
            _, f_out, _ = self._exec(
                client,
                f"tail -n {int(max_lines)} {shlex.quote(posixpath.join(rdir, 'frames.jsonl'))} 2>/dev/null || true",
                timeout=6.0,
            )
            for line in f_out.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    fr = json.loads(line)
                    if isinstance(fr, dict) and self._emit_remote_frame(fr, rdir):
                        frames_read += 1
                except Exception:
                    continue

            _, d_out, _ = self._exec(
                client,
                f"tail -n {int(max_lines)} {shlex.quote(posixpath.join(rdir, 'dataset_rollout.jsonl'))} 2>/dev/null || true",
                timeout=6.0,
            )
            for line in d_out.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and self._ingest_remote_transition(row):
                        trans_read += 1
                except Exception:
                    continue
            return {"ok": True, "frames": frames_read, "transitions": trans_read}
        except Exception as exc:
            return {"ok": False, "frames": frames_read, "transitions": trans_read, "error": _redact_ssh_error(exc)}
        finally:
            if client:
                client.close()

    def sync_and_run(
        self,
        cfg: SSHConfig,
        rl_config: Optional[RLConfig] = None,
        *,
        robot: Optional[RobotSpec] = None,
        env: Optional[EnvironmentSpec] = None,
        enforce_realism: bool = True,
        headless: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        effective_rl = rl_config or RLConfig()
        budget_dict: Dict[str, Any] = {}
        env_vars: Dict[str, str] = {}

        if robot is not None:
            if enforce_realism:
                val = validate_hardware_model_realism(
                    robot=robot,
                    rl_config=effective_rl,
                    execution_mode="remote_ssh",
                )
                if not val.valid:
                    raise UnrealisticHardwareConfigError(val)
                budget = val.budget
            else:
                model_id = effective_rl.selected_model_id or effective_rl.policy_type
                budget = derive_onboard_compute_budget(
                    robot=robot,
                    model_id=model_id,
                    control_hz=effective_rl.target_sim_hz,
                    parallel_tasks=effective_rl.num_envs,
                    execution_mode="remote_ssh",
                )
            if budget is not None:
                budget_dict = budget.to_dict()
                env_vars = ComputeBudgetEnforcer(budget).to_remote_env_vars()

        client: Optional[paramiko.SSHClient] = None
        run_id = f"ssh_{time.time_ns()}"
        try:
            client = self._connect(cfg, timeout=12.0)
            rdir = (cfg.remote_dir or "~/dronelab_runs").strip()
            if rdir.startswith("~/"):
                _, home_out, _ = self._exec(client, "echo $HOME")
                rdir = posixpath.join(home_out.strip() or "/tmp", rdir[2:])
            if not rdir.startswith("/"):
                _, home_out, _ = self._exec(client, "echo $HOME")
                rdir = posixpath.join(home_out.strip(), rdir)
            rdir = posixpath.join(rdir, run_id)
            self._exec(client, f"mkdir -p {shlex.quote(rdir)}")

            job_spec = {
                "run_id": run_id,
                "rl_config": effective_rl.model_dump(),
                "robot": robot.model_dump() if robot is not None else {},
                "env": env.model_dump() if env is not None else {},
                "compute_budget": budget_dict,
                "execution_mode": "remote_ssh",
                "headless": headless,
            }

            sftp = client.open_sftp()
            try:
                worker_remote = posixpath.join(rdir, "remote_train_worker.py")
                cfg_remote = posixpath.join(rdir, "rl_config.json")
                spec_remote = posixpath.join(rdir, "job_spec.json")
                with sftp.open(worker_remote, "w") as f:
                    f.write(_REMOTE_WORKER_SCRIPT)
                with sftp.open(posixpath.join(rdir, "runtime.b64"), "w") as f:
                    f.write(_runtime_archive(env))
                with sftp.open(cfg_remote, "w") as f:
                    f.write(json.dumps(effective_rl.model_dump(), indent=2))
                with sftp.open(spec_remote, "w") as f:
                    f.write(json.dumps(job_spec, indent=2))
            finally:
                sftp.close()

            py_bin = shlex.quote(cfg.python_bin or "python3")
            env_prefix_parts: List[str] = []
            if cfg.gpu_ids:
                env_prefix_parts.append(f"CUDA_VISIBLE_DEVICES={shlex.quote(cfg.gpu_ids)}")
            for ek, ev in env_vars.items():
                if ek != "DRONELAB_COMPUTE_BUDGET_JSON":
                    env_prefix_parts.append(f"{ek}={shlex.quote(ev)}")
            env_prefix = (" ".join(env_prefix_parts) + " ") if env_prefix_parts else ""
            launch_cmd = (
                f"cd {shlex.quote(rdir)} || exit 1\n"
                f"{env_prefix}nohup {py_bin} remote_train_worker.py > train.log 2>&1 < /dev/null &\n"
                "pid=$!\n"
                "printf '%s\\n' \"$pid\" > train.pid\n"
                "cat train.pid"
            )
            exit_code, pid_out, err_out = self._exec(client, launch_cmd)
            pid = int(pid_out.strip().splitlines()[-1]) if pid_out.strip() and pid_out.strip().splitlines()[-1].isdigit() else None
            if exit_code or pid is None:
                raise RuntimeError("Remote worker could not be launched.")

            with self._lock:
                self._active_cfg = cfg
                self._connected = True
                self._remote_mode_active = True
                self._remote_pid = pid
                self._remote_dir = rdir
                self._run_id = run_id
                self._status_state = "running" if pid else "started"
                self._last_error = err_out
                self._last_frame = None
                self._remote_compute_budget = budget_dict or None
                self._imported_keys.clear()

            self._start_stream_poller()

            return {
                "ok": True,
                "status": self._status_state,
                "pid": pid,
                "run_id": run_id,
                "remote_dir": rdir,
                "execution_mode": "remote_ssh",
                "remote_mode_active": True,
                "local_compute_pct": 0.0,
                "compute_budget": budget_dict or None,
                "message": f"Pure remote SSH sim+train launched (PID {pid}) in {rdir} (0% local compute).",
            }
        except UnrealisticHardwareConfigError:
            raise
        except Exception as exc:
            msg = _redact_ssh_error(exc)
            with self._lock:
                self._status_state = "error"
                self._last_error = msg
            return {"ok": False, "status": "error", "error": f"SSH sync/run failed: {msg}"}
        finally:
            if client:
                client.close()

    def latest_frame(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._last_frame

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            cfg = self._active_cfg
            pid = self._remote_pid
            rdir = self._remote_dir
            state = self._status_state
            remote_active = self._remote_mode_active
            budget = self._remote_compute_budget
            streamed = self._streamed_frames
            imported = self._imported_transitions
            last_frame = self._last_frame
        if not cfg or not rdir:
            return {
                "connected": bool(self._connected),
                "remote_mode_active": remote_active,
                "execution_mode": "remote_ssh" if remote_active else "local",
                "local_compute_pct": 0.0 if remote_active else 100.0,
                "status": state,
                "pid": pid,
                "remote_dir": rdir,
                "metrics": [],
                "streamed_frames": streamed,
                "imported_transitions": imported,
                "compute_budget": budget,
                "latest_frame": last_frame,
                "error": self._last_error,
            }

        client: Optional[paramiko.SSHClient] = None
        try:
            client = self._connect(cfg, timeout=8.0)
            running = False
            if pid:
                rc, _, _ = self._exec(client, f"kill -0 {int(pid)} 2>/dev/null")
                running = rc == 0
            _, tail_out, _ = self._exec(client, f"tail -n 25 {shlex.quote(posixpath.join(rdir, 'metrics.jsonl'))} 2>/dev/null || true")
            metrics: List[Dict[str, Any]] = []
            for line in tail_out.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    metrics.append(json.loads(line))
                except Exception:
                    continue
            with self._lock:
                if self._status_state != "stopped":
                    self._status_state = "running" if running else "completed"
                self._last_metrics = metrics
            return {
                "ok": True,
                "connected": True,
                "remote_mode_active": remote_active,
                "execution_mode": "remote_ssh" if remote_active else "local",
                "local_compute_pct": 0.0 if remote_active else 100.0,
                "status": self._status_state,
                "pid": pid,
                "remote_dir": rdir,
                "metrics": metrics,
                "latest": metrics[-1] if metrics else None,
                "latest_frame": self._last_frame,
                "streamed_frames": self._streamed_frames,
                "imported_transitions": self._imported_transitions,
                "compute_budget": budget,
            }
        except Exception as exc:
            return {
                "ok": False,
                "connected": False,
                "remote_mode_active": remote_active,
                "execution_mode": "remote_ssh" if remote_active else "local",
                "local_compute_pct": 0.0 if remote_active else 100.0,
                "status": "unreachable",
                "pid": pid,
                "remote_dir": rdir,
                "metrics": self._last_metrics,
                "error": _redact_ssh_error(exc),
            }
        finally:
            if client:
                client.close()

    def stop_remote(self) -> Dict[str, Any]:
        """Immediately terminate remote SSH training/simulation process and halt streaming."""
        self._stream_stop_event.set()
        with self._lock:
            cfg = self._active_cfg
            pid = self._remote_pid
            if self._status_state in ("running", "started"):
                self._status_state = "stopped"
        if not cfg or not pid:
            return {"ok": True, "stopped": True, "status": "idle", "message": "No active remote job."}
        client: Optional[paramiko.SSHClient] = None
        try:
            client = self._connect(cfg, timeout=8.0)
            # Immediate SIGTERM then SIGKILL fallback on process / process group
            self._exec(
                client,
                f"/bin/kill -TERM -- -{int(pid)} 2>/dev/null || kill -TERM {int(pid)} 2>/dev/null || true; "
                f"sleep 0.1; /bin/kill -KILL -- -{int(pid)} 2>/dev/null || true",
                timeout=8.0,
            )
            with self._lock:
                self._status_state = "stopped"
                self._remote_pid = None
            return {"ok": True, "stopped": True, "status": "stopped", "pid": pid, "message": f"Immediately stopped remote PID {pid}."}
        except Exception as exc:
            return {"ok": False, "stopped": False, "status": "error", "error": _redact_ssh_error(exc)}
        finally:
            if client:
                client.close()

    def pull_artifacts(self, *, import_dataset: bool = True) -> Dict[str, Any]:
        """Pull remote checkpoints, metrics, frames, and rollout dataset, importing transitions locally."""
        with self._lock:
            cfg = self._active_cfg
            rdir = self._remote_dir
        if not cfg or not rdir:
            return {"ok": False, "error": "No remote SSH run configured yet."}
        client: Optional[paramiko.SSHClient] = None
        pulled: List[str] = []
        imported_count = 0
        try:
            client = self._connect(cfg, timeout=12.0)
            sftp = client.open_sftp()
            ts = int(time.time())
            try:
                targets = (
                    ("remote_policy.pt", MODELS_DIR),
                    ("remote_deployment.zip", MODELS_DIR),
                    ("metrics.jsonl", RUNS_DIR),
                    ("frames.jsonl", RUNS_DIR),
                    ("dataset_rollout.jsonl", RUNS_DIR),
                    ("train.log", RUNS_DIR),
                )
                for fname, dest_dir in targets:
                    rpath = posixpath.join(rdir, fname)
                    try:
                        sftp.stat(rpath)
                        local_path = dest_dir / f"ssh_{ts}_{fname}"
                        sftp.get(rpath, str(local_path))
                        pulled.append(str(local_path))
                        if import_dataset and fname == "dataset_rollout.jsonl":
                            for ln in local_path.read_text(encoding="utf-8").splitlines():
                                ln = ln.strip()
                                if not ln:
                                    continue
                                try:
                                    row = json.loads(ln)
                                    if isinstance(row, dict) and self._ingest_remote_transition(row):
                                        imported_count += 1
                                except Exception:
                                    continue
                    except FileNotFoundError:
                        continue
            finally:
                sftp.close()
            return {
                "ok": True,
                "files": pulled,
                "count": len(pulled),
                "imported_transitions": imported_count,
                "total_imported_transitions": self._imported_transitions,
                "message": f"Pulled {len(pulled)} artifact(s) and imported {imported_count} transition(s).",
            }
        except Exception as exc:
            return {"ok": False, "error": _redact_ssh_error(exc)}
        finally:
            if client:
                client.close()


_ssh_singleton: Optional[SSHRunner] = None


def get_ssh_runner() -> SSHRunner:
    global _ssh_singleton
    if _ssh_singleton is None:
        _ssh_singleton = SSHRunner()
    return _ssh_singleton
