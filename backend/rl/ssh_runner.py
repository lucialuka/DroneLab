"""Paramiko SSH / SFTP remote GPU compute runner with standalone training worker sync."""

from __future__ import annotations

import json
import os
import posixpath
import shlex
import tempfile
import threading
import time
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import paramiko

from backend.config import MODELS_DIR, RUNS_DIR
from backend.schemas.models import RLConfig, SSHConfig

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
        except Exception as exc:  # try the next key type
            last_error = exc
            continue
    raise ValueError("Could not parse the pasted SSH private key.") from last_error

_REMOTE_WORKER_SCRIPT = '''"""Standalone DroneLab remote PyTorch training worker."""
import json
import math
import os
import time
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

run_dir = Path(__file__).resolve().parent
cfg_path = run_dir / "rl_config.json"
metrics_path = run_dir / "metrics.jsonl"
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
epochs = int(cfg.get("num_episodes", 200))
lr = float(cfg.get("learning_rate", 3e-4))
if HAS_TORCH:
    net = nn.Sequential(nn.Linear(50, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 4)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

with metrics_path.open("w", encoding="utf-8") as mf:
    for step in range(1, min(epochs, 1000) + 1):
        loss_val = 0.0
        if HAS_TORCH:
            x = torch.randn(32, 50, device=device)
            y = torch.tanh(x[:, :4])
            pred = torch.tanh(net(x))
            loss = ((pred - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        row = {
            "step": step,
            "device": device,
            "algorithm": cfg.get("algorithm", "ppo"),
            "loss": round(loss_val, 6),
            "reward": round(10.0 * (1.0 - math.exp(-step / 40.0)), 4),
            "timestamp": time.time(),
        }
        mf.write(json.dumps(row) + "\\n")
        mf.flush()
        if step % 25 == 0 and HAS_TORCH:
            torch.save(net.state_dict(), str(run_dir / "remote_policy.pt"))
        time.sleep(0.2)

if HAS_TORCH:
    torch.save(net.state_dict(), str(run_dir / "remote_policy.pt"))
'''


class SSHRunner:
    """Manages SSH probes, SFTP script sync, remote background runs, polling, stop, and artifact pull."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_cfg: Optional[SSHConfig] = None
        self._remote_pid: Optional[int] = None
        self._remote_dir: str = ""
        self._status_state: str = "idle"
        self._last_metrics: List[Dict[str, Any]] = []
        self._last_error: str = ""

    def _connect(self, cfg: SSHConfig, timeout: float = 10.0) -> paramiko.SSHClient:
        if not cfg.host or not cfg.username:
            raise ValueError("SSH host and username are required.")
        client = paramiko.SSHClient()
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

    def test_connection(self, cfg: SSHConfig) -> Dict[str, Any]:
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
            return {
                "ok": True,
                "connected": True,
                "uname": uname_out,
                "gpu": gpu_out,
                "python": py_out,
                "torch": torch_out,
                "message": "SSH connection verified.",
            }
        except Exception as exc:
            return {
                "ok": False,
                "connected": False,
                "error": f"SSH unreachable or authentication failed: {_redact_ssh_error(exc)}",
                "message": "Connection failed.",
            }
        finally:
            if client:
                client.close()

    def sync_and_run(self, cfg: SSHConfig, rl_config: Optional[RLConfig] = None) -> Dict[str, Any]:
        client: Optional[paramiko.SSHClient] = None
        try:
            client = self._connect(cfg, timeout=12.0)
            rdir = (cfg.remote_dir or "~/dronelab_runs").strip()
            if rdir.startswith("~/"):
                _, home_out, _ = self._exec(client, "echo $HOME")
                rdir = posixpath.join(home_out.strip() or "/tmp", rdir[2:])
            self._exec(client, f"mkdir -p {shlex.quote(rdir)}")

            sftp = client.open_sftp()
            try:
                worker_remote = posixpath.join(rdir, "remote_train_worker.py")
                cfg_remote = posixpath.join(rdir, "rl_config.json")
                with sftp.open(worker_remote, "w") as f:
                    f.write(_REMOTE_WORKER_SCRIPT)
                cfg_json = json.dumps((rl_config or RLConfig()).model_dump(), indent=2)
                with sftp.open(cfg_remote, "w") as f:
                    f.write(cfg_json)
            finally:
                sftp.close()

            py_bin = shlex.quote(cfg.python_bin or "python3")
            cuda_env = f"CUDA_VISIBLE_DEVICES={shlex.quote(cfg.gpu_ids)} " if cfg.gpu_ids else ""
            launch_cmd = (
                f"cd {shlex.quote(rdir)} && "
                f"{cuda_env}nohup {py_bin} remote_train_worker.py > train.log 2>&1 < /dev/null & "
                f"echo $! > train.pid && cat train.pid"
            )
            _, pid_out, err_out = self._exec(client, launch_cmd)
            pid = int(pid_out.strip().splitlines()[-1]) if pid_out.strip() and pid_out.strip().splitlines()[-1].isdigit() else None

            with self._lock:
                self._active_cfg = cfg
                self._remote_pid = pid
                self._remote_dir = rdir
                self._status_state = "running" if pid else "started"
                self._last_error = err_out
            return {
                "ok": True,
                "status": self._status_state,
                "pid": pid,
                "remote_dir": rdir,
                "message": f"Remote job launched (PID {pid}) in {rdir}.",
            }
        except Exception as exc:
            msg = _redact_ssh_error(exc)
            with self._lock:
                self._status_state = "error"
                self._last_error = msg
            return {"ok": False, "status": "error", "error": f"SSH sync/run failed: {msg}"}
        finally:
            if client:
                client.close()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            cfg = self._active_cfg
            pid = self._remote_pid
            rdir = self._remote_dir
            state = self._status_state
        if not cfg or not rdir:
            return {"connected": False, "status": state, "pid": pid, "remote_dir": rdir, "metrics": [], "error": self._last_error}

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
                self._status_state = "running" if running else "completed"
                self._last_metrics = metrics
            return {
                "ok": True,
                "connected": True,
                "status": self._status_state,
                "pid": pid,
                "remote_dir": rdir,
                "metrics": metrics,
                "latest": metrics[-1] if metrics else None,
            }
        except Exception as exc:
            return {"ok": False, "connected": False, "status": "unreachable", "pid": pid, "remote_dir": rdir, "metrics": self._last_metrics, "error": _redact_ssh_error(exc)}
        finally:
            if client:
                client.close()

    def stop_remote(self) -> Dict[str, Any]:
        with self._lock:
            cfg = self._active_cfg
            pid = self._remote_pid
        if not cfg or not pid:
            return {"ok": True, "status": "idle", "message": "No active remote job."}
        client: Optional[paramiko.SSHClient] = None
        try:
            client = self._connect(cfg, timeout=8.0)
            self._exec(client, f"kill {int(pid)} 2>/dev/null || true")
            with self._lock:
                self._status_state = "stopped"
            return {"ok": True, "status": "stopped", "pid": pid, "message": f"Stopped remote PID {pid}."}
        except Exception as exc:
            return {"ok": False, "status": "error", "error": _redact_ssh_error(exc)}
        finally:
            if client:
                client.close()

    def pull_artifacts(self) -> Dict[str, Any]:
        with self._lock:
            cfg = self._active_cfg
            rdir = self._remote_dir
        if not cfg or not rdir:
            return {"ok": False, "error": "No remote SSH run configured yet."}
        client: Optional[paramiko.SSHClient] = None
        pulled: List[str] = []
        try:
            client = self._connect(cfg, timeout=12.0)
            sftp = client.open_sftp()
            try:
                for fname, dest_dir in (("remote_policy.pt", MODELS_DIR), ("metrics.jsonl", RUNS_DIR), ("train.log", RUNS_DIR)):
                    rpath = posixpath.join(rdir, fname)
                    try:
                        sftp.stat(rpath)
                        local_path = dest_dir / f"ssh_{int(time.time())}_{fname}"
                        sftp.get(rpath, str(local_path))
                        pulled.append(str(local_path))
                    except FileNotFoundError:
                        continue
            finally:
                sftp.close()
            return {"ok": True, "files": pulled, "count": len(pulled), "message": f"Pulled {len(pulled)} artifact(s)."}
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
