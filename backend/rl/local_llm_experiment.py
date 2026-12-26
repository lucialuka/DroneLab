"""Local ~1B open-source LLM closed-loop DroneLab experiment & BC distillation."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.config import DATASETS_DIR, MODELS_DIR, RUNS_DIR
from backend.control.dynamic_controller import (
    ControlEngineeringConfig,
    StructuredControlCommand,
    StructuredDroneState,
    StructuredLLMControlBridge,
)
from backend.gis import get_default_environment, get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.control_mixer import _quat_to_euler
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.model_registry import (
    MAX_MODEL_PARAMS,
    validate_hf_repo_param_cap,
    validate_param_cap,
)
from backend.rl.policies import EdgeMLPPolicy
from backend.rl.reward import compute_reward
from backend.rl.vec_env import _default_reward_for_task
from backend.schemas.models import EnvironmentSpec, RewardConfig, RobotSpec

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional fallback
    psutil = None  # type: ignore


DEFAULT_LOCAL_1B_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_LORA_ADAPTER_DIR = MODELS_DIR / "qwen2.5-1.5b-flight-control-lora"
_CONTROL_KEYS = ("throttle", "roll", "pitch", "yaw")


class LocalLLMRunnerProtocol(Protocol):
    model_id: str
    architecture: str
    param_count: int
    dtype: str
    device: str
    load_time_s: float
    hardware_constraints: List[str]

    def generate(self, prompt: str, max_new_tokens: int = 64) -> Tuple[str, int, float]:
        """Return (decoded_text, generated_tokens, latency_ms)."""
        ...


def get_process_rss_mb() -> float:
    """Return current process resident set size (MiB)."""
    if psutil is not None:
        try:
            rss = psutil.Process(os.getpid()).memory_info().rss
            return round(float(rss) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is in KiB
    if sys.platform == "darwin":
        return round(float(usage) / (1024.0 * 1024.0), 2)
    return round(float(usage) / 1024.0, 2)


def get_mps_memory_mb() -> Tuple[float, float]:
    """Return (mps_allocated_mb, mps_driver_allocated_mb)."""
    if not torch.backends.mps.is_available():
        return 0.0, 0.0
    alloc_mb = 0.0
    driver_mb = 0.0
    try:
        if hasattr(torch.mps, "current_allocated_memory"):
            alloc_mb = float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
        if hasattr(torch.mps, "driver_allocated_memory"):
            driver_mb = float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return round(alloc_mb, 2), round(driver_mb, 2)


def _compute_8_sector_lidar(lidar_ranges: Sequence[float], max_range_m: float = 25.0) -> List[float]:
    arr = np.asarray(lidar_ranges, dtype=np.float32)
    if arr.size == 0:
        return [round(float(max_range_m), 2)] * 8
    chunks = np.array_split(arr, 8)
    return [round(float(np.min(c)) if c.size > 0 else float(max_range_m), 2) for c in chunks]


def format_telemetry_prompt(
    state_dict: Dict[str, Any],
    robot_spec: Optional[RobotSpec] = None,
    env_spec: Optional[EnvironmentSpec] = None,
    step_idx: int = 0,
    active_incidents: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Format drone telemetry, 8-sector LiDAR, goal vector, and hazards into a concise prompt."""
    pos = [float(v) for v in state_dict.get("position", [0.0, 0.0, 0.0])[:3]]
    vel = [float(v) for v in state_dict.get("velocity", [0.0, 0.0, 0.0])[:3]]
    quat = np.asarray(state_dict.get("quaternion", [1.0, 0.0, 0.0, 0.0])[:4], dtype=np.float64)
    roll, pitch, yaw = _quat_to_euler(quat)
    goal_pos = [float(v) for v in state_dict.get("goal_position", [0.0, 0.0, 5.0])[:3]]
    rel_goal = [round(goal_pos[i] - pos[i], 2) for i in range(3)]
    dist_goal = float(state_dict.get("dist_goal_m", math.sqrt(sum(d * d for d in rel_goal))))

    max_r = float(robot_spec.sensors.lidar_max_range_m) if robot_spec is not None else 25.0
    sectors = _compute_8_sector_lidar(state_dict.get("lidar_ranges", []), max_range_m=max_r)
    min_lidar = float(state_dict.get("min_lidar_m", min(sectors) if sectors else max_r))

    hazards: List[str] = []
    if state_dict.get("gps_jammed"):
        hazards.append("gps_jammed")
    if state_dict.get("in_water"):
        hazards.append("in_water")
    if state_dict.get("crashed"):
        hazards.append(f"crashed:{state_dict.get('crash_reason', 'impact')}")
    failed_m = state_dict.get("failed_motors") or []
    if failed_m:
        hazards.append(f"failed_motors:{list(failed_m)}")
    for inc in active_incidents or []:
        if isinstance(inc, dict):
            hazards.append(str(inc.get("type", "hazard")))
    if min_lidar < 3.0:
        hazards.append(f"close_obstacle_{min_lidar:.1f}m")
    hazard_str = ", ".join(hazards) if hazards else "none"

    env_name = env_spec.id if env_spec is not None else "arena"
    lines = [
        f"You are an onboard UAV flight controller in environment '{env_name}' (step={step_idx}).",
        "Output ONLY a single JSON object with normalized commands in [-1.0, 1.0]:",
        '{"throttle": float, "roll": float, "pitch": float, "yaw": float}',
        "Coordinate frame ENU (+X forward, +Y left, +Z up). throttle=0 hovers, +pitch moves forward, +roll tilts right, +yaw turns left.",
        f"pos_enu_m=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] vel_mps=[{vel[0]:.2f}, {vel[1]:.2f}, {vel[2]:.2f}]",
        f"attitude_deg=[roll={math.degrees(roll):.1f}, pitch={math.degrees(pitch):.1f}, yaw={math.degrees(yaw):.1f}]",
        f"goal_delta_m=[{rel_goal[0]:.2f}, {rel_goal[1]:.2f}, {rel_goal[2]:.2f}] dist_goal_m={dist_goal:.2f}",
        f"lidar_8sector_m={sectors} min_clearance_m={min_lidar:.2f}",
        f"active_hazards={hazard_str}",
        "JSON:",
    ]
    return "\n".join(lines)


def _iter_json_candidates(text: str) -> List[str]:
    candidates: List[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    # Code fences (```json ... ``` or ``` ... ```)
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)
    # Balanced brace spans from the text
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in starts:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : idx + 1])
                    break
    return candidates


_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def _strip_thinking_tags(text: str) -> str:
    """Remove Qwen3-style <think>...</think> reasoning blocks before JSON extraction."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text)
    if "<think>" in cleaned.lower():
        # Handle unclosed <think> if JSON appears after or if truncated
        cleaned = re.sub(r"<think>[\s\S]*?(?=\{)", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def extract_action_from_text(text: str) -> Tuple[np.ndarray, bool, str]:
    """Extract [throttle, roll, pitch, yaw] from LLM text; fall back safely to hover [0,0,0,0]."""
    hover = np.zeros(4, dtype=np.float32)
    if not isinstance(text, str) or not text.strip():
        return hover, False, "empty_output"
    cleaned = _strip_thinking_tags(text)
    if not cleaned:
        return hover, False, "empty_output"

    for cand in _iter_json_candidates(cleaned):
        try:
            parsed = json.loads(cand)
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        if not all(k in parsed for k in _CONTROL_KEYS):
            continue
        vals: List[float] = []
        ok = True
        for k in _CONTROL_KEYS:
            raw = parsed[k]
            if isinstance(raw, bool):
                ok = False
                break
            try:
                num = float(raw)
            except (TypeError, ValueError):
                ok = False
                break
            if not math.isfinite(num):
                ok = False
                break
            vals.append(float(np.clip(num, -1.0, 1.0)))
        if ok and len(vals) == 4:
            return np.asarray(vals, dtype=np.float32), True, ""

    return hover, False, "malformed_or_missing_json"


def _resolve_local_model_source(model_id: str) -> Tuple[str, bool]:
    """Check DRONELAB_HOME/models/<org__model> before falling back to HF Hub cache/id."""
    local_dir = MODELS_DIR / model_id.replace("/", "__")
    if local_dir.exists() and local_dir.is_dir() and (local_dir / "config.json").exists():
        return str(local_dir), True
    return model_id, False


class HFLocalLLMRunner:
    """Loads and executes a local ~1B Hugging Face CausalLM on MPS (fp16) with CPU (fp32) fallback."""

    def __init__(
        self,
        model_id: str = DEFAULT_LOCAL_1B_MODEL_ID,
        device_pref: str = "auto",
        lora_adapter_path: Optional[str] = None,
        auto_load_lora: bool = True,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        validate_hf_repo_param_cap(model_id)

        self.model_id = model_id
        self.lora_adapter_path: Optional[str] = None
        self.hardware_constraints: List[str] = []
        source, is_local_dir = _resolve_local_model_source(model_id)
        if is_local_dir:
            self.hardware_constraints.append(f"loaded_from_local_dir:{source}")

        t0 = time.perf_counter()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        req_dev = (device_pref or "auto").lower()
        want_mps = req_dev in ("auto", "mps") and torch.backends.mps.is_available()

        self.model: Any = None
        self.device = "cpu"
        self.dtype = "torch.float32"

        def _load_base(dtype_val: torch.dtype, target_dev: str) -> Any:
            try:
                m = AutoModelForCausalLM.from_pretrained(
                    source,
                    dtype=dtype_val,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
            except Exception:
                m = AutoModelForCausalLM.from_pretrained(
                    source,
                    dtype=dtype_val,
                    low_cpu_mem_usage=True,
                )
            return m.to(target_dev)

        def _maybe_attach_lora(base_model: Any, target_dev: str) -> Any:
            adapter_cand: Optional[Path] = None
            if lora_adapter_path:
                cand = Path(lora_adapter_path).expanduser().resolve()
                if (cand / "adapter_config.json").exists():
                    adapter_cand = cand
                else:
                    self.hardware_constraints.append(f"lora_adapter_missing:{cand}")
            elif auto_load_lora and model_id == DEFAULT_LOCAL_1B_MODEL_ID:
                if (DEFAULT_LORA_ADAPTER_DIR / "adapter_config.json").exists():
                    adapter_cand = DEFAULT_LORA_ADAPTER_DIR
            if adapter_cand is None:
                return base_model
            try:
                from peft import PeftModel

                peft_m = PeftModel.from_pretrained(base_model, str(adapter_cand))
                try:
                    peft_m = peft_m.merge_and_unload()
                except Exception:
                    pass
                peft_m = peft_m.to(target_dev)
                self.lora_adapter_path = str(adapter_cand)
                return peft_m
            except Exception as exc:
                self.hardware_constraints.append(
                    f"lora_load_failed:{type(exc).__name__}:{str(exc)[:140]}"
                )
                return base_model

        if want_mps:
            try:
                model = _load_base(torch.float16, "mps")
                model = _maybe_attach_lora(model, "mps")
                model.eval()
                self.model = model
                self.device = "mps"
                self.dtype = "torch.float16"
            except Exception as exc:
                self.hardware_constraints.append(
                    f"mps_fp16_fallback_to_cpu_fp32:{type(exc).__name__}:{str(exc)[:180]}"
                )
                self.model = None
        elif req_dev == "mps" and not torch.backends.mps.is_available():
            self.hardware_constraints.append("mps_unavailable_fallback_to_cpu_fp32")

        if self.model is None:
            model = _load_base(torch.float32, "cpu")
            model = _maybe_attach_lora(model, "cpu")
            model.eval()
            self.model = model
            self.device = "cpu"
            self.dtype = "torch.float32"

        self.load_time_s = round(time.perf_counter() - t0, 3)
        self.param_count = int(sum(p.numel() for p in self.model.parameters()))
        try:
            validate_param_cap(self.param_count, self.model_id)
        except ValueError:
            self.model = None
            gc.collect()
            if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
            raise
        cfg = getattr(self.model, "config", None)
        archs = getattr(cfg, "architectures", None) or []
        self.architecture = str(archs[0]) if archs else str(getattr(cfg, "model_type", "CausalLM"))

    def _fallback_to_cpu(self, reason: str) -> None:
        if self.device == "cpu":
            return
        self.hardware_constraints.append(f"runtime_mps_fallback_to_cpu:{reason[:180]}")
        self.model = self.model.to("cpu").to(torch.float32)
        self.model.eval()
        self.device = "cpu"
        self.dtype = "torch.float32"
        if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def _format_chat_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            messages = [
                {
                    "role": "system",
                    "content": "You are a UAV flight controller. Respond strictly with valid JSON.",
                },
                {"role": "user", "content": prompt},
            ]
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return prompt

    def generate(self, prompt: str, max_new_tokens: int = 64) -> Tuple[str, int, float]:
        formatted = self._format_chat_prompt(prompt)

        def _run_once() -> Tuple[str, int, float]:
            inputs = self.tokenizer(formatted, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            in_len = int(inputs["input_ids"].shape[1])

            if self.device == "mps" and hasattr(torch.mps, "synchronize"):
                torch.mps.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            if self.device == "mps" and hasattr(torch.mps, "synchronize"):
                torch.mps.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            gen_ids = out_ids[0][in_len:]
            gen_tokens = int(gen_ids.shape[0])
            decoded = _strip_thinking_tags(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
            return decoded, gen_tokens, float(latency_ms)

        try:
            return _run_once()
        except Exception as exc:
            if self.device == "mps":
                self._fallback_to_cpu(f"{type(exc).__name__}:{exc}")
                return _run_once()
            raise


def _distill_bc_one_epoch(
    pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    obs_dim: int,
    action_dim: int,
    seed: int = 42,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> float:
    """Run a 1-epoch supervised behavioral cloning distillation step into EdgeMLPPolicy."""
    if not pairs:
        return 0.0
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    policy = EdgeMLPPolicy(obs_dim=obs_dim, action_dim=action_dim, hidden_dims=[128, 128])
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    obs_arr = np.stack([p[0] for p in pairs], axis=0).astype(np.float32)
    act_arr = np.stack([p[1] for p in pairs], axis=0).astype(np.float32)
    n = obs_arr.shape[0]
    perm = rng.permutation(n)
    bs = max(1, min(int(batch_size), n))

    losses: List[float] = []
    for start in range(0, n, bs):
        idx = perm[start : start + bs]
        obs_t = torch.from_numpy(obs_arr[idx])
        act_t = torch.from_numpy(act_arr[idx])
        pred_mean, _ = policy(obs_t)
        loss = F.mse_loss(pred_mean, act_t)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    return round(float(np.mean(losses)) if losses else 0.0, 6)


def _build_transition_record(
    *,
    step_num: int,
    ep_step: int,
    obs: np.ndarray,
    action: np.ndarray,
    reward: float,
    next_obs: np.ndarray,
    done: bool,
    terminated: bool,
    truncated: bool,
    state_dict: Dict[str, Any],
    task: str,
) -> Dict[str, Any]:
    return {
        "schema_version": "2.0",
        "env_id": 0,
        "step": int(step_num),
        "episode": 0,
        "episode_step": int(ep_step),
        "sim_time_s": round(float(state_dict.get("t", ep_step * FIXED_CONTROL_DT)), 4),
        "dt_s": round(float(FIXED_CONTROL_DT), 6),
        "timestamp": round(time.time(), 4),
        "control_source": "ai_policy",
        "task": str(task),
        "obs": [round(float(x), 4) for x in obs],
        "action": [round(float(x), 4) for x in action],
        "reward": round(float(reward), 5),
        "next_obs": [round(float(x), 4) for x in next_obs],
        "done": bool(done),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "position": state_dict.get("position", [0.0, 0.0, 0.0]),
        "velocity": state_dict.get("velocity", [0.0, 0.0, 0.0]),
        "acceleration": state_dict.get("acceleration", [0.0, 0.0, 0.0]),
        "quaternion": state_dict.get("quaternion", [1.0, 0.0, 0.0, 0.0]),
        "angular_velocity": state_dict.get("angular_velocity", [0.0, 0.0, 0.0]),
        "actuator_outputs": state_dict.get("actuator_outputs", []),
        "motor_rpms": state_dict.get("motor_rpms", []),
        "lidar_ranges": state_dict.get("lidar_ranges", []),
        "min_lidar_m": float(state_dict.get("min_lidar_m", 25.0)),
        "dist_goal_m": float(state_dict.get("dist_goal_m", 0.0)),
        "power_w": float(state_dict.get("power_w", 0.0)),
        "crashed": bool(state_dict.get("crashed", False)),
        "crash_reason": str(state_dict.get("crash_reason", "")),
        "in_water": bool(state_dict.get("in_water", False)),
        "sensors": state_dict.get("sensors", {}),
        "contacts": {
            "count": int(state_dict.get("contact_count", 0)),
            "impulse_n_s": float(state_dict.get("contact_impulse_n_s", 0.0)),
        },
        "events": list(state_dict.get("events", [])),
        "domain_randomization": {"enabled": False, "seed": 42},
    }


def run_local_1b_experiment(
    model_id: Optional[str] = DEFAULT_LOCAL_1B_MODEL_ID,
    preset_id: str = "urban_corridor",
    max_steps: int = 120,
    decision_stride: int = 10,
    run_bc_distill: bool = True,
    use_control_bridge: bool = False,
    lora_adapter_path: Optional[str] = None,
    auto_load_lora: bool = False,
    seed: int = 42,
    device: str = "auto",
    control_config: Optional[ControlEngineeringConfig] = None,
    report_dir: Optional[Path] = None,
    output_json: Optional[Path] = None,
    dataset_pipeline: Optional[DatasetPipeline] = None,
    model_runner: Optional[LocalLLMRunnerProtocol] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    robot: Optional[RobotSpec] = None,
    reward_config: Optional[RewardConfig] = None,
) -> Dict[str, Any]:
    """Run closed-loop DroneLab experiment with a local <=2B causal LM and write JSON report."""
    from backend.catalog import get_default_robot

    resolved_model_id = str(model_id or "").strip()
    if not resolved_model_id or resolved_model_id.lower() == "auto":
        if model_runner is not None:
            resolved_model_id = str(getattr(model_runner, "model_id", DEFAULT_LOCAL_1B_MODEL_ID))
        else:
            try:
                from backend.rl.hardware_selector import resolve_model_selection

                sel = resolve_model_selection(selection_mode="auto", family_hint="hf_llm", requested_device=device)
                resolved_model_id = sel.model_id
            except ImportError:
                resolved_model_id = (
                    "Qwen/Qwen2.5-0.5B-Instruct"
                    if torch.backends.mps.is_available()
                    else "HuggingFaceTB/SmolLM2-360M-Instruct"
                )

    if model_runner is None:
        validate_hf_repo_param_cap(resolved_model_id)

    rss_before_mb = get_process_rss_mb()
    rss_peak_mb = rss_before_mb

    if progress_cb:
        progress_cb(5.0, f"Loading local model {resolved_model_id}...")

    runner: LocalLLMRunnerProtocol
    if model_runner is not None:
        runner = model_runner
        validate_param_cap(int(runner.param_count), runner.model_id)
    else:
        runner = HFLocalLLMRunner(
            model_id=resolved_model_id,
            device_pref=device,
            lora_adapter_path=lora_adapter_path,
            auto_load_lora=auto_load_lora or bool(use_control_bridge),
        )

    rss_after_load_mb = get_process_rss_mb()
    rss_peak_mb = max(rss_peak_mb, rss_after_load_mb)
    mps_alloc_mb, mps_driver_mb = get_mps_memory_mb()

    robot = robot.model_copy(deep=True) if robot is not None else get_default_robot()
    env = get_preset_by_id(preset_id) or get_default_environment()
    engine = PhysicsEngine(robot, env)
    reward_cfg = reward_config or _default_reward_for_task("obstacle_avoidance")
    bridge = (
        StructuredLLMControlBridge(control_mode=robot.control_mode, config=control_config)
        if use_control_bridge
        else None
    )

    stride = max(1, int(decision_stride))
    n_steps = max(1, int(max_steps))

    if dataset_pipeline is None:
        exp_ds_dir = DATASETS_DIR / "local_1b"
        exp_ds_dir.mkdir(parents=True, exist_ok=True)
        ts_ds = int(time.time())
        ds = DatasetPipeline(
            jsonl_path=exp_ds_dir / f"local_1b_{ts_ds}.jsonl",
            exports_dir=exp_ds_dir / "exports",
        )
    else:
        ds = dataset_pipeline

    obs = engine.reset(seed=int(seed))
    sd = engine.get_state_dict()
    init_dist_goal = float(sd.get("dist_goal_m", 10.0))
    prev_dist_goal = init_dist_goal

    latencies_ms: List[float] = []
    tokens_per_sec_list: List[float] = []
    valid_json_flags: List[bool] = []
    structured_json_flags: List[bool] = []
    bc_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    dist_goals: List[float] = []
    agl_samples: List[float] = []
    min_clearance = float(sd.get("min_lidar_m", 25.0))
    total_reward = 0.0
    reward_components: Dict[str, float] = {}
    collisions = 0
    waypoints_reached = 0
    sim_steps = 0
    current_action = np.zeros(engine.action_dim, dtype=np.float32)
    current_cmd: Optional[StructuredControlCommand] = StructuredControlCommand(mode="hover") if use_control_bridge else None
    prev_vel = engine.vel.copy()

    if progress_cb:
        progress_cb(20.0, f"Running {n_steps} closed-loop steps in {env.id}...")

    base_step_offset = int(ds.summary().get("total_transitions", 0))
    for step_idx in range(n_steps):
        cur_agl = max(0.0, float(engine.pos[2]) - engine.terrain_height(float(engine.pos[0]), float(engine.pos[1])))
        if bridge is not None:
            st_struct = StructuredDroneState.from_state_dict(
                sd,
                agl_m=cur_agl,
                last_action=current_action,
                control_mode=engine.robot.control_mode,
                max_lidar_range_m=float(engine.robot.sensors.lidar_max_range_m),
                lidar_fov_deg=float(engine.robot.sensors.lidar_fov_deg),
                prev_vel=prev_vel,
                dt=FIXED_CONTROL_DT,
            )
            if step_idx % stride == 0:
                hazards = [str(i.get("type", "hazard")) for i in (i.to_dict() for i in engine.incidents.active) if isinstance(i, dict)]
                if sd.get("gps_jammed"):
                    hazards.append("gps_jammed")
                if sd.get("failed_motors"):
                    hazards.append(f"failed_motors:{list(sd.get('failed_motors', []))}")
                prompt = bridge.format_prompt(st_struct, env_name=env.id, step_idx=step_idx, hazards=hazards)
                decoded, gen_tokens, latency_ms = runner.generate(prompt, max_new_tokens=96)
                parsed_cmd, is_valid_json, parse_kind, _ = bridge.parse_command(decoded)
                current_cmd = parsed_cmd
                latencies_ms.append(float(latency_ms))
                tok_s = (float(gen_tokens) / max(1e-6, latency_ms / 1000.0)) if gen_tokens > 0 else 0.0
                tokens_per_sec_list.append(tok_s)
                valid_json_flags.append(bool(is_valid_json))
                structured_json_flags.append(parse_kind == "structured")
                rss_peak_mb = max(rss_peak_mb, get_process_rss_mb())
                cur_mps, cur_drv = get_mps_memory_mb()
                mps_alloc_mb = max(mps_alloc_mb, cur_mps)
                mps_driver_mb = max(mps_driver_mb, cur_drv)

            act4 = bridge.controller.compute_action(st_struct, current_cmd, dt=FIXED_CONTROL_DT)
            if engine.action_dim != 4:
                act_use = np.zeros(engine.action_dim, dtype=np.float32)
                m = min(4, engine.action_dim)
                act_use[:m] = act4[:m]
                current_action = act_use
            else:
                current_action = act4
        elif step_idx % stride == 0:
            prompt = format_telemetry_prompt(
                sd,
                robot_spec=engine.robot,
                env_spec=engine.env,
                step_idx=step_idx,
                active_incidents=[i.to_dict() for i in engine.incidents.active],
            )
            decoded, gen_tokens, latency_ms = runner.generate(prompt, max_new_tokens=64)
            act4, is_valid_json, _ = extract_action_from_text(decoded)
            if engine.action_dim != 4:
                act_use = np.zeros(engine.action_dim, dtype=np.float32)
                m = min(4, engine.action_dim)
                act_use[:m] = act4[:m]
                current_action = act_use
            else:
                current_action = act4

            latencies_ms.append(float(latency_ms))
            tok_s = (float(gen_tokens) / max(1e-6, latency_ms / 1000.0)) if gen_tokens > 0 else 0.0
            tokens_per_sec_list.append(tok_s)
            valid_json_flags.append(bool(is_valid_json))
            structured_json_flags.append(False)
            rss_peak_mb = max(rss_peak_mb, get_process_rss_mb())
            cur_mps, cur_drv = get_mps_memory_mb()
            mps_alloc_mb = max(mps_alloc_mb, cur_mps)
            mps_driver_mb = max(mps_driver_mb, cur_drv)

        prev_vel = engine.vel.copy()
        next_obs, next_sd = engine.step(
            current_action,
            dt=FIXED_CONTROL_DT,
            fixed_step=True,
            render_vision=False,
        )
        next_agl = max(0.0, float(engine.pos[2]) - engine.terrain_height(float(engine.pos[0]), float(engine.pos[1])))
        agl_samples.append(next_agl)
        rew, components = compute_reward(
            reward_cfg,
            prev_dist_goal=prev_dist_goal,
            state_dict=next_sd,
            events=next_sd.get("events"),
            bounds_m=engine.env.bounds_m,
            robot_category=engine.robot.category,
        )
        prev_dist_goal = float(next_sd.get("dist_goal_m", 0.0))
        dist_goals.append(prev_dist_goal)
        total_reward += float(rew)
        for component, value in components.items():
            reward_components[component] = reward_components.get(component, 0.0) + value
        sim_steps += 1

        min_clearance = min(min_clearance, float(next_sd.get("min_lidar_m", 25.0)))
        crashed = bool(next_sd.get("crashed", False))
        if crashed:
            collisions += 1
        for ev in next_sd.get("events", []):
            if isinstance(ev, dict) and ev.get("kind") == "waypoint_reached":
                waypoints_reached += 1

        is_last = (step_idx == n_steps - 1)
        terminated = crashed
        truncated = (not terminated) and is_last
        done = terminated or truncated

        rec = _build_transition_record(
            step_num=base_step_offset + step_idx + 1,
            ep_step=step_idx + 1,
            obs=obs,
            action=current_action,
            reward=rew,
            next_obs=next_obs,
            done=done,
            terminated=terminated,
            truncated=truncated,
            state_dict=next_sd,
            task="obstacle_avoidance",
        )
        ds.record(rec)
        bc_pairs.append((obs.copy(), current_action.copy()))

        obs = next_obs
        sd = next_sd

        if progress_cb and (step_idx + 1) % max(1, n_steps // 10) == 0:
            pct = 20.0 + 65.0 * ((step_idx + 1) / float(n_steps))
            progress_cb(round(pct, 1), f"Local ~1B step {step_idx + 1}/{n_steps}")

        if crashed:
            break

    ds.flush()

    bc_distill_loss: Optional[float] = None
    if run_bc_distill and bc_pairs:
        if progress_cb:
            progress_cb(90.0, "Running 1-epoch BC distillation into EdgeMLPPolicy...")
        bc_distill_loss = _distill_bc_one_epoch(
            bc_pairs,
            obs_dim=engine.obs_dim,
            action_dim=engine.action_dim,
            seed=int(seed),
        )

    rss_peak_mb = max(rss_peak_mb, get_process_rss_mb())
    cur_mps, cur_drv = get_mps_memory_mb()
    mps_alloc_mb = max(mps_alloc_mb, cur_mps)
    mps_driver_mb = max(mps_driver_mb, cur_drv)

    num_inf = len(latencies_ms)
    mean_lat = float(np.mean(latencies_ms)) if num_inf else 0.0
    p50_lat = float(np.percentile(latencies_ms, 50)) if num_inf else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if num_inf else 0.0
    mean_tps = float(np.mean(tokens_per_sec_list)) if tokens_per_sec_list else 0.0
    valid_rate = float(np.mean([1.0 if v else 0.0 for v in valid_json_flags])) if valid_json_flags else 0.0
    structured_rate = float(np.mean([1.0 if v else 0.0 for v in structured_json_flags])) if structured_json_flags else 0.0
    final_dist_val = float(dist_goals[-1]) if dist_goals else prev_dist_goal

    out_dir = Path(report_dir) if report_dir is not None else RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    report_path = Path(output_json) if output_json is not None else (out_dir / f"local_1b_experiment_{ts}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    constraints = list(getattr(runner, "hardware_constraints", []) or [])
    status = "completed"
    if any("fallback" in c for c in constraints):
        status = "completed_with_fallback"

    report: Dict[str, Any] = {
        "model_id": runner.model_id,
        "architecture": runner.architecture,
        "param_count": int(runner.param_count),
        "within_2b_cap": int(runner.param_count) <= MAX_MODEL_PARAMS,
        "dtype": str(runner.dtype),
        "device": str(runner.device),
        "preset_id": env.id,
        "seed": int(seed),
        "decision_stride": stride,
        "load_time_s": float(runner.load_time_s),
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_load_mb": round(rss_after_load_mb, 2),
        "rss_peak_mb": round(rss_peak_mb, 2),
        "mps_allocated_mb": round(mps_alloc_mb, 2),
        "mps_driver_allocated_mb": round(mps_driver_mb, 2),
        "num_inferences": int(num_inf),
        "mean_latency_ms": round(mean_lat, 2),
        "p50_latency_ms": round(p50_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "mean_tokens_per_sec": round(mean_tps, 2),
        "valid_json_rate": round(valid_rate, 4),
        "structured_json_rate": round(structured_rate, 4),
        "use_control_bridge": bool(use_control_bridge),
        "adapted_control_config": (
            bridge.config.to_dict()
            if bridge is not None
            else (control_config.to_dict() if control_config is not None else None)
        ),
        "lora_adapter_path": getattr(runner, "lora_adapter_path", None),
        "sim_steps": int(sim_steps),
        "sim_time_s": round(sim_steps * FIXED_CONTROL_DT, 4),
        "total_reward": round(total_reward, 4),
        "reward_components": {key: round(value, 4) for key, value in reward_components.items()},
        "mean_dist_goal_m": round(float(np.mean(dist_goals)) if dist_goals else prev_dist_goal, 3),
        "final_dist_goal_m": round(final_dist_val, 3),
        "goal_progress_m": round(init_dist_goal - final_dist_val, 3),
        "min_agl_m": round(float(min(agl_samples)) if agl_samples else 0.0, 3),
        "mean_agl_m": round(float(np.mean(agl_samples)) if agl_samples else 0.0, 3),
        "min_clearance_m": round(min_clearance, 3),
        "collisions": int(collisions),
        "waypoints_reached": int(waypoints_reached),
        "bc_distill_loss": bc_distill_loss,
        "hardware_constraints": constraints,
        "status": status,
        "report_path": str(report_path.resolve()),
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb(100.0, f"Local ~1B experiment completed ({report['device']}, {report['mean_latency_ms']} ms/inf)")

    return report


__all__ = [
    "DEFAULT_LOCAL_1B_MODEL_ID",
    "DEFAULT_LORA_ADAPTER_DIR",
    "HFLocalLLMRunner",
    "MAX_MODEL_PARAMS",
    "extract_action_from_text",
    "format_telemetry_prompt",
    "get_mps_memory_mb",
    "get_process_rss_mb",
    "run_local_1b_experiment",
]
