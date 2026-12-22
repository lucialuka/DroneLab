"""Local ~1B LLM structured dynamic-system control SFT & LoRA training pipeline.

Generates curated flight-control demonstrations from CascadedDynamicController inside
DroneLab's fixed-dt PhysicsEngine, runs completion-masked PEFT LoRA fine-tuning of
Qwen/Qwen2.5-1.5B-Instruct on Apple M4 MPS (with safe CPU fp32 fallback), and runs a
3-way closed-loop comparison report.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from backend.catalog import get_default_robot
from backend.config import MODELS_DIR, RUNS_DIR
from backend.control import (
    ControlEngineeringConfig,
    StructuredDroneState,
    StructuredLLMControlBridge,
)
from backend.gis import get_default_environment, get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.local_llm_experiment import (
    DEFAULT_LOCAL_1B_MODEL_ID,
    DEFAULT_LORA_ADAPTER_DIR,
    HFLocalLLMRunner,
    get_mps_memory_mb,
    get_process_rss_mb,
    run_local_1b_experiment,
)

CONTROL_SYSTEM_PROMPT = (
    "You are a UAV dynamic-system guidance controller. "
    "Respond strictly with valid JSON matching the requested schema."
)


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def collect_structured_control_sft_dataset(
    num_examples: int = 160,
    seed: int = 42,
    presets: Sequence[str] = ("urban_corridor", "open_arena"),
    control_config: Optional[ControlEngineeringConfig] = None,
) -> List[Dict[str, Any]]:
    """Collect balanced structured dynamic-system SFT demonstrations in fixed-dt PhysicsEngine."""
    n_target = max(8, int(num_examples))
    rng = np.random.default_rng(int(seed))
    cfg = control_config or ControlEngineeringConfig()
    robot = get_default_robot()
    bridge = StructuredLLMControlBridge(control_mode=robot.control_mode, config=cfg)

    env_pool = []
    for pid in presets:
        p = get_preset_by_id(pid)
        if p is not None:
            env_pool.append(p)
    if not env_pool:
        env_pool.append(get_default_environment())

    scenarios = (
        "goto_waypoint",
        "avoid_obstacle",
        "low_agl_recovery",
        "wind_disturbance",
        "hover_hold",
        "attitude_recovery",
    )

    examples: List[Dict[str, Any]] = []
    per_rollout = 4

    idx = 0
    while len(examples) < n_target:
        scenario = scenarios[idx % len(scenarios)]
        env_base = env_pool[idx % len(env_pool)].model_copy(deep=True)
        idx += 1

        if scenario == "wind_disturbance":
            env_base.physics.wind_mps = [
                float(rng.uniform(-4.0, 4.0)),
                float(rng.uniform(-4.0, 4.0)),
                float(rng.uniform(-0.6, 0.6)),
            ]
            env_base.physics.turbulence_intensity = float(rng.uniform(0.15, 0.35))

        engine = PhysicsEngine(robot.model_copy(deep=True), env_base)
        engine.reset(seed=int(seed) + idx * 31)

        # Inject diverse initial state perturbations while remaining valid inside env
        th0 = engine.terrain_height(float(engine.pos[0]), float(engine.pos[1]))
        if scenario == "low_agl_recovery":
            engine.pos[2] = th0 + float(rng.uniform(0.65, 1.35))
            engine.vel[2] = float(rng.uniform(-2.0, -0.4))
        elif scenario == "attitude_recovery":
            engine.pos[2] = th0 + float(rng.uniform(3.5, 7.5))
            engine.quat = _euler_to_quat(
                float(rng.uniform(-0.32, 0.32)),
                float(rng.uniform(-0.32, 0.32)),
                float(rng.uniform(-math.pi, math.pi)),
            )
            engine.vel = rng.uniform(-2.5, 2.5, size=3)
        elif scenario == "hover_hold":
            goal = engine.current_goal().copy()
            engine.pos = goal + rng.uniform(-1.0, 1.0, size=3)
            engine.pos[2] = max(th0 + 2.5, float(engine.pos[2]))
            engine.vel = rng.uniform(-0.6, 0.6, size=3)
        elif scenario == "avoid_obstacle" and env_base.buildings:
            b = env_base.buildings[int(rng.integers(0, len(env_base.buildings)))]
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = max(float(b.size[0]), float(b.size[1])) * 0.5 + float(rng.uniform(1.8, 3.4))
            engine.pos[0] = float(b.position[0]) + rad * math.cos(ang)
            engine.pos[1] = float(b.position[1]) + rad * math.sin(ang)
            th_b = engine.terrain_height(float(engine.pos[0]), float(engine.pos[1]))
            engine.pos[2] = th_b + float(rng.uniform(3.0, min(10.0, max(4.0, float(b.size[2]) - 1.0))))
            engine.vel = np.array([-math.cos(ang) * 1.5, -math.sin(ang) * 1.5, 0.0], dtype=np.float64)
        else:
            engine.pos[0] += float(rng.uniform(-6.0, 6.0))
            engine.pos[1] += float(rng.uniform(-6.0, 6.0))
            th_r = engine.terrain_height(float(engine.pos[0]), float(engine.pos[1]))
            engine.pos[2] = th_r + float(rng.uniform(2.5, 9.0))
            engine.vel = rng.uniform(-2.0, 2.0, size=3)
            engine.quat = _euler_to_quat(
                float(rng.uniform(-0.15, 0.15)),
                float(rng.uniform(-0.15, 0.15)),
                float(rng.uniform(-math.pi, math.pi)),
            )

        engine._update_lidar()
        engine._update_sensors(render_vision=False)
        last_action = np.zeros(4, dtype=np.float32)
        prev_vel = engine.vel.copy()

        for step_idx in range(per_rollout * 6):
            if len(examples) >= n_target:
                break
            sd = engine.get_state_dict()
            agl = max(0.0, float(engine.pos[2]) - engine.terrain_height(float(engine.pos[0]), float(engine.pos[1])))
            st = StructuredDroneState.from_state_dict(
                sd,
                agl_m=agl,
                last_action=last_action,
                control_mode=engine.robot.control_mode,
                max_lidar_range_m=float(engine.robot.sensors.lidar_max_range_m),
                lidar_fov_deg=float(engine.robot.sensors.lidar_fov_deg),
                prev_vel=prev_vel,
                dt=FIXED_CONTROL_DT,
            )
            cmd = bridge.controller.compute_reference_command(st)
            cmd_compact = {
                "mode": cmd.mode,
                "vx": round(float(cmd.vx), 2),
                "vy": round(float(cmd.vy), 2),
                "vz": round(float(cmd.vz), 2),
                "ax_ff": round(float(cmd.ax_ff), 2),
                "ay_ff": round(float(cmd.ay_ff), 2),
                "az_ff": round(float(cmd.az_ff), 2),
                "yaw_rate": round(float(cmd.yaw_rate), 2),
            }
            if step_idx % 6 == 0:
                hazards: List[str] = []
                if scenario == "wind_disturbance":
                    hazards.append("wind_gust")
                prompt = bridge.format_prompt(st, env_name=env_base.id, step_idx=step_idx, hazards=hazards)
                examples.append(
                    {
                        "scenario": scenario,
                        "env_id": env_base.id,
                        "prompt": prompt,
                        "target_json": json.dumps(cmd_compact, separators=(",", ":")),
                        "command": cmd_compact,
                        "state": st.to_dict(),
                    }
                )

            act = bridge.controller.compute_action(st, cmd, dt=FIXED_CONTROL_DT)
            prev_vel = engine.vel.copy()
            last_action = act
            _, next_sd = engine.step(act, dt=FIXED_CONTROL_DT, fixed_step=True, render_vision=False)
            if next_sd.get("crashed"):
                break

    return examples


def _tokenize_sft_example(
    tokenizer: Any,
    prompt: str,
    target_json: str,
    max_length: int = 768,
) -> Dict[str, torch.Tensor]:
    messages_prompt = [
        {"role": "system", "content": CONTROL_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            prompt_text = str(
                tokenizer.apply_chat_template(
                    messages_prompt,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            prompt_text = str(
                tokenizer.apply_chat_template(
                    messages_prompt,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    else:
        prompt_text = f"{CONTROL_SYSTEM_PROMPT}\n\n{prompt}\n"

    eos = tokenizer.eos_token or ""
    full_text = prompt_text + target_json + eos

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    if len(labels) < len(full_ids):
        labels.extend([-100] * (len(full_ids) - len(labels)))
    input_t = torch.tensor(full_ids, dtype=torch.long)
    attn_t = torch.ones_like(input_t)
    label_t = torch.tensor(labels, dtype=torch.long)
    return {"input_ids": input_t, "attention_mask": attn_t, "labels": label_t}


def train_qwen_lora_controller(
    model_id: str = DEFAULT_LOCAL_1B_MODEL_ID,
    output_dir: Optional[Path] = None,
    dataset: Optional[Sequence[Dict[str, Any]]] = None,
    num_examples: int = 160,
    epochs: int = 3,
    lr: float = 2e-4,
    grad_accum: int = 4,
    max_length: int = 768,
    seed: int = 42,
    device: str = "auto",
    control_config: Optional[ControlEngineeringConfig] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Fine-tune local ~1B causal LM with completion-masked PEFT LoRA on structured control data."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    out_path = Path(output_dir or DEFAULT_LORA_ADAPTER_DIR).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = control_config or ControlEngineeringConfig()

    sft_data = list(dataset) if dataset is not None else collect_structured_control_sft_dataset(
        num_examples=num_examples,
        seed=seed,
        control_config=cfg,
    )
    if not sft_data:
        raise ValueError("SFT dataset is empty")

    if progress_cb:
        progress_cb(5.0, f"Loading tokenizer and base model {model_id}...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenized = [
        _tokenize_sft_example(tokenizer, ex["prompt"], ex["target_json"], max_length=max_length)
        for ex in sft_data
    ]

    # Filter any example where completion got truncated away
    tokenized = [t for t in tokenized if bool((t["labels"] != -100).any().item())]
    if not tokenized:
        raise ValueError("All tokenized examples had empty completion labels")

    req_dev = (device or "auto").lower()
    candidates: List[Tuple[str, torch.dtype]] = []
    if req_dev == "cpu":
        candidates.append(("cpu", torch.float32))
    elif req_dev == "mps" and torch.backends.mps.is_available():
        candidates.extend([("mps", torch.bfloat16), ("cpu", torch.float32)])
    else:
        if torch.backends.mps.is_available():
            candidates.append(("mps", torch.bfloat16))
        candidates.append(("cpu", torch.float32))

    rss_before = get_process_rss_mb()
    rss_peak = rss_before
    chosen_dev = "cpu"
    chosen_dtype = "torch.float32"
    loss_history: List[Dict[str, Any]] = []
    constraints: List[str] = []
    t_train_start = time.perf_counter()
    peft_model: Any = None
    trainable_params = 0
    total_params = 0

    for dev_name, dt_val in candidates:
        try:
            try:
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=dt_val,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
            except Exception:
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=dt_val,
                    low_cpu_mem_usage=True,
                )
            base_model.config.use_cache = False
            if hasattr(base_model, "gradient_checkpointing_enable"):
                try:
                    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
            base_model = base_model.to(dev_name)

            lora_cfg = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
                bias="none",
            )
            peft_model = get_peft_model(base_model, lora_cfg)
            peft_model.train()
            trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in peft_model.parameters())

            optimizer = torch.optim.AdamW(
                [p for p in peft_model.parameters() if p.requires_grad],
                lr=float(lr),
                weight_decay=0.01,
            )

            loss_history = []
            accum = max(1, int(grad_accum))
            nan_hit = False

            for ep in range(1, max(1, int(epochs)) + 1):
                perm = rng.permutation(len(tokenized))
                ep_losses: List[float] = []
                optimizer.zero_grad(set_to_none=True)
                for step_i, idx in enumerate(perm):
                    sample = tokenized[int(idx)]
                    batch = {k: v.unsqueeze(0).to(dev_name) for k, v in sample.items()}
                    out = peft_model(**batch)
                    loss = out.loss
                    if not torch.isfinite(loss):
                        nan_hit = True
                        break
                    (loss / float(accum)).backward()
                    ep_losses.append(float(loss.detach().cpu().item()))

                    if ((step_i + 1) % accum == 0) or (step_i + 1 == len(perm)):
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in peft_model.parameters() if p.requires_grad],
                            1.0,
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                    rss_peak = max(rss_peak, get_process_rss_mb())
                    if progress_cb and ((step_i + 1) % 8 == 0 or (step_i + 1) == len(perm)):
                        running_l = float(np.mean(ep_losses))
                        frac = ((ep - 1) + (step_i + 1) / float(len(perm))) / float(max(1, epochs))
                        progress_cb(
                            round(15.0 + 75.0 * frac, 1),
                            f"LoRA ep {ep}/{epochs} step {step_i + 1}/{len(perm)} ({dev_name}, loss={running_l:.4f})",
                        )

                if nan_hit:
                    raise RuntimeError(f"Non-finite loss encountered on {dev_name}/{dt_val}")

                mean_ep_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
                loss_history.append({"epoch": ep, "mean_loss": round(mean_ep_loss, 5), "steps": len(ep_losses)})
                if progress_cb:
                    pct = 15.0 + 75.0 * (ep / float(max(1, epochs)))
                    progress_cb(round(pct, 1), f"LoRA epoch {ep}/{epochs} ({dev_name}, loss={mean_ep_loss:.4f})")

            chosen_dev = dev_name
            chosen_dtype = str(dt_val)
            break
        except Exception as exc:
            constraints.append(f"fallback_from_{dev_name}_{dt_val}:{type(exc).__name__}:{str(exc)[:160]}")
            peft_model = None
            if dev_name == "mps" and torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
            continue

    if peft_model is None:
        raise RuntimeError(f"LoRA training failed across all devices: {constraints}")

    elapsed_s = round(time.perf_counter() - t_train_start, 3)
    mps_alloc_mb, mps_driver_mb = get_mps_memory_mb()

    # Save reusable LoRA adapter + tokenizer + structured control metadata
    peft_model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    # Free GPU memory cleanly before evaluation
    del peft_model
    if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass

    meta = {
        "base_model_id": model_id,
        "adapter_dir": str(out_path),
        "schema_version": "structured_control_v1",
        "lora_r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "num_examples": len(tokenized),
        "epochs": int(epochs),
        "learning_rate": float(lr),
        "device": chosen_dev,
        "dtype": chosen_dtype,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "train_time_s": elapsed_s,
        "loss_history": loss_history,
        "initial_loss": loss_history[0]["mean_loss"] if loss_history else None,
        "final_loss": loss_history[-1]["mean_loss"] if loss_history else None,
        "rss_before_mb": round(rss_before, 2),
        "rss_peak_mb": round(rss_peak, 2),
        "mps_allocated_mb": round(mps_alloc_mb, 2),
        "mps_driver_allocated_mb": round(mps_driver_mb, 2),
        "hardware_constraints": constraints,
        "control_config": cfg.to_dict(),
        "created_at": int(time.time()),
    }
    (out_path / "control_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb(100.0, f"Saved LoRA adapter to {out_path}")
    return meta


def evaluate_llm_controller_comparison(
    model_id: str = DEFAULT_LOCAL_1B_MODEL_ID,
    lora_adapter_dir: Optional[Path] = None,
    preset_id: str = "urban_corridor",
    max_steps: int = 150,
    decision_stride: int = 15,
    seeds: Sequence[int] = (42,),
    device: str = "auto",
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run 3-way closed-loop evaluation comparing raw zero-shot, controller bridge, and LoRA+controller."""
    adapter_p = Path(lora_adapter_dir or DEFAULT_LORA_ADAPTER_DIR).expanduser().resolve()
    out_path = Path(output_json or (RUNS_DIR / "local_1b_control_eval.json")).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    modes = [
        ("raw_zeroshot_direct", False, None, False),
        ("zeroshot_with_controller", True, None, False),
        ("lora_trained_with_controller", True, str(adapter_p), True),
    ]

    mode_summaries: Dict[str, Any] = {}
    for mode_name, use_bridge, lora_path, auto_lora in modes:
        runner = HFLocalLLMRunner(
            model_id=model_id,
            device_pref=device,
            lora_adapter_path=lora_path,
            auto_load_lora=auto_lora,
        )
        per_seed: List[Dict[str, Any]] = []
        for s in seeds:
            ds_tmp = DatasetPipeline(
                jsonl_path=out_path.parent / f"_eval_{mode_name}_{s}.jsonl",
                exports_dir=out_path.parent / "_eval_exports",
            )
            rep = run_local_1b_experiment(
                model_id=model_id,
                preset_id=preset_id,
                max_steps=max_steps,
                decision_stride=decision_stride,
                run_bc_distill=False,
                use_control_bridge=use_bridge,
                lora_adapter_path=lora_path,
                auto_load_lora=auto_lora,
                seed=int(s),
                device=device,
                output_json=out_path.parent / f"_eval_{mode_name}_{s}.json",
                dataset_pipeline=ds_tmp,
                model_runner=runner,
            )
            per_seed.append(rep)

        mode_summaries[mode_name] = {
            "use_control_bridge": use_bridge,
            "lora_adapter_path": getattr(runner, "lora_adapter_path", None),
            "device": runner.device,
            "dtype": runner.dtype,
            "param_count": runner.param_count,
            "num_seeds": len(per_seed),
            "survival_steps": round(float(np.mean([r["sim_steps"] for r in per_seed])), 2),
            "crash_rate": round(float(np.mean([1.0 if r["collisions"] > 0 else 0.0 for r in per_seed])), 4),
            "min_agl_m": round(float(np.min([r["min_agl_m"] for r in per_seed])), 3),
            "mean_agl_m": round(float(np.mean([r["mean_agl_m"] for r in per_seed])), 3),
            "valid_json_rate": round(float(np.mean([r["valid_json_rate"] for r in per_seed])), 4),
            "structured_json_rate": round(float(np.mean([r["structured_json_rate"] for r in per_seed])), 4),
            "goal_progress_m": round(float(np.mean([r["goal_progress_m"] for r in per_seed])), 3),
            "final_dist_goal_m": round(float(np.mean([r["final_dist_goal_m"] for r in per_seed])), 3),
            "min_clearance_m": round(float(np.min([r["min_clearance_m"] for r in per_seed])), 3),
            "total_reward": round(float(np.mean([r["total_reward"] for r in per_seed])), 4),
            "mean_latency_ms": round(float(np.mean([r["mean_latency_ms"] for r in per_seed])), 2),
            "peak_rss_mb": round(float(np.max([r["rss_peak_mb"] for r in per_seed])), 2),
            "mps_allocated_mb": round(float(np.max([r["mps_allocated_mb"] for r in per_seed])), 2),
            "runs": per_seed,
        }

        del runner
        if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    report = {
        "model_id": model_id,
        "lora_adapter_dir": str(adapter_p),
        "preset_id": preset_id,
        "max_steps": int(max_steps),
        "decision_stride": int(decision_stride),
        "seeds": [int(s) for s in seeds],
        "comparison": mode_summaries,
        "created_at": int(time.time()),
        "report_path": str(out_path),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = [
    "CONTROL_SYSTEM_PROMPT",
    "collect_structured_control_sft_dataset",
    "evaluate_llm_controller_comparison",
    "train_qwen_lora_controller",
]
