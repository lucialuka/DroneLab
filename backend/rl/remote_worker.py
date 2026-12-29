"""Run the regular DroneLab trainers in an isolated SSH workspace."""

from __future__ import annotations

import json
import shutil
import signal
import threading
import time
from pathlib import Path
from typing import Any

from backend.catalog.robot_catalog import get_default_robot
from backend.gis.presets import get_default_environment
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.headless_trainer import HeadlessRLTrainer
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import EnvironmentSpec, RLConfig, RobotSpec, SimFrame


def run_training(run_dir: Path) -> None:
    spec = json.loads((run_dir / "job_spec.json").read_text(encoding="utf-8"))
    config = RLConfig.model_validate({**spec["rl_config"], "execution_target": "local"})
    robot = RobotSpec.model_validate(spec["robot"]) if spec["robot"] else get_default_robot()
    env = EnvironmentSpec.model_validate(spec["env"]) if spec["env"] else get_default_environment()
    run_id = spec["run_id"]
    stopped = threading.Event()

    def stop(*_: Any) -> None:
        stopped.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    dataset = DatasetPipeline(jsonl_path=run_dir / "dataset_rollout.jsonl")
    checkpoint = run_dir / "remote_policy.pt"
    with (run_dir / "frames.jsonl").open("a", encoding="utf-8", buffering=1) as frames, (
        run_dir / "metrics.jsonl"
    ).open("a", encoding="utf-8", buffering=1) as metrics:
        def emit_frame(frame: dict[str, Any]) -> None:
            frame.update(run_id=run_id, execution_mode="remote_ssh", local_compute_pct=0.0)
            frames.write(json.dumps(frame) + "\n")

        def record_dataset(row: dict[str, Any]) -> None:
            row.update(run_id=run_id, execution_mode="remote_ssh")
            dataset.record(row)

        if spec.get("headless") is not None:
            trainer = HeadlessRLTrainer(robot=robot, env=env, config=config)

            def rollout(step, obs, actions, rewards, infos):
                for index, (action, reward, info) in enumerate(zip(actions, rewards, infos)):
                    state = info["state"]
                    row = {
                        **state, "step": step + index, "episode": info["episode_idx"],
                        "episode_step": info["episode_step"], "env_id": index,
                        "control_source": "ai_policy", "action": action.tolist(),
                        "obs": obs[index].tolist(), "reward": float(reward), "dt_s": info["dt_s"],
                        "reward_components": info["reward_components"],
                    }
                    record_dataset(row)
                first = infos[0]
                state = first["state"]
                frame = SimFrame(
                    mode="training", control_source="ai_policy", step=step,
                    episode=first["episode_idx"], episode_step=first["episode_step"],
                    state=state, reward=float(rewards[0]), reward_components=first["reward_components"],
                    battery=state.get("battery"), thermal=state.get("thermal"), earth_thermal=state.get("earth_thermal"),
                ).model_dump()
                emit_frame(frame)
                dataset.flush()

            def progress(pct: float, message: str) -> None:
                metrics.write(json.dumps({"progress": pct, "message": message}) + "\n")

            result = trainer.train(**spec["headless"], stop_event=stopped, progress_cb=progress, rollout_cb=rollout)
            if result.get("checkpoint_path"):
                shutil.copyfile(result["checkpoint_path"], checkpoint)
            exported = result.get("exported") or {}
            if exported.get("bundle_filename") and exported.get("path"):
                bundle = Path(exported["path"]).with_name(exported["bundle_filename"])
                shutil.copyfile(bundle, run_dir / "remote_deployment.zip")
        else:
            class StreamingDataset(DatasetPipeline):
                def record(self, transition: dict[str, Any]) -> None:
                    transition.update(run_id=run_id, execution_mode="remote_ssh")
                    super().record(transition)

            dataset = StreamingDataset(jsonl_path=run_dir / "dataset_rollout.jsonl")
            manager = OnlineRLManager(PhysicsEngine(robot, env), dataset=dataset, config=config)
            manager.start()
            try:
                while not stopped.is_set() and manager.episode < config.num_episodes:
                    start = time.monotonic()
                    frame = manager.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
                    emit_frame(frame)
                    if manager.step_count % 10 == 0:
                        metrics.write(json.dumps({key: frame[key] for key in (
                            "step", "episode", "reward", "episode_reward", "reward_components", "compute_budget",
                        ) if key in frame}) + "\n")
                        dataset.flush()
                    if manager.step_count % 500 == 0 and manager.last_checkpoint:
                        shutil.copyfile(manager.last_checkpoint, checkpoint)
                    stopped.wait(max(0.0, FIXED_CONTROL_DT - (time.monotonic() - start)))
            finally:
                dataset.flush()
                if manager.policy is not None:
                    path = manager.save_checkpoint(tag="remote")
                    shutil.copyfile(path, checkpoint)

    dataset.flush()
    (run_dir / "completed.json").write_text(json.dumps({"stopped": stopped.is_set()}), encoding="utf-8")
