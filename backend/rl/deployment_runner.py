"""Standalone ONNX policy inference and replay test for the exported vehicle."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort


class Policy:
    def __init__(self, directory: Path | str = Path(__file__).resolve().parent):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "deployment.json").read_text(encoding="utf-8"))
        self.layout = self.manifest["observations"]
        self.actions = self.manifest["actions"]
        self.normalization = self.manifest["normalization"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.directory / "policy.onnx"), sess_options=options, providers=["CPUExecutionProvider"],
        )

    def pack(self, observation: list[float] | dict[str, float | None]) -> np.ndarray:
        if isinstance(observation, dict):
            values = []
            for field in self.layout:
                number = observation[field["name"]]
                if number is None:
                    number = field["missing_value"]
                value = float(number) / field["divide_by"]
                if not np.isfinite(value):
                    raise ValueError(f"Nonfinite sensor reading for {field['name']}")
                bounds = field["clip"]
                values.append(float(np.clip(value, *bounds)) if bounds else value)
            observation = values
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (len(self.layout),) or not np.isfinite(obs).all():
            raise ValueError(f"Expected {len(self.layout)} finite observation fields")
        if self.normalization:
            norm = self.normalization
            obs = np.clip((obs - np.asarray(norm["mean"], dtype=np.float32))
                          / np.asarray(norm["std"], dtype=np.float32), -norm["clip"], norm["clip"])
        return obs[np.newaxis, :]

    def __call__(self, observation: list[float] | dict[str, float | None]) -> list[float]:
        values = self.session.run(["action"], {"obs": self.pack(observation)})[0]
        if values.shape != (1, len(self.actions)) or not np.isfinite(values).all():
            raise ValueError("Policy returned an invalid action vector")
        return values[0].tolist()

    def check_target(self) -> None:
        target = self.manifest["target"]["platform"]
        machine = {"aarch64": "arm64", "arm64": "arm64", "amd64": "x86_64"}.get(
            platform.machine().lower(), platform.machine().lower()
        )
        if not target == f"{platform.system().lower()}-{machine}":
            raise ValueError(f"Expected {target}. This host is {platform.system().lower()}-{machine}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="Read observations from standard input")
    parser.add_argument("--check-target", action="store_true", help="Check the configured platform and policy rate")
    args = parser.parse_args()
    policy = Policy()
    if args.stream:
        policy.check_target()
        for line in sys.stdin:
            if line.strip():
                print(json.dumps(dict(zip(policy.actions, policy(json.loads(line))))), flush=True)
        return

    if args.check_target:
        policy.check_target()
    reference = json.loads((policy.directory / "self_test.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(policy(reference["observation"]), reference["action"], atol=2e-4, rtol=1e-3)
    timings = []
    for _ in range(100):
        start = perf_counter()
        policy(reference["observation"])
        timings.append((perf_counter() - start) * 1000)
    p95 = float(np.percentile(timings, 95))
    limit = 1000 / policy.manifest["target"]["policy_rate_hz"]
    print(f"Replay passed. Inference p95 {p95:.2f} ms. Policy period {limit:.2f} ms.")
    if args.check_target and p95 > limit:
        raise SystemExit("The measured policy latency exceeds the configured control period.")


if __name__ == "__main__":
    main()
