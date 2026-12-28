"""Read newline-delimited JSON from a flight-controller adapter and print decisions."""

import json
import sys
import time
from dataclasses import asdict

from . import Box, Limits, MapFrame, MissionSupervisor, Telemetry

MAX_MESSAGE_BYTES = 128 * 1024


def main() -> None:
    supervisor = None
    stdin = sys.stdin.buffer
    while raw := stdin.readline(MAX_MESSAGE_BYTES + 1):
        if len(raw) > MAX_MESSAGE_BYTES:
            while raw and not raw.endswith(b"\n"):
                raw = stdin.readline(MAX_MESSAGE_BYTES + 1)
            print('{"error":"message_too_large"}', flush=True)
            continue
        try:
            msg = json.loads(raw)
            kind = msg["type"]
            if kind == "mission":
                settings = dict(msg["limits"])
                settings["geofence"] = Box(**settings["geofence"])
                supervisor = MissionSupervisor(Limits(**settings), msg["waypoints"])
                result = {"accepted": True}
            elif supervisor is None:
                raise ValueError("Send a mission first")
            elif kind == "map":
                frame = MapFrame(msg["time_s"], tuple(Box(**box) for box in msg["verified_free"]),
                                 tuple(Box(**box) for box in msg.get("occupied", ())))
                result = {"accepted": supervisor.update_map(frame)}
            elif kind == "telemetry":
                sample = Telemetry(**msg["sample"])
                result = asdict(supervisor.tick(sample, msg.get("now_s", time.monotonic())))
            elif kind == "select_route":
                result = {"accepted": supervisor.select_route(msg["plan_id"], msg["choice"])}
            else:
                raise ValueError("Unknown message type")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            result = {"error": str(error)}
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
