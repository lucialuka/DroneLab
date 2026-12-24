"""Entry point the desktop app uses to run DroneLab as its own private service.

Binds 127.0.0.1 only, serves the built UI, requires the app's per-launch token on
the API, and exits when the app's stdin pipe closes (so it never outlives the app).
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time

DEFAULT_PORT = 47821


def _bind(preferred: int) -> socket.socket:
    # A stable port keeps the UI's origin, and so its saved settings, across launches.
    for port in (preferred, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return sock
        except OSError:
            sock.close()
    raise OSError("Could not bind a local port.")


def _exit_when_parent_closes(server: object) -> None:
    def watch() -> None:
        try:
            while sys.stdin.buffer.read(1024):
                pass
        except (OSError, ValueError):
            pass
        server.should_exit = True  # type: ignore[attr-defined]
        time.sleep(8)
        os._exit(0)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="DroneLab local engine")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--ui-dir", default="")
    parser.add_argument("--watch-stdin", action="store_true")
    args = parser.parse_args()

    if not os.environ.get("DRONELAB_APP_TOKEN"):
        sys.exit("DRONELAB_APP_TOKEN is required.")
    sock = _bind(args.port)
    port = sock.getsockname()[1]
    os.environ["BACKEND_HOST"] = "127.0.0.1"
    os.environ["PORT"] = str(port)
    os.environ["DRONELAB_PUBLIC_MODE"] = "0"
    os.environ["CORS_ORIGINS"] = f"http://127.0.0.1:{port}"
    if args.ui_dir:
        os.environ["DRONELAB_UI_DIR"] = args.ui_dir
    print(f"DRONELAB_LISTENING {port}", flush=True)

    import uvicorn

    from backend.main import app

    server = uvicorn.Server(uvicorn.Config(app, log_level="info", access_log=False))
    if args.watch_stdin:
        _exit_when_parent_closes(server)
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
