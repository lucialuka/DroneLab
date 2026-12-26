"""CLI entrypoint for the DroneLab MCP server (`python -m backend.mcp_server`).

Examples:
    # Default stdio JSON-RPC 2.0 transport talking to running DroneLab backend
    python -m backend.mcp_server

    # Point at a custom backend URL
    python -m backend.mcp_server --api-url http://127.0.0.1:8420

    # Embedded in-process mode (no separate uvicorn server needed)
    python -m backend.mcp_server --embedded

    # Optional HTTP / SSE mode for remote or browser-based MCP clients
    python -m backend.mcp_server --transport http --host 127.0.0.1 --port 8421
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import List, Optional

from backend.mcp_server.client import DEFAULT_API_URL
from backend.mcp_server.server import create_http_app, create_mcp_server


def _configure_stderr_logging(level_name: str) -> None:
    """Route ALL logging strictly to stderr so stdio JSON-RPC stdout stays pristine."""
    level = getattr(logging, level_name.upper(), logging.WARNING)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(level)


def _env_truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.mcp_server",
        description="DroneLab Model Context Protocol (MCP) server (stdio JSON-RPC 2.0 and HTTP/SSE).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default=os.getenv("DRONELAB_MCP_TRANSPORT", "stdio").strip().lower() or "stdio",
        help="Transport mode: 'stdio' (default for Claude Desktop/Cursor/Antigravity/Gemini CLI) or 'http' (Streamable HTTP + SSE).",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("DRONELAB_API_URL", DEFAULT_API_URL),
        help=f"Running DroneLab FastAPI backend URL (default: {DEFAULT_API_URL} or DRONELAB_API_URL).",
    )
    parser.add_argument(
        "--embedded",
        action="store_true",
        default=_env_truthy("DRONELAB_MCP_EMBEDDED"),
        help="Run DroneLab backend in-process (no separate uvicorn process required).",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("DRONELAB_MCP_HOST", "127.0.0.1"),
        help="Bind host for --transport http (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("DRONELAB_MCP_PORT", "8421")),
        help="Bind port for --transport http (default: 8421).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=os.getenv("DRONELAB_MCP_LOG_LEVEL", "WARNING").upper(),
        help="Log verbosity (written exclusively to stderr).",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print available MCP tools as JSON and exit (diagnostic helper).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_stderr_logging(args.log_level)

    server = create_mcp_server(api_url=args.api_url, embedded=bool(args.embedded))

    if args.list_tools:
        payload = {
            "server": server.name,
            "version": server.version,
            "tools": [t.to_mcp_dict() for t in server.tools.values()],
            "resources": [r.to_mcp_dict() for r in server.resources.values()],
            "prompts": [p.to_mcp_dict() for p in server.prompts.values()],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        sys.stdout.flush()
        return 0

    if args.transport == "http":
        import uvicorn

        http_app = create_http_app(server)
        uvicorn.run(
            http_app,
            host=args.host,
            port=args.port,
            log_level=args.log_level.lower(),
        )
        return 0

    try:
        asyncio.run(server.run_stdio())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
