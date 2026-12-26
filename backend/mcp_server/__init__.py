"""DroneLab Model Context Protocol (MCP) server package.

Exposes DroneLab's full simulation, physics, battery/thermal, global Earth
environment, RL training, tailored reward models, remote SSH compute, dataset
export, and Lucia AI copilot workflows to external MCP-compatible AI agents
(Antigravity, Claude Desktop, Cursor, Gemini CLI, etc.).
"""

from __future__ import annotations

from backend.mcp_server.client import (
    DEFAULT_API_URL,
    DroneLabAPIError,
    DroneLabClient,
    DroneLabClientError,
    DroneLabConnectionError,
)
from backend.mcp_server.server import (
    LATEST_PROTOCOL_VERSION,
    SERVER_NAME,
    SERVER_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    DroneLabMCPServer,
    PromptDefinition,
    ResourceDefinition,
    ToolDefinition,
    create_http_app,
    create_mcp_server,
)
from backend.mcp_server.tools import (
    register_all_prompts,
    register_all_resources,
    register_all_tools,
)

__version__ = SERVER_VERSION

__all__ = [
    "DEFAULT_API_URL",
    "DroneLabAPIError",
    "DroneLabClient",
    "DroneLabClientError",
    "DroneLabConnectionError",
    "DroneLabMCPServer",
    "LATEST_PROTOCOL_VERSION",
    "PromptDefinition",
    "ResourceDefinition",
    "SERVER_NAME",
    "SERVER_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "ToolDefinition",
    "__version__",
    "create_http_app",
    "create_mcp_server",
    "register_all_prompts",
    "register_all_resources",
    "register_all_tools",
]
