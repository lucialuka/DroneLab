"""Standards-compliant Model Context Protocol (MCP) JSON-RPC 2.0 server.

Implements MCP spec 2024-11-05 and 2025-03-26 with zero external MCP SDK
dependencies so it runs cleanly inside DroneLab's standard Python venv:
- Stdio transport (newline-delimited JSON-RPC 2.0 on stdin/stdout; logs strictly to stderr)
- Optional HTTP/SSE transport via FastAPI (`POST /mcp` Streamable HTTP + `GET /sse` & `POST /messages`)
- Full support for `initialize`, `notifications/initialized`, `ping`, `logging/setLevel`,
  `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, `resources/read`,
  `prompts/list`, `prompts/get`, and JSON-RPC 2.0 batch requests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, TextIO, Union

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from backend import __version__
from backend.mcp_server.client import (
    DroneLabAPIError,
    DroneLabClient,
    DroneLabClientError,
    DroneLabConnectionError,
)

logger = logging.getLogger("dronelab.mcp.server")

SERVER_NAME = "dronelab-mcp"
SERVER_VERSION = __version__
LATEST_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

# Standard JSON-RPC 2.0 & MCP error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
RESOURCE_NOT_FOUND = -32002

ToolHandler = Callable[[Dict[str, Any]], Awaitable[Any]]
ResourceHandler = Callable[[], Awaitable[Any]]
PromptHandler = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]

_MCP_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "notice": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
    "alert": logging.CRITICAL,
    "emergency": logging.CRITICAL,
}


@dataclass
class ToolDefinition:
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: ToolHandler
    annotations: Optional[Dict[str, Any]] = None

    def to_mcp_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }
        if self.annotations:
            out["annotations"] = self.annotations
        return out


@dataclass
class ResourceDefinition:
    uri: str
    name: str
    description: str
    handler: ResourceHandler
    mime_type: str = "application/json"

    def to_mcp_dict(self) -> Dict[str, Any]:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
        }


@dataclass
class PromptDefinition:
    name: str
    description: str
    arguments: List[Dict[str, Any]] = field(default_factory=list)
    handler: Optional[PromptHandler] = None

    def to_mcp_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "arguments": self.arguments,
        }


def _jsonrpc_result(msg_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_error(msg_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


class DroneLabMCPServer:
    """Core JSON-RPC 2.0 MCP server dispatching tools, resources, and prompts."""

    def __init__(
        self,
        client: DroneLabClient,
        *,
        name: str = SERVER_NAME,
        version: str = SERVER_VERSION,
    ) -> None:
        self.client = client
        self.name = name
        self.version = version
        self.tools: Dict[str, ToolDefinition] = {}
        self.resources: Dict[str, ResourceDefinition] = {}
        self.prompts: Dict[str, PromptDefinition] = {}
        self.initialized: bool = False
        self.negotiated_protocol_version: str = LATEST_PROTOCOL_VERSION
        self.client_info: Dict[str, Any] = {}

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
        handler: ToolHandler,
        annotations: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.tools[name] = ToolDefinition(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
            annotations=annotations,
        )

    def register_resource(
        self,
        *,
        uri: str,
        name: str,
        description: str,
        handler: ResourceHandler,
        mime_type: str = "application/json",
    ) -> None:
        self.resources[uri] = ResourceDefinition(
            uri=uri,
            name=name,
            description=description,
            handler=handler,
            mime_type=mime_type,
        )

    def register_prompt(
        self,
        *,
        name: str,
        description: str,
        arguments: List[Dict[str, Any]],
        handler: PromptHandler,
    ) -> None:
        self.prompts[name] = PromptDefinition(
            name=name,
            description=description,
            arguments=arguments,
            handler=handler,
        )

    async def handle_message(
        self,
        raw_message: Union[str, bytes, Dict[str, Any], List[Any]],
    ) -> Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]:
        """Process a raw JSON-RPC 2.0 payload (string, bytes, dict, or batch list)."""
        if isinstance(raw_message, (bytes, bytearray)):
            try:
                raw_message = raw_message.decode("utf-8")
            except UnicodeDecodeError as exc:
                return _jsonrpc_error(None, PARSE_ERROR, f"Invalid UTF-8 payload: {exc}")

        if isinstance(raw_message, str):
            text = raw_message.strip()
            if not text:
                return None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return _jsonrpc_error(None, PARSE_ERROR, f"Parse error: {exc.msg}")
        else:
            parsed = raw_message

        if isinstance(parsed, list):
            if not parsed:
                return _jsonrpc_error(None, INVALID_REQUEST, "Empty JSON-RPC batch request.")
            responses: List[Dict[str, Any]] = []
            for item in parsed:
                resp = await self._handle_single(item)
                if resp is not None:
                    responses.append(resp)
            return responses or None

        return await self._handle_single(parsed)

    async def _handle_single(self, msg: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict):
            return _jsonrpc_error(None, INVALID_REQUEST, "JSON-RPC request must be a JSON object.")

        has_id = "id" in msg
        msg_id = msg.get("id")
        is_notification = not has_id

        if msg.get("jsonrpc") != "2.0":
            return _jsonrpc_error(msg_id, INVALID_REQUEST, "Invalid or missing 'jsonrpc': must be '2.0'.")

        method = msg.get("method")
        if not isinstance(method, str) or not method.strip():
            return _jsonrpc_error(msg_id, INVALID_REQUEST, "Invalid or missing 'method' string.")

        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if is_notification:
                return None
            return _jsonrpc_error(msg_id, INVALID_PARAMS, "'params' must be a JSON object.")

        # Handle notifications (never return a response)
        if method.startswith("notifications/"):
            if method == "notifications/initialized":
                self.initialized = True
                logger.info("MCP client completed initialization handshake.")
            elif method == "notifications/cancelled":
                logger.debug("Received cancellation notification: %s", params)
            return None

        if is_notification:
            # Per JSON-RPC 2.0, notifications with no id never produce a response.
            return None

        try:
            result = await self._dispatch_method(method, params)
            return _jsonrpc_result(msg_id, result)
        except _RPCError as exc:
            return _jsonrpc_error(msg_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            logger.exception("Unhandled error in MCP method %s", method)
            return _jsonrpc_error(msg_id, INTERNAL_ERROR, f"Internal server error: {exc}")

    async def _dispatch_method(self, method: str, params: Dict[str, Any]) -> Any:
        if method == "initialize":
            return self._handle_initialize(params)

        if method == "ping":
            return {}

        if method == "logging/setLevel":
            level_name = str(params.get("level", "")).lower().strip()
            if level_name not in _MCP_LOG_LEVELS:
                raise _RPCError(
                    INVALID_PARAMS,
                    f"Unsupported logging level '{level_name}'. Supported: {sorted(_MCP_LOG_LEVELS)}",
                )
            logging.getLogger("dronelab.mcp").setLevel(_MCP_LOG_LEVELS[level_name])
            return {}

        if method == "tools/list":
            return {"tools": [tool.to_mcp_dict() for tool in self.tools.values()]}

        if method == "tools/call":
            return await self._handle_tool_call(params)

        if method == "resources/list":
            return {"resources": [res.to_mcp_dict() for res in self.resources.values()]}

        if method == "resources/templates/list":
            return {"resourceTemplates": []}

        if method == "resources/read":
            return await self._handle_resource_read(params)

        if method == "prompts/list":
            return {"prompts": [p.to_mcp_dict() for p in self.prompts.values()]}

        if method == "prompts/get":
            return await self._handle_prompt_get(params)

        raise _RPCError(METHOD_NOT_FOUND, f"Method not found: '{method}'")

    def _handle_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        requested = str(params.get("protocolVersion") or "").strip()
        if requested in SUPPORTED_PROTOCOL_VERSIONS:
            negotiated = requested
        else:
            negotiated = LATEST_PROTOCOL_VERSION
        self.negotiated_protocol_version = negotiated
        if isinstance(params.get("clientInfo"), dict):
            self.client_info = dict(params["clientInfo"])

        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
                "logging": {},
            },
            "serverInfo": {
                "name": self.name,
                "version": self.version,
            },
            "instructions": (
                "DroneLab MCP Server enables end-to-end control of the DroneLab robotics & UAV "
                "simulation workbench: select or import drones (URDF/SDF/MJCF/STL/OBJ/GLB/STEP/USD/PX4), "
                "configure airframe/motor/propulsion/compute physics, tune sim2real battery & 3-node thermal "
                "models, set global Earth locations with atmospheric & solar thermal profiles, validate "
                "hardware/model compute realism, configure tailored per-case reward models, launch/stop RL "
                "training locally or via pure remote SSH execution, inspect live telemetry, export datasets, "
                "and consult Lucia AI."
            ),
        }

    async def _handle_tool_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise _RPCError(INVALID_PARAMS, "Missing required 'name' parameter for tools/call.")

        tool = self.tools.get(name)
        if tool is None:
            available = ", ".join(sorted(self.tools.keys()))
            raise _RPCError(INVALID_PARAMS, f"Unknown tool '{name}'. Available tools: {available}")

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            raise _RPCError(INVALID_PARAMS, "'arguments' for tools/call must be a JSON object.")

        # Validate required arguments declared in schema
        required = tool.input_schema.get("required") or []
        missing = [k for k in required if k not in arguments or arguments[k] is None]
        if missing:
            return _tool_error_result(
                error=f"Missing required argument(s) for '{name}': {', '.join(missing)}",
                tool=name,
                error_type="validation_error",
            )

        try:
            result = await tool.handler(arguments)
        except DroneLabConnectionError as exc:
            return _tool_error_result(
                error=str(exc),
                tool=name,
                error_type="connection_error",
                details={"api_url": exc.base_url},
            )
        except DroneLabAPIError as exc:
            return _tool_error_result(
                error=str(exc),
                tool=name,
                error_type="api_error",
                details={
                    "status_code": exc.status_code,
                    "endpoint": exc.endpoint,
                    "detail": exc.detail,
                    "payload": exc.payload,
                },
            )
        except (DroneLabClientError, ValueError, FileNotFoundError) as exc:
            return _tool_error_result(
                error=str(exc),
                tool=name,
                error_type="tool_error",
            )
        except Exception as exc:
            logger.exception("Tool '%s' raised unexpected exception", name)
            return _tool_error_result(
                error=f"Unexpected error in '{name}': {exc}",
                tool=name,
                error_type="internal_error",
            )

        is_error = isinstance(result, dict) and result.get("ok") is False
        text = result if isinstance(result, str) else json.dumps(result, indent=2, default=str)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": bool(is_error),
        }

    async def _handle_resource_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            raise _RPCError(INVALID_PARAMS, "Missing required 'uri' parameter for resources/read.")

        res = self.resources.get(uri)
        if res is None:
            raise _RPCError(RESOURCE_NOT_FOUND, f"Resource not found: '{uri}'")

        try:
            data = await res.handler()
        except DroneLabClientError as exc:
            raise _RPCError(INTERNAL_ERROR, str(exc)) from exc

        text = data if isinstance(data, str) else json.dumps(data, indent=2, default=str)
        return {
            "contents": [
                {
                    "uri": res.uri,
                    "mimeType": res.mime_type,
                    "text": text,
                }
            ]
        }

    async def _handle_prompt_get(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise _RPCError(INVALID_PARAMS, "Missing required 'name' parameter for prompts/get.")

        prompt = self.prompts.get(name)
        if prompt is None or prompt.handler is None:
            raise _RPCError(INVALID_PARAMS, f"Unknown prompt: '{name}'")

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            raise _RPCError(INVALID_PARAMS, "'arguments' for prompts/get must be a JSON object.")

        return await prompt.handler(arguments)

    # ------------------------------------------------------------------
    # Stdio JSON-RPC 2.0 Transport
    # ------------------------------------------------------------------

    async def run_stdio(
        self,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
    ) -> None:
        """Serve MCP JSON-RPC 2.0 over stdin/stdout (strictly stdout-clean)."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        async with self.client:
            while True:
                raw_msg = await asyncio.to_thread(_read_stdio_message, in_stream)
                if raw_msg is None:
                    break
                if not raw_msg.strip():
                    continue
                response = await self.handle_message(raw_msg)
                if response is not None:
                    encoded = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
                    out_stream.write(encoded + "\n")
                    out_stream.flush()


class _RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code = code
        self.message = message
        self.data = data
        super().__init__(message)


def _tool_error_result(
    *,
    error: str,
    tool: str,
    error_type: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ok": False,
        "tool": tool,
        "error_type": error_type,
        "error": error,
    }
    if details:
        payload["details"] = details
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2, default=str)}],
        "isError": True,
    }


def _read_stdio_message(stream: TextIO) -> Optional[str]:
    """Read one JSON-RPC message from stdio (newline-delimited OR Content-Length framed)."""
    while True:
        line = stream.readline()
        if line == "":
            return None
        stripped = line.strip()
        if not stripped:
            continue

        # Support optional LSP-style Content-Length framing if a client uses it
        if stripped.lower().startswith("content-length:"):
            try:
                content_len = int(stripped.split(":", 1)[1].strip())
            except ValueError:
                return stripped
            # Consume remaining header lines until blank line
            while True:
                hdr = stream.readline()
                if hdr == "" or hdr.strip() == "":
                    break
            body = stream.read(content_len)
            return body if body else None

        return stripped


# ----------------------------------------------------------------------
# Optional HTTP / SSE MCP Transport
# ----------------------------------------------------------------------


def create_http_app(server: DroneLabMCPServer) -> FastAPI:
    """Build a FastAPI app exposing MCP over Streamable HTTP (`/mcp`) and HTTP+SSE (`/sse`)."""
    sessions: Dict[str, asyncio.Queue[Optional[Dict[str, Any]]]] = {}

    app = FastAPI(title="DroneLab MCP HTTP/SSE Server", version=server.version)

    @app.on_event("startup")
    async def _startup() -> None:
        await server.client.start()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        for q in list(sessions.values()):
            await q.put(None)
        sessions.clear()
        await server.client.close()

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "server": server.name,
            "version": server.version,
            "protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "tools_count": len(server.tools),
            "resources_count": len(server.resources),
            "prompts_count": len(server.prompts),
            "backend_url": "embedded" if server.client.is_embedded else server.client.base_url,
        }

    @app.post("/mcp")
    async def mcp_streamable_http(request: Request) -> Response:
        """MCP 2025-03-26 Streamable HTTP JSON-RPC 2.0 endpoint."""
        session_id = request.headers.get("mcp-session-id") or uuid.uuid4().hex
        raw_bytes = await request.body()
        response = await server.handle_message(raw_bytes)
        headers = {"Mcp-Session-Id": session_id}
        if response is None:
            return Response(status_code=202, headers=headers)
        return JSONResponse(content=response, headers=headers)

    @app.get("/sse")
    async def mcp_sse_stream(request: Request) -> StreamingResponse:
        """MCP 2024-11-05 HTTP+SSE transport endpoint."""
        session_id = uuid.uuid4().hex
        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        sessions[session_id] = queue

        async def _event_generator():
            try:
                yield f"event: endpoint\ndata: /messages?session_id={session_id}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if msg is None:
                        break
                    yield f"event: message\ndata: {json.dumps(msg, separators=(',', ':'), ensure_ascii=False)}\n\n"
            finally:
                sessions.pop(session_id, None)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/messages")
    async def mcp_sse_messages(
        request: Request,
        session_id: Optional[str] = Query(default=None),
    ) -> Response:
        """Receive JSON-RPC POST messages paired with a `/sse` session."""
        raw_bytes = await request.body()
        response = await server.handle_message(raw_bytes)
        if session_id and session_id in sessions:
            if response is not None:
                await sessions[session_id].put(response)
            return Response(status_code=202)
        if response is None:
            return Response(status_code=202)
        return JSONResponse(content=response)

    return app


def create_mcp_server(
    client: Optional[DroneLabClient] = None,
    *,
    api_url: Optional[str] = None,
    embedded: bool = False,
    app: Optional[Any] = None,
    test_client: Optional[Any] = None,
) -> DroneLabMCPServer:
    """Factory creating a fully wired DroneLabMCPServer with all tools, resources, and prompts."""
    from backend.mcp_server.tools import (
        register_all_prompts,
        register_all_resources,
        register_all_tools,
    )

    if client is None:
        if embedded and app is None and test_client is None:
            from backend.main import app as dronelab_app

            client = DroneLabClient(app=dronelab_app, manage_lifespan=True)
        else:
            client = DroneLabClient(
                base_url=api_url,
                app=app,
                test_client=test_client,
                manage_lifespan=(app is not None and embedded),
            )

    server = DroneLabMCPServer(client)
    register_all_tools(server, client)
    register_all_resources(server, client)
    register_all_prompts(server, client)
    return server
