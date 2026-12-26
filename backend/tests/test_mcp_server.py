import json

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.mcp_server.server import create_mcp_server


@pytest.mark.asyncio
async def test_mcp_warehouse_selection_and_simulation():
    with TestClient(app) as client:
        server = create_mcp_server(test_client=client)

        async def rpc(method, params=None):
            response = await server.handle_message({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
            assert "result" in response, response
            return response["result"]

        async def call(name, arguments=None):
            result = await rpc("tools/call", {"name": name, "arguments": arguments or {}})
            assert not result["isError"], result
            return json.loads(result["content"][0]["text"])

        initialized = await rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}})
        assert "tools" in initialized["capabilities"]
        await server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert any(tool["name"] == "list_robots" for tool in (await rpc("tools/list"))["tools"])
        warehouse = await call("list_robots", {"collection": "warehouse"})
        assert warehouse["count"] == 63
        data = await rpc("resources/read", {"uri": "dronelab://warehouse"})
        assert json.loads(data["contents"][0]["text"]) == warehouse

        original = (await call("get_active_robot"))["id"]
        try:
            design = await call("select_robot", {"robot_id": "3dr_iris_plus"})
            assert design["model_asset_source"]["id"] == "3dr_iris"
            assert (await call("get_active_robot"))["id"] == design["id"]
            assert client.get(design["model_asset_url"]).content[:4] == b"glTF"
            state = await call("step_simulation", {"steps": 2})
            assert state["steps_executed"] == 2
            assert state["frame"]["state"]["t"] > 0
            assert state["frame"]["thermal"]["motor_temp_c"] > -100
        finally:
            await call("select_robot", {"robot_id": original})
