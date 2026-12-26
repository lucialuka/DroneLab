"""MCP tools and resources for a running DroneLab workspace."""

from __future__ import annotations

import base64
import binascii
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from backend.mcp_server.client import DroneLabClient

if TYPE_CHECKING:
    from backend.mcp_server.server import DroneLabMCPServer

Handler = Callable[..., Awaitable[Any]]
STRING = {"type": "string"}
NUMBER = {"type": "number"}
OBJECT = {"type": "object"}
BOOLEAN = {"type": "boolean"}


def register_all_tools(server: DroneLabMCPServer, client: DroneLabClient) -> None:
    def add(
        name: str,
        description: str,
        handler: Handler,
        properties: dict[str, Any] | None = None,
        required: tuple[str, ...] = (),
        *,
        read_only: bool = False,
        destructive: bool = False,
    ) -> None:
        props = properties or {}

        async def run(arguments: dict[str, Any]) -> Any:
            unknown = arguments.keys() - props.keys()
            if unknown:
                raise ValueError(f"Unknown arguments: {', '.join(sorted(unknown))}")
            result = await handler(**arguments)
            if result is None:
                raise ValueError("The connected DroneLab backend does not provide this feature.")
            return result

        server.register_tool(
            name=name,
            description=description,
            input_schema={
                "type": "object", "properties": props, "required": list(required), "additionalProperties": False,
            },
            handler=run,
            annotations={"readOnlyHint": read_only, "destructiveHint": destructive},
        )

    async def list_designs(query: str = "", collection: str = "all") -> dict[str, Any]:
        return _design_summary(await client.list_robots(query=query, collection=collection))

    async def import_cad(filename: str, content_base64: str) -> dict[str, Any]:
        if not filename or PurePath(filename).name != filename or "\\" in filename:
            raise ValueError("Provide a filename with an extension.")
        try:
            content = base64.b64decode(content_base64, validate=True)
        except (binascii.Error, TypeError) as exc:
            raise ValueError("CAD content must be valid base64.") from exc
        return await client.upload_robot_cad(filename, content)

    def payload_tool(name: str, description: str, handler: Handler, *, read_only: bool = False) -> None:
        async def run(payload: dict[str, Any]) -> Any:
            if not isinstance(payload, dict):
                raise ValueError("Payload must be an object.")
            return await handler(payload)

        add(name, description, run, {"payload": OBJECT}, ("payload",), read_only=read_only)

    add("health", "Read the connected DroneLab backend status.", client.health, read_only=True)
    add(
        "list_robots", "Find available designs. Set collection to warehouse for the original Warehouse inventory.",
        list_designs, {"query": STRING, "collection": {"enum": ["all", "warehouse"]}}, read_only=True,
    )
    add("get_active_robot", "Read the active RobotSpec and its mesh provenance.", client.get_active_robot, read_only=True)
    add("select_robot", "Load a catalog design by ID into the simulator.", client.select_robot, {"robot_id": STRING}, ("robot_id",))
    payload_tool("set_active_robot", "Apply a DroneLab RobotSpec to the simulator.", client.set_active_robot)
    add(
        "import_robot_cad", "Import the supplied CAD or RobotSpec file. Pass its file bytes in base64.",
        import_cad, {"filename": STRING, "content_base64": STRING}, ("filename", "content_base64"),
    )
    add("get_battery_thermal", "Read the battery BMS and three thermal nodes.", client.get_battery_thermal_status, read_only=True)
    payload_tool("update_battery_thermal", "Apply a battery, thermal, or onboard workload configuration.", client.update_battery_thermal_config)

    add("list_worlds", "List bundled simulation environments.", client.list_environment_presets, read_only=True)
    add("get_active_world", "Read the active environment and course.", client.get_active_environment, read_only=True)
    payload_tool("set_active_world", "Load a preset or apply an EnvironmentSpec.", client.set_active_environment)
    payload_tool("build_course", "Build a waypoint course for simulator training.", client.build_course)
    add(
        "get_earth_thermal", "Look up Earth atmosphere and thermal inputs for a coordinate.", client.get_earth_thermal,
        {"lat": NUMBER, "lon": NUMBER, "altitude_m": NUMBER, "season": STRING, "time_of_day_h": NUMBER, "live": BOOLEAN},
        ("lat", "lon"), read_only=True,
    )

    add("list_rl_models", "List ranked RL models and onboard compatibility.", client.list_rl_models, read_only=True)
    add("get_rl_config", "Read the active training configuration.", client.get_rl_config, read_only=True)
    add("get_compute_budget", "Read the enforced onboard inference budget.", client.get_compute_budget, read_only=True)
    payload_tool("select_rl_model", "Select an RL model for the active design.", client.select_model)
    payload_tool("validate_rl_config", "Check model and onboard hardware compatibility.", client.validate_rl_config, read_only=True)
    payload_tool("set_rl_config", "Apply an RLConfig to the simulator.", client.update_rl_config)
    add("list_reward_profiles", "List the eight tailored training reward profiles.", client.list_reward_profiles, read_only=True)
    add("get_reward_profile", "Read a tailored reward profile by case ID.", client.get_reward_profile, {"case_id": STRING}, ("case_id",), read_only=True)
    payload_tool("preview_reward", "Evaluate reward components for a training case on the current state.", client.preview_reward, read_only=True)
    add("start_training", "Start RL training with the active config or supplied overrides.", client.start_rl, {"override_cfg": OBJECT})
    add("stop_training", "Stop training and reset the simulator to the spawn state.", client.stop_rl, destructive=True)
    add("pause_training", "Pause the simulator.", client.pause_rl)
    add("resume_training", "Resume the paused simulator.", client.resume_rl)
    add("get_training_status", "Read training progress and execution mode.", client.get_rl_status, read_only=True)

    add("get_ssh_status", "Read private workspace SSH execution status.", client.ssh_status, read_only=True)
    payload_tool("test_ssh", "Test the SSH configuration for a user-controlled training host.", client.ssh_test)
    payload_tool("connect_ssh", "Connect the configured host for remote simulation and RL.", client.ssh_connect)
    add("disconnect_ssh", "Disconnect the remote trainer and return to local mode.", client.ssh_disconnect)
    add("start_ssh_training", "Start a simulation and RL job on the configured SSH host.", client.ssh_sync_and_run, {"ssh_cfg": OBJECT, "rl_config": OBJECT}, ("ssh_cfg",))
    add("import_ssh_data", "Import rollout data and checkpoints from the training host.", client.ssh_pull)

    add("get_telemetry", "Read the latest simulator frame.", client.get_telemetry_frame, read_only=True)
    add("step_simulation", "Advance a paused or stopped local simulator by a fixed number of steps.", client.step_simulation,
        {"steps": {"type": "integer", "minimum": 1, "maximum": 200}, "manual_override": OBJECT})
    add("get_dataset_summary", "Read rollout dataset counts and metrics.", client.get_dataset_summary, read_only=True)
    payload_tool("export_dataset", "Export the current dataset using a DroneLab ExportConfig.", client.export_dataset)
    add("get_lucia_status", "Read Lucia's connection status.", client.lucia_status, read_only=True)
    add("ask_lucia", "Send a message to Lucia and return the response events.", client.lucia_chat,
        {"message": STRING, "session_id": STRING, "mode": STRING, "effort": STRING}, ("message",))


def _design_summary(catalog: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "name", "family_id", "category", "mass_kg", "in_warehouse", "model_asset_url")
    rows = [{key: robot.get(key) for key in keys} for robot in catalog.get("robots", [])]
    return {"count": len(rows), "robots": rows}


def register_all_resources(server: DroneLabMCPServer, client: DroneLabClient) -> None:
    async def warehouse() -> dict[str, Any]:
        return _design_summary(await client.list_robots(collection="warehouse"))

    for uri, name, description, handler in (
        ("dronelab://warehouse", "Warehouse", "Warehouse designs with stable catalog IDs.", warehouse),
        ("dronelab://robot/active", "Active design", "Full RobotSpec for the active design.", client.get_active_robot),
        ("dronelab://world/active", "Active world", "EnvironmentSpec for the active world.", client.get_active_environment),
        ("dronelab://simulation/telemetry", "Telemetry", "Most recent simulator frame.", client.get_telemetry_frame),
    ):
        server.register_resource(uri=uri, name=name, description=description, handler=handler)


def register_all_prompts(server: DroneLabMCPServer, client: DroneLabClient) -> None:
    async def inspect_setup(_: dict[str, Any]) -> list[dict[str, Any]]:
        return [{
            "role": "user",
            "content": {"type": "text", "text": (
                "Inspect the active DroneLab design, world, and RL settings. Use list_rl_models and "
                "validate_rl_config to explain which models fit the onboard hardware."
            )},
        }]

    server.register_prompt(
        name="inspect_training_setup", description="Review the active DroneLab training setup.",
        arguments=[], handler=inspect_setup,
    )
