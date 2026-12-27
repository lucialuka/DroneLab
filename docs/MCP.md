# DroneLab MCP server

The MCP server connects an agent to a running DroneLab backend. It can browse the Warehouse, load a design, inspect physics, configure training, and read the resulting telemetry and datasets.

From the DroneLab checkout, with the backend running on port 8420, launch the server over stdio.

```bash
PYTHONPATH=. backend/.venv/bin/python -m backend.mcp_server
```

Use this `mcpServers` entry in Antigravity, Claude Desktop, Cursor, or Gemini CLI. Replace `/absolute/path/to/DroneLab` with the location of your checkout.

```json
{
  "mcpServers": {
    "dronelab": {
      "command": "/absolute/path/to/DroneLab/backend/.venv/bin/python",
      "args": ["-m", "backend.mcp_server"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/DroneLab",
        "DRONELAB_API_URL": "http://127.0.0.1:8420"
      }
    }
  }
}
```

Pass `--embedded` to run an in-process simulator. For a local MCP HTTP client, pass `--transport http` and connect to `http://127.0.0.1:8421/mcp`. Run `python -m backend.mcp_server --list-tools` for the current names and JSON schemas.

| Workflow | Tools |
| --- | --- |
| Open a Warehouse design | `list_robots` with `{"collection":"warehouse"}`, then `select_robot` with a returned `robot_id` |
| Bring your own design | `import_robot_cad` with the filename and base64 file contents, or `set_active_robot` with a RobotSpec |
| Set simulation conditions | `get_earth_thermal`, `set_active_world`, `build_course`, `get_battery_thermal`, `update_battery_thermal` |
| Build a training run | `list_reward_profiles`, `preview_reward`, `list_rl_models`, `validate_rl_config`, `set_rl_config`, `start_training` |
| Control and inspect a run | `get_training_status`, `get_telemetry`, `pause_training`, `step_simulation`, `stop_training` |
| Use your SSH trainer | `connect_ssh`, `start_ssh_training`, `get_ssh_status`, `import_ssh_data`, `disconnect_ssh` |
| Review results | `get_dataset_summary`, `export_dataset`, `ask_lucia` |

`dronelab://warehouse`, `dronelab://robot/active`, `dronelab://world/active`, and `dronelab://simulation/telemetry` expose the corresponding data as MCP resources. `step_simulation` operates on a paused or stopped local simulation. `stop_training` resets the simulator to spawn.

SSH jobs run the DroneLab backend code on the host selected in Train. Set the SSH Python executable to an environment with the backend dependencies and a matching PyTorch installation. The worker records frames, metrics, rollouts, and checkpoints in a per-run directory under the configured remote folder.

## Choosing a transport and diagnosing connections

The default stdio server communicates with its MCP client over standard input and output, and uses HTTP to reach `DRONELAB_API_URL` (default `http://127.0.0.1:8420`). Start the backend first and check `curl http://127.0.0.1:8420/api/health` if tools report a connection error. The MCP server writes logs to stderr so stdout remains available for protocol messages.

`--embedded` starts an in-process backend for that MCP server; it does not attach to the state of a separately running Studio backend. HTTP transport defaults to loopback on port `8421`; keep it local unless you have deliberately provided an appropriate access boundary. Operations exposed by MCP can change simulator state, start training, or write files, so give clients access consistent with the work you intend them to perform. Public-mode backend restrictions also apply when the MCP server talks to a public-mode backend.

For the complete, version-specific tool and resource schemas, run:

```bash
PYTHONPATH=. backend/.venv/bin/python -m backend.mcp_server --list-tools
```
