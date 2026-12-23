"""Deterministic command planner used when no model is reachable.

It covers the common direct requests (import a file, set motor/world/training values,
build courses, datasets). Anything else gets an honest "I need a model for that".
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from backend.ai.lucia.attachments import MESH_EXTS, Attachment
from backend.ai.providers import build_fallback_patch
from backend.gis import list_presets

_NUMBER = r"(-?\d+(?:\.\d+)?)"

_WEATHER = {"rain": "rain", "rainy": "rain", "fog": "fog", "foggy": "fog", "night": "night",
            "overcast": "overcast", "cloudy": "overcast", "clear": "clear", "sunny": "clear"}


def _find(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _action(tool: str, **args: Any) -> Dict[str, Any]:
    return {"tool": tool, "args": {k: v for k, v in args.items() if v is not None}}


def plan_offline(message: str, attachments: List[Attachment]) -> List[Dict[str, Any]]:
    text = message.lower()
    actions: List[Dict[str, Any]] = []

    for att in attachments:
        ext = att.path.suffix.lower()
        if att.kind == "manual":
            actions.append(_action("read_manual", attachment_id=att.id))
        elif ext in MESH_EXTS and re.search(r"\b(world|environment|scene|map|arena|terrain)\b", text):
            actions.append(_action("import_world", attachment_id=att.id))
        else:
            units = None
            if ext in MESH_EXTS:
                m = re.search(r"\b(mm|millimet|cm|centimet|inch)", text)
                if m:
                    units = {"mm": "mm", "millimet": "mm", "cm": "cm", "centimet": "cm", "inch": "in"}[m.group(1)]
            actions.append(_action("import_cad", attachment_id=att.id, units=units))

    if re.search(r"\b(clear|delete|wipe|reset)\b.*\bdataset\b", text):
        actions.append(_action("clear_dataset"))
    elif re.search(r"\bexport\b.*\bdataset\b|\bdataset\b.*\bexport\b", text):
        fmt = next((f for f in ("parquet", "csv", "npz", "lerobot_zip", "jsonl") if f.split("_")[0] in text), "jsonl")
        actions.append(_action("export_dataset", format=fmt))
    elif re.search(r"\bcollect\b.*\b(data|transitions|rollouts?)\b", text):
        envs = _find(r"(\d+)\s*(?:envs|environments)", text)
        steps = _find(r"(\d+)\s*steps", text)
        actions.append(_action("collect_data", num_envs=envs, steps_per_env=steps))
    elif re.search(r"\bdataset\b", text) and not actions:
        actions.append(_action("get_dataset"))

    if re.search(r"\bexport\b.*\burdf\b", text):
        actions.append(_action("export_urdf"))

    count_words = {"quad": 4, "hexa": 6, "octo": 8}
    if re.search(r"\b(design|create|make|new)\b", text) and re.search(
        r"\b(drone|quad\w*|hexa\w*|octo\w*|rover|ugv|quadruped|auv|fixed[- ]wing|robot|fpv)\b", text
    ) and not attachments:
        actions.append(_action("design_robot", description=message))
    else:
        rotors = _find(r"(\d+)\s*(?:rotors|motors|arms)\b", text)
        if rotors is None and re.search(r"\b(place|layout|add)\b.*\b(motors|rotors)\b", text):
            rotors = next((n for word, n in count_words.items() if word in text), 4)
        if rotors is not None and 3 <= rotors <= 16:
            actions.append(_action("layout_rotors", count=int(rotors)))

        kv = _find(r"\bkv\s*(?:to|=|of|:)?\s*" + _NUMBER, text) or _find(_NUMBER + r"\s*kv\b", text)
        prop_in = _find(_NUMBER + r"\s*(?:inch|in|\")\s*prop", text)
        prop_m = _find(r"\bprop(?:eller)?\s*(?:diameter)?\s*(?:to|=)?\s*" + _NUMBER + r"\s*m\b", text)
        rpm = _find(r"\bmax\s*rpm\s*(?:to|=|of)?\s*" + _NUMBER, text)
        twr = _find(r"\b(?:twr|thrust[- ]to[- ]weight)\s*(?:ratio)?\s*(?:to|=|of)?\s*" + _NUMBER, text)
        if any(v is not None for v in (kv, prop_in, prop_m, rpm, twr)):
            actions.append(_action(
                "configure_motors",
                kv_rpm_per_v=kv,
                prop_diameter_m=round(prop_in * 0.0254, 4) if prop_in else prop_m,
                max_rpm=rpm,
                thrust_to_weight=twr,
            ))

        mass = _find(r"\b(?:mass|weight|weighs?)\s*(?:to|=|of|:)?\s*" + _NUMBER + r"\s*kg", text)
        payload = _find(r"\bpayload\s*(?:to|=|of|:)?\s*" + _NUMBER + r"\s*kg", text)
        if mass is not None or payload is not None:
            actions.append(_action("update_robot", mass_kg=mass, payload_kg=payload))

        cells = _find(r"\b(\d+)\s*s\s*(?:battery|lipo|pack)?\b", text) if re.search(r"battery|lipo|pack|\d+\s*s\b", text) else None
        mah = _find(_NUMBER + r"\s*mah", text)
        if (cells is not None and 1 <= cells <= 24) or mah is not None:
            actions.append(_action("configure_battery", cells_s=int(cells) if cells else None, capacity_mah=mah))

    preset = next((p for p in list_presets() if p.id.replace("_", " ") in text or p.name.lower() in text), None)
    if preset is not None:
        actions.append(_action("load_environment_preset", preset_id=preset.id))
    course = next((c for c in ("slalom", "corridor", "urban canyon", "pillars") if c in text), None)
    if course is None and re.search(r"\b(obstacle )?course\b", text):
        course = "pillars"
    if course:
        n = _find(r"(\d+)\s*(?:obstacles|gates|pillars)", text)
        actions.append(_action("build_course", course_type=course.replace(" ", "_"), num_obstacles=n))
    elif (preset is None and not attachments
          and re.search(r"\b(design|build|create|generate|make)\b", text)
          and re.search(r"\b(world|environment|city|urban|forest|arena|harbor|terrain)\b", text)):
        actions.append(_action("design_environment", description=message))

    wind = _find(r"\bwind\s*(?:speed)?\s*(?:to|=|of|at)?\s*" + _NUMBER, text) or _find(_NUMBER + r"\s*m/?s\s*wind", text)
    gravity = _find(r"\bgravity\s*(?:to|=|of)?\s*" + _NUMBER, text)
    turbulence = _find(r"\bturbulence\s*(?:to|=|of)?\s*" + _NUMBER, text)
    if any(v is not None for v in (wind, gravity, turbulence)):
        actions.append(_action(
            "set_physics",
            wind_mps=[wind, 0.0, 0.0] if wind is not None else None,
            gravity_mps2=gravity,
            turbulence_intensity=turbulence,
        ))
    weather = next((value for word, value in _WEATHER.items() if re.search(rf"\b{word}\b", text)), None)
    if weather and not any(a["tool"] in ("design_environment", "clear_dataset") for a in actions):
        actions.append(_action("set_weather", weather=weather))

    if re.search(r"\b(add|trigger|simulate|create)\b.*\b(incident|bird|bottle|bullet|projectile|gust|motor fail\w*|gps jam\w*)\b", text):
        _, patch, _ = build_fallback_patch("design_incidents", message)
        actions.append(_action("add_incidents", incidents=patch.get("incidents", [])))

    if re.search(r"\breward\b", text):
        _, patch, _ = build_fallback_patch("design_reward", message)
        patch.pop("custom_expression", None)
        actions.append(_action("set_reward", **patch))
    lr = _find(r"\b(?:learning rate|lr)\s*(?:to|=|of)?\s*(\d+(?:\.\d+)?(?:e-?\d+)?)", text)
    algo = next((a for a in ("ppo", "sac", "td3", "bc_dagger") if re.search(rf"\b{a}\b", text)), None)
    if lr is not None or (algo and re.search(r"\b(use|switch|set|train with)\b", text)):
        actions.append(_action("configure_training", learning_rate=lr, algorithm=algo))

    if re.search(r"\b(start|begin|run)\b.*\btrain", text):
        actions.append(_action("start_training"))
    elif re.search(r"\b(stop|halt)\b", text):
        actions.append(_action("simulation_control", action="stop"))
    elif re.search(r"\bpause\b", text):
        actions.append(_action("simulation_control", action="pause"))

    if not actions:
        if re.search(r"\b(robot|drone|motor|mass|spec)\b", text):
            actions.append(_action("get_robot"))
        elif re.search(r"\b(world|environment|wind|map|scene)\b", text):
            actions.append(_action("get_environment"))
    return actions


OFFLINE_HELP = (
    "I couldn't reach a language model, so I can only run direct commands. For example:\n"
    "- attach a CAD file and say *import this in mm*\n"
    "- *set motor kv to 1950 and prop 5 inch prop*\n"
    "- *build a slalom course with 20 obstacles*\n"
    "- *set wind to 8*, *make it foggy*, *add a bird strike*\n"
    "- *tune the reward for safety*, *export the dataset as csv*\n\n"
    "Add your own key, or wait for the free Lucia service, for open-ended requests."
)
