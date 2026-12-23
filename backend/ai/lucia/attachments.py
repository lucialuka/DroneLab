"""Files the user hands to Lucia (CAD exports, world meshes, manuals)."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DRONELAB_HOME

ATTACHMENTS_DIR = DRONELAB_HOME / "lucia" / "attachments"

ROBOT_EXTS = {
    ".urdf", ".xacro", ".sdf", ".xml", ".stl", ".obj", ".dae", ".gltf", ".glb", ".ply",
    ".3mf", ".step", ".stp", ".igs", ".iges", ".usd", ".usda", ".json", ".param",
}
MESH_EXTS = {".stl", ".obj", ".dae", ".gltf", ".glb", ".ply", ".3mf"}
MANUAL_EXTS = {".pdf", ".txt", ".md", ".csv", ".yaml", ".yml"}


@dataclass
class Attachment:
    id: str
    name: str
    path: Path
    size: int
    kind: str

    def public(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "size": self.size, "kind": self.kind}


_REGISTRY: Dict[str, Attachment] = {}


def classify(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in MESH_EXTS:
        return "mesh"
    if ext in ROBOT_EXTS:
        return "robot"
    if ext in MANUAL_EXTS:
        return "manual"
    return "other"


def save_attachment(filename: str, content: bytes) -> Attachment:
    safe = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name) or "file"
    kind = classify(safe)
    if kind == "other":
        raise ValueError(f"Unsupported file type: {Path(safe).suffix or '(none)'}")
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    att_id = uuid.uuid4().hex[:10]
    path = ATTACHMENTS_DIR / f"{att_id}_{safe}"
    path.write_bytes(content)
    att = Attachment(id=att_id, name=safe, path=path, size=len(content), kind=kind)
    _REGISTRY[att_id] = att
    return att


def get_attachment(att_id: str) -> Optional[Attachment]:
    key = str(att_id)
    found = _REGISTRY.get(key)
    if found:
        return found
    # The engine can restart while the studio still holds an attachment id.
    if not key or not ATTACHMENTS_DIR.is_dir():
        return None
    matches = sorted(ATTACHMENTS_DIR.glob(f"{key}_*"))
    if len(matches) != 1 or not matches[0].is_file():
        return None
    path = matches[0]
    name = path.name.split("_", 1)[1]
    attachment = Attachment(id=key, name=name, path=path, size=path.stat().st_size, kind=classify(name))
    _REGISTRY[key] = attachment
    return attachment


def resolve_many(ids: List[str]) -> List[Attachment]:
    return [a for a in (get_attachment(i) for i in ids) if a is not None]


def mesh_stats(att: Attachment) -> Dict[str, Any]:
    import trimesh

    loaded = trimesh.load(str(att.path), force="scene")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(meshes) if meshes else None
    else:
        mesh = loaded if isinstance(loaded, trimesh.Trimesh) else None
    if mesh is None or len(mesh.vertices) == 0:
        raise ValueError("The file has no mesh geometry.")
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "extents_file_units": [round(float(v), 4) for v in mesh.extents],
        "watertight": bool(mesh.is_watertight),
    }
