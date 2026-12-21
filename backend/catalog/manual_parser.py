"""PDF/TXT/MD/JSON robot manual spec extractor with field citations."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pypdf import PdfReader


def _extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for idx, page in enumerate(reader.pages[:30], start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(pages)
    return content.decode("utf-8", errors="ignore")


def _find_metric(text: str, patterns: List[str], field: str, unit_hint: str = "") -> Optional[Dict[str, Any]]:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            start = max(0, m.start() - 35)
            end = min(len(text), m.end() + 35)
            snippet = " ".join(text[start:end].split())
            return {
                "field": field,
                "raw_match": m.group(0),
                "value": m.group(1),
                "unit": unit_hint,
                "citation": snippet,
            }
    return None


def parse_manual_bytes(filename: str, content: bytes) -> Dict[str, Any]:
    """Parse uploaded PDF/TXT/MD/JSON spec sheet and return extracted patch + citations."""
    ext = Path(filename).suffix.lower()
    if ext == ".json":
        try:
            data = json.loads(content.decode("utf-8"))
            return {
                "extracted_patch": data,
                "citations": [{"field": "json_document", "raw_match": filename, "value": len(data), "unit": "keys", "citation": "Structured JSON spec sheet"}],
                "text_preview": json.dumps(data, indent=2)[:1200],
            }
        except Exception:
            pass

    text = _extract_text(filename, content)
    citations: List[Dict[str, Any]] = []
    patch: Dict[str, Any] = {}

    # Mass (kg or g)
    mass_hit = _find_metric(
        text,
        [
            r"(?:takeoff\s*weight|weight|mass|auw)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*(kg|g|grams|kilograms)\b",
        ],
        "mass_kg",
        "kg",
    )
    if mass_hit:
        val = float(mass_hit["value"])
        if "g" in mass_hit["raw_match"].lower() and "kg" not in mass_hit["raw_match"].lower():
            val /= 1000.0
        patch["mass_kg"] = round(val, 4)
        citations.append(mass_hit)

    # Wheelbase (mm or m)
    wb_hit = _find_metric(
        text,
        [
            r"(?:wheelbase|diagonal\s*(?:distance|size|wheelbase)|frame\s*size)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b",
        ],
        "wheelbase_m",
        "m",
    )
    if wb_hit:
        val = float(wb_hit["value"])
        raw_l = wb_hit["raw_match"].lower()
        if "mm" in raw_l:
            val /= 1000.0
        elif "cm" in raw_l:
            val /= 100.0
        patch["wheelbase_m"] = round(val, 4)
        citations.append(wb_hit)

    # Battery cells S & capacity mAh
    batt_patch: Dict[str, Any] = {}
    cells_hit = _find_metric(text, [r"\b(\d{1,2})\s*S\s*(?:LiPo|Li-?Ion|battery)?\b"], "battery.cells_s", "S")
    if cells_hit:
        s_cnt = int(cells_hit["value"])
        if 1 <= s_cnt <= 24:
            batt_patch["cells_s"] = s_cnt
            batt_patch["nominal_voltage_v"] = round(s_cnt * 3.7, 2)
            batt_patch["max_voltage_v"] = round(s_cnt * 4.2, 2)
            batt_patch["cutoff_voltage_v"] = round(s_cnt * 3.3, 2)
            citations.append(cells_hit)

    mah_hit = _find_metric(text, [r"(\d{3,6})\s*mAh\b"], "battery.capacity_mah", "mAh")
    if mah_hit:
        batt_patch["capacity_mah"] = float(mah_hit["value"])
        citations.append(mah_hit)
    if batt_patch:
        patch["battery"] = batt_patch

    # Motor KV
    kv_hit = _find_metric(text, [r"(?:motor\s*)?(\d{2,5})\s*KV\b"], "actuators.kv_rpm_per_v", "KV")
    if kv_hit:
        patch["kv_rpm_per_v"] = float(kv_hit["value"])
        citations.append(kv_hit)

    # Max thrust
    thrust_hit = _find_metric(
        text,
        [r"(?:max(?:imum)?\s*thrust|thrust)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*(N|kgf|gf|g)\b"],
        "max_thrust_n",
        "N",
    )
    if thrust_hit:
        val = float(thrust_hit["value"])
        raw_l = thrust_hit["raw_match"].lower()
        if "kgf" in raw_l:
            val *= 9.80665
        elif "gf" in raw_l or (raw_l.endswith("g") and "kg" not in raw_l):
            val = (val / 1000.0) * 9.80665
        patch["max_thrust_n"] = round(val, 2)
        citations.append(thrust_hit)

    # Flight time
    ft_hit = _find_metric(
        text,
        [r"(?:flight\s*time|endurance|hover\s*time)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*(?:min|mins|minutes)\b"],
        "est_endurance_min",
        "min",
    )
    if ft_hit:
        patch["est_endurance_min"] = float(ft_hit["value"])
        citations.append(ft_hit)

    # Dimensions LxWxH
    dim_hit = _find_metric(
        text,
        [r"(\d+(?:\.\d+)?)\s*[x×]\s*\d+(?:\.\d+)?\s*[x×]\s*\d+(?:\.\d+)?\s*(mm|cm|m)\b"],
        "dimensions_m",
        "m",
    )
    if dim_hit:
        nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", dim_hit["raw_match"])[:3]]
        raw_l = dim_hit["raw_match"].lower()
        scale = 0.001 if "mm" in raw_l else (0.01 if "cm" in raw_l else 1.0)
        if len(nums) == 3:
            patch["dimensions_m"] = [round(v * scale, 3) for v in nums]
            citations.append(dim_hit)

    return {
        "extracted_patch": patch,
        "citations": citations,
        "text_preview": text[:1500],
    }
