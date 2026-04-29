"""
xview2_parser.py — xView2 Dataset Adapter for the Disaster Damage Report Generator.

xView2 provides:
  - Pre-disaster satellite image  (e.g., hurricane-harvey_00000000_pre_disaster.png)
  - Post-disaster satellite image (e.g., hurricane-harvey_00000000_post_disaster.png)
  - JSON label files for both     (e.g., hurricane-harvey_00000000_post_disaster.json)

This module reads the POST-disaster JSON label file and converts the
polygon-level damage classifications into a structured damage_input dict
that can be fed directly into build_user_prompt() → generate_report().

xView2 Damage Scale:
  0 = no-damage
  1 = minor-damage
  2 = major-damage
  3 = destroyed
  4 = un-classified

Usage:
    from xview2_parser import parse_xview2_label, xview2_folder_to_inputs
    damage_input = parse_xview2_label("path/to/post_disaster.json")
"""

import json
import os
import re
from pathlib import Path
from collections import Counter
from typing import Optional


# ---------------------------------------------------------------------------
# xView2 damage level → project damage level mapping
# ---------------------------------------------------------------------------

XVIEW2_TO_DAMAGE_LEVEL = {
    "no-damage":      "Minor",        # Treated as minor for report purposes
    "minor-damage":   "Minor",
    "major-damage":   "Major",
    "destroyed":      "Catastrophic",
    "un-classified":  "Moderate",     # Unknown → treat as moderate
}

# Map xView2 disaster event name prefixes → human-readable disaster types
DISASTER_TYPE_MAP = {
    "hurricane":    "Hurricane",
    "flood":        "Flood",
    "tornado":      "Tornado",
    "fire":         "Wildfire",
    "wildfire":     "Wildfire",
    "earthquake":   "Earthquake",
    "tsunami":      "Tsunami",
    "volcano":      "Other",
    "wind":         "Hurricane",
    "joplin":       "Tornado",
    "moore":        "Tornado",
    "harvey":       "Hurricane",
    "matthew":      "Hurricane",
    "michael":      "Hurricane",
    "florence":     "Hurricane",
    "palu":         "Earthquake",
    "mexico":       "Earthquake",
    "nepal":        "Earthquake",
    "midwest":      "Flood",
    "socal":        "Wildfire",
    "portugal":     "Wildfire",
    "santa-rosa":   "Wildfire",
    "woolsey":      "Wildfire",
    "paradise":     "Wildfire",
    "guatemala":    "Other",          # volcanic eruption
    "lower-puna":   "Other",          # lava flow
}

# xView2 subtype hints → building type
BUILDING_TYPE_HINTS = {
    "residential":  "Residential (Single-family)",
    "commercial":   "Commercial",
    "industrial":   "Industrial",
    "government":   "Government / Public",
    "mixed":        "Mixed-use",
}


# ---------------------------------------------------------------------------
# Core parser
# ---------------------------------------------------------------------------

def parse_xview2_label(json_path: str) -> dict:
    """
    Parse a single xView2 post-disaster JSON label file and return
    a damage_input dict compatible with build_user_prompt().

    Args:
        json_path: Path to the xView2 post-disaster .json label file.

    Returns:
        dict with keys: disaster_type, location, building_type,
                        damage_level, affected_area, structural_damage,
                        surrounding_damage
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Label file not found: {json_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # -----------------------------------------------------------------------
    # 1. Extract metadata from JSON
    # -----------------------------------------------------------------------
    metadata  = data.get("metadata", {})
    disaster  = metadata.get("disaster", "")          # e.g. "hurricane-harvey"
    sensor    = metadata.get("sensor",  "WorldView-3")
    img_width = metadata.get("width",  1024)
    img_height= metadata.get("height", 1024)

    # Location / disaster type
    location     = _extract_location(disaster, metadata)
    disaster_type= _extract_disaster_type(disaster, path.name)

    # -----------------------------------------------------------------------
    # 2. Parse building polygons and damage labels
    # -----------------------------------------------------------------------
    features = data.get("features", {})
    xy_features = features.get("xy", [])       # pixel-space polygons

    damage_counts = Counter()
    building_types_found = set()
    total_buildings = 0

    for feature in xy_features:
        props = feature.get("properties", {})
        subtype = props.get("subtype", "no-damage").lower()
        feat_type = props.get("feature_type", "building").lower()

        if feat_type == "building":
            total_buildings += 1
            damage_counts[subtype] += 1

            # Try to infer building type from any available property
            for hint_key, btype in BUILDING_TYPE_HINTS.items():
                uid = props.get("uid", "").lower()
                if hint_key in uid or hint_key in feat_type:
                    building_types_found.add(btype)

    # -----------------------------------------------------------------------
    # 3. Compute aggregate damage level
    # -----------------------------------------------------------------------
    damage_level   = _aggregate_damage_level(damage_counts, total_buildings)
    affected_area  = _compute_affected_area(damage_counts, total_buildings)
    structural_dmg = _describe_structural_damage(damage_counts, total_buildings)
    surrounding_dmg= _describe_surrounding(disaster_type, damage_counts, total_buildings)
    building_type  = _pick_building_type(building_types_found)

    return {
        "disaster_type":    disaster_type,
        "location":         location,
        "building_type":    building_type,
        "damage_level":     damage_level,
        "affected_area":    affected_area,
        "structural_damage":structural_dmg,
        "surrounding_damage": surrounding_dmg,
        # Extras (not used by prompt but useful for logging)
        "_source_file":     str(path.name),
        "_total_buildings": total_buildings,
        "_damage_counts":   dict(damage_counts),
    }


# ---------------------------------------------------------------------------
# Batch folder processor
# ---------------------------------------------------------------------------

def xview2_folder_to_inputs(
    labels_dir: str,
    split: str = "post",
    limit: Optional[int] = None,
) -> list[dict]:
    """
    Walk an xView2 labels directory and parse every post-disaster JSON.

    xView2 folder structure expected:
        labels_dir/
          train/
            hurricane-harvey_00000000_post_disaster.json
            hurricane-harvey_00000000_pre_disaster.json
            ...
          test/
            ...

    Args:
        labels_dir: Root of the xView2 labels directory.
        split:      "post" or "pre" — which disaster phase to parse.
        limit:      Max number of files to process (None = all).

    Returns:
        List of damage_input dicts, one per parsed label file.
    """
    root = Path(labels_dir)
    pattern = f"*{split}_disaster*.json"
    files = sorted(root.rglob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No '{split}_disaster' JSON files found under: {labels_dir}\n"
            f"Expected files matching: {pattern}"
        )

    if limit:
        files = files[:limit]

    results = []
    for fp in files:
        try:
            inp = parse_xview2_label(str(fp))
            results.append(inp)
            print(f"  ✓ Parsed: {fp.name}  →  {inp['damage_level']} / {inp['disaster_type']}")
        except Exception as e:
            print(f"  ✗ Skipped {fp.name}: {e}")

    return results


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _extract_disaster_type(disaster: str, filename: str) -> str:
    """Infer human-readable disaster type from event name or filename."""
    text = (disaster + " " + filename).lower()
    for keyword, dtype in DISASTER_TYPE_MAP.items():
        if keyword in text:
            return dtype
    return "Other"


def _extract_location(disaster: str, metadata: dict) -> str:
    """Best-effort location string from metadata."""
    # Some xView2 files include lat/lon in metadata
    lat = metadata.get("capture_date", "")
    loc = metadata.get("location", "")
    if loc:
        return loc

    # Derive from event name: "hurricane-harvey" → "Hurricane Harvey area"
    if disaster:
        parts = disaster.replace("-", " ").replace("_", " ").title()
        return f"{parts} (xView2 event)"

    return "Unknown — xView2 satellite tile"


def _aggregate_damage_level(counts: Counter, total: int) -> str:
    """
    Roll up per-building damage labels into one project-level damage_level.

    Logic:
      - Any destroyed buildings → Catastrophic (if >5% of total)
      - Majority major-damage   → Major
      - Majority minor-damage   → Minor
      - Mostly no-damage        → Minor
    """
    if total == 0:
        return "Minor"

    destroyed_pct  = counts.get("destroyed",     0) / total
    major_pct      = counts.get("major-damage",  0) / total
    minor_pct      = counts.get("minor-damage",  0) / total

    if destroyed_pct > 0.05 or (destroyed_pct + major_pct) > 0.5:
        return "Catastrophic" if destroyed_pct > 0.3 else "Major"
    if major_pct > 0.2:
        return "Major"
    if minor_pct > 0.2:
        return "Minor"
    return "Minor"


def _compute_affected_area(counts: Counter, total: int) -> str:
    """Express affected buildings as a percentage string."""
    if total == 0:
        return "Unknown"
    damaged = total - counts.get("no-damage", 0) - counts.get("un-classified", 0)
    pct = round((damaged / total) * 100)
    return f"{pct}% of identified structures ({damaged} of {total} buildings)"


def _describe_structural_damage(counts: Counter, total: int) -> str:
    """
    Build a human-readable structural damage description from
    the xView2 per-building damage label distribution.
    """
    if total == 0:
        return "No building polygons identified in this tile."

    lines = []
    if counts.get("destroyed", 0):
        lines.append(
            f"{counts['destroyed']} building(s) completely destroyed "
            f"(roof collapse, walls failed or absent)"
        )
    if counts.get("major-damage", 0):
        lines.append(
            f"{counts['major-damage']} building(s) with major damage "
            f"(significant structural compromise, partial collapse)"
        )
    if counts.get("minor-damage", 0):
        lines.append(
            f"{counts['minor-damage']} building(s) with minor damage "
            f"(roof/facade damage, broken windows, non-structural)"
        )
    if counts.get("no-damage", 0):
        lines.append(
            f"{counts['no-damage']} building(s) with no visible damage"
        )

    return "; ".join(lines) if lines else "Damage distribution unclear from label data."


def _describe_surrounding(disaster_type: str, counts: Counter, total: int) -> str:
    """Generate a contextual surrounding-damage description."""
    destroyed = counts.get("destroyed", 0)
    major     = counts.get("major-damage", 0)

    severity_note = ""
    if destroyed + major > total * 0.5:
        severity_note = "Widespread destruction across the tile area. "
    elif destroyed + major > 0:
        severity_note = "Scattered structural damage visible across surrounding parcels. "

    disaster_context = {
        "Hurricane":   "Potential storm surge, wind debris, and flooding in surrounding streets.",
        "Flood":       "Standing water and debris likely present in surrounding area.",
        "Earthquake":  "Potential infrastructure damage; aftershock risk to surrounding structures.",
        "Wildfire":    "Burn perimeter visible; surrounding vegetation and structures at risk.",
        "Tornado":     "Debris field and damaged infrastructure likely in surrounding corridor.",
        "Tsunami":     "Inundation zone; surrounding roads and utilities likely compromised.",
        "Other":       "Surrounding context damage consistent with the reported disaster event.",
    }

    context = disaster_context.get(disaster_type, disaster_context["Other"])
    return f"{severity_note}{context} (Assessed from xView2 satellite tile; {total} buildings identified.)"


def _pick_building_type(found: set) -> str:
    """Return the most specific building type found, or a default."""
    priority = [
        "Industrial",
        "Government / Public",
        "Commercial",
        "Mixed-use",
        "Residential (Multi-family)",
        "Residential (Single-family)",
    ]
    for bt in priority:
        if bt in found:
            return bt
    return "Residential (Single-family)"  # xView2 is predominantly residential


# ---------------------------------------------------------------------------
# CLI — run directly to preview parsed output
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, sys
    parser = argparse.ArgumentParser(
        description="Parse an xView2 post-disaster JSON label into a damage_input dict"
    )
    parser.add_argument("json_file", help="Path to the xView2 post_disaster .json label file")
    parser.add_argument("--folder", action="store_true",
                        help="Treat json_file as a directory and parse all post-disaster labels")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of files to parse when using --folder")
    args = parser.parse_args()

    if args.folder:
        inputs = xview2_folder_to_inputs(args.json_file, limit=args.limit)
        print(f"\nParsed {len(inputs)} label files.")
        for i, inp in enumerate(inputs):
            print(f"\n--- Input {i+1}: {inp['_source_file']} ---")
            for k, v in inp.items():
                if not k.startswith("_"):
                    print(f"  {k:22}: {v}")
    else:
        inp = parse_xview2_label(args.json_file)
        print("\n=== Parsed damage_input ===")
        for k, v in inp.items():
            print(f"  {k:22}: {v}")
