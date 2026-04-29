"""
utils.py — Helper / utility functions for the Disaster Damage Report Generator.
"""

import re
import json
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = [
    "disaster_type",
    "location",
    "building_type",
    "damage_level",
    "affected_area",
    "structural_damage",
    "surrounding_damage",
]

VALID_DAMAGE_LEVELS = {"Minor", "Moderate", "Major", "Catastrophic"}


def validate_input(damage_input: dict) -> list[str]:
    """
    Validate that the input dict has all required fields and sensible values.

    Returns:
        List of error messages. Empty list = input is valid.
    """
    errors = []

    # Check for missing fields
    for field in REQUIRED_FIELDS:
        if field not in damage_input or not str(damage_input[field]).strip():
            errors.append(f"Missing or empty field: '{field}'")

    # Check damage_level is one of the accepted values (normalize capitalization)
    if "damage_level" in damage_input:
        level = damage_input["damage_level"].strip().capitalize()
        if level not in VALID_DAMAGE_LEVELS:
            errors.append(
                f"Invalid damage_level '{damage_input['damage_level']}'. "
                f"Must be one of: {', '.join(sorted(VALID_DAMAGE_LEVELS))}"
            )
        else:
            # Normalize in place so downstream code sees the canonical form
            damage_input["damage_level"] = level

    return errors


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_report_header(damage_input: dict) -> str:
    """Generate a small metadata header to prepend to any saved report."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"Report Generated : {now}\n"
        f"Disaster Type    : {damage_input.get('disaster_type', 'N/A')}\n"
        f"Location         : {damage_input.get('location', 'N/A')}\n"
        f"Building Type    : {damage_input.get('building_type', 'N/A')}\n"
        + "=" * 50 + "\n\n"
    )


def extract_severity(report_text: str) -> str:
    """
    Pull the 'Overall Severity' value out of a generated report string.
    Returns 'Unknown' if the section cannot be found.
    """
    match = re.search(r"Overall Severity\s*:\s*(.+)", report_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "Unknown"


def extract_reoccupancy(report_text: str) -> str:
    """Pull the 'Re-occupancy Status' value from the report."""
    match = re.search(r"Re-occupancy Status\s*:\s*(.+)", report_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "Unknown"


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def save_report(report_text: str, damage_input: dict, output_dir: str = "reports") -> Path:
    """
    Save a generated report to a text file.

    Args:
        report_text:  The LLM output.
        damage_input: Original input dict (used for the filename).
        output_dir:   Directory to write reports into (created if absent).

    Returns:
        Path to the saved file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Sanitize values for use in filename
    safe_type = re.sub(r"\W+", "_", damage_input.get("disaster_type", "unknown"))
    safe_loc  = re.sub(r"\W+", "_", damage_input.get("location", "unknown"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"report_{safe_type}_{safe_loc}_{timestamp}.txt"
    filepath  = out / filename

    header = format_report_header(damage_input)
    filepath.write_text(header + report_text, encoding="utf-8")
    return filepath


def load_test_cases(filepath: str = "test_cases.json") -> list[dict]:
    """Load evaluation test cases from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
