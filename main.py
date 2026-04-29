"""
main.py — Command-line entry point for the Disaster Damage Report Generator.

Usage:
    python main.py                      # runs a built-in demo case
    python main.py --input case.json    # loads input from a JSON file
    python main.py --save               # also saves the report to /reports
"""

import argparse
import json
import sys
from pathlib import Path

from model import generate_report, check_ollama_running, list_available_models, DEFAULT_MODEL
from prompt import SYSTEM_PROMPT, build_user_prompt
from utils import validate_input, save_report, extract_severity, extract_reoccupancy


# ---------------------------------------------------------------------------
# Built-in demo case (used when no --input file is provided)
# ---------------------------------------------------------------------------
DEMO_INPUT = {
    "disaster_type": "Flood",
    "location": "Baton Rouge, Louisiana",
    "building_type": "Residential (Single-family)",
    "damage_level": "Major",
    "affected_area": "70%",
    "structural_damage": "Foundation cracking, wall buckling on ground floor, roof intact",
    "surrounding_damage": "Three adjacent properties with standing water; road access blocked",
}


def run_pipeline(damage_input: dict, model: str = DEFAULT_MODEL, save: bool = False) -> str:
    """
    Full end-to-end pipeline: validate → build prompt → call LLM → return report.
    """
    # 1. Validate input
    errors = validate_input(damage_input)
    if errors:
        print("\n[!] Input validation failed:")
        for e in errors:
            print(f"    • {e}")
        sys.exit(1)

    # 2. Build prompts
    user_prompt = build_user_prompt(damage_input)

    # 3. Generate report via local LLM
    print(f"\n[*] Sending request to Ollama ({model}) ...")
    report_text = generate_report(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=model,
    )

    # 4. Quick metadata extraction
    severity    = extract_severity(report_text)
    reoccupancy = extract_reoccupancy(report_text)
    print(f"[✓] Report generated  |  Severity: {severity}  |  Re-occupancy: {reoccupancy}")

    # 5. Optionally persist to disk
    if save:
        path = save_report(report_text, damage_input)
        print(f"[✓] Report saved to: {path}")

    return report_text


def main():
    parser = argparse.ArgumentParser(description="Disaster Damage Report Generator (local LLM)")
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to a JSON file containing the damage input dict.",
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"Ollama model tag to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save the generated report to the /reports directory.",
    )
    parser.add_argument(
        "--list-models", action="store_true",
        help="List all models currently available in Ollama, then exit.",
    )
    args = parser.parse_args()

    # Pre-flight: Ollama check
    if not check_ollama_running():
        print("\n[!] Ollama is not running. Start it first:\n\n    ollama serve\n")
        sys.exit(1)

    if args.list_models:
        models = list_available_models()
        print("Available Ollama models:", models or "(none pulled yet)")
        sys.exit(0)

    # Load input
    if args.input:
        path = Path(args.input)
        if not path.exists():
            print(f"[!] File not found: {path}")
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            damage_input = json.load(f)
        print(f"[*] Loaded input from: {path}")
    else:
        print("[*] No --input provided. Using built-in demo case.")
        damage_input = DEMO_INPUT

    # Run and print
    report = run_pipeline(damage_input, model=args.model, save=args.save)
    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)


if __name__ == "__main__":
    main()
