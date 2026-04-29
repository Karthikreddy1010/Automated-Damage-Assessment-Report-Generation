"""
xview2_pipeline.py — End-to-end pipeline: xView2 label → Damage Report

Connects xview2_parser → prompt builder → local LLM → saved report.

Usage examples:
  # Single label file
  python xview2_pipeline.py --label labels/hurricane-harvey_00000001_post_disaster.json

  # Entire folder (processes all post-disaster JSONs)
  python xview2_pipeline.py --folder path/to/xview2/labels/ --limit 5

  # Save all reports to disk
  python xview2_pipeline.py --folder path/to/labels/ --save
"""

import argparse
import sys
from pathlib import Path

from model import generate_report, check_ollama_running, DEFAULT_MODEL
from prompt import SYSTEM_PROMPT, build_user_prompt
from utils import validate_input, save_report, extract_severity, extract_reoccupancy
from xview2_parser import parse_xview2_label, xview2_folder_to_inputs


def run_single(label_path: str, model: str = DEFAULT_MODEL, save: bool = False):
    """Parse one xView2 label file and generate a report."""

    print(f"\n[*] Parsing xView2 label: {label_path}")
    damage_input = parse_xview2_label(label_path)

    print(f"[*] Disaster  : {damage_input['disaster_type']}")
    print(f"[*] Location  : {damage_input['location']}")
    print(f"[*] Damage    : {damage_input['damage_level']}")
    print(f"[*] Buildings : {damage_input.get('_total_buildings', '?')}")
    print(f"[*] Counts    : {damage_input.get('_damage_counts', {})}")

    errors = validate_input(damage_input)
    if errors:
        print(f"[!] Validation errors: {errors}")
        return

    user_prompt = build_user_prompt(damage_input)

    print(f"\n[*] Generating report with {model} ...")
    report_text = generate_report(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=model,
        temperature=0.3,
    )

    severity    = extract_severity(report_text)
    reoccupancy = extract_reoccupancy(report_text)
    print(f"[✓] Done  |  Severity: {severity}  |  Re-occupancy: {reoccupancy}")
    print("\n" + "=" * 60)
    print(report_text)
    print("=" * 60)

    if save:
        path = save_report(report_text, damage_input, output_dir="xview2_reports")
        print(f"[✓] Saved to: {path}")

    return report_text


def run_folder(folder_path: str, model: str = DEFAULT_MODEL,
               save: bool = False, limit: int = None):
    """Process all post-disaster label files in a folder."""

    print(f"\n[*] Scanning folder: {folder_path}")
    inputs = xview2_folder_to_inputs(folder_path, limit=limit)

    if not inputs:
        print("[!] No valid inputs parsed.")
        return

    print(f"\n[*] Generating {len(inputs)} reports with {model} ...\n")

    results = []
    for i, damage_input in enumerate(inputs):
        src = damage_input.get("_source_file", f"input-{i+1}")
        print(f"[{i+1}/{len(inputs)}] {src}")

        errors = validate_input(damage_input)
        if errors:
            print(f"  ✗ Skipped — validation errors: {errors}")
            continue

        try:
            user_prompt = build_user_prompt(damage_input)
            report_text = generate_report(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=model,
                temperature=0.3,
            )
            severity    = extract_severity(report_text)
            reoccupancy = extract_reoccupancy(report_text)
            print(f"  ✓ Severity: {severity}  |  Re-occupancy: {reoccupancy}")

            if save:
                path = save_report(report_text, damage_input, output_dir="xview2_reports")
                print(f"  ✓ Saved: {path}")

            results.append({"input": src, "severity": severity,
                            "reoccupancy": reoccupancy, "status": "OK"})
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            results.append({"input": src, "status": f"ERROR: {e}"})

    # Summary
    print(f"\n{'='*60}")
    print(f"  Processed {len(results)} / {len(inputs)} inputs successfully")
    ok = sum(1 for r in results if r["status"] == "OK")
    print(f"  OK: {ok}  |  Errors: {len(results) - ok}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="xView2 → Damage Report end-to-end pipeline"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--label",  type=str,
                       help="Path to a single xView2 post_disaster .json label file")
    group.add_argument("--folder", type=str,
                       help="Path to a folder containing xView2 post_disaster .json files")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--save",  action="store_true",
                        help="Save generated reports to xview2_reports/")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max files to process when using --folder")
    args = parser.parse_args()

    if not check_ollama_running():
        print("\n[!] Ollama is not running. Start it with:\n    ollama serve\n")
        sys.exit(1)

    if args.label:
        run_single(args.label, model=args.model, save=args.save)
    else:
        run_folder(args.folder, model=args.model, save=args.save, limit=args.limit)
