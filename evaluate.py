"""
evaluate.py — Evaluation script for the Disaster Damage Report Generator.

Runs all test cases in test_cases.json against the local model and
produces a simple evaluation summary (latency, severity extraction, etc.).

Usage:
    python evaluate.py
    python evaluate.py --model qwen2.5:3b
    python evaluate.py --save-outputs
"""

import argparse
import json
import time
from pathlib import Path

from model import generate_report, check_ollama_running, DEFAULT_MODEL
from prompt import SYSTEM_PROMPT, build_user_prompt
from utils import validate_input, extract_severity, extract_reoccupancy, save_report


def run_evaluation(model: str = DEFAULT_MODEL, save_outputs: bool = False):
    """Run all test cases and print a summary table."""

    if not check_ollama_running():
        print("[!] Ollama is not running. Start it with: ollama serve")
        return

    # Load test cases
    with open("test_cases.json", "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    print(f"\n{'='*70}")
    print(f"  Disaster Damage Report Generator — Evaluation Run")
    print(f"  Model : {model}")
    print(f"  Cases : {len(test_cases)}")
    print(f"{'='*70}\n")

    results = []

    for tc in test_cases:
        tc_id   = tc["id"]
        desc    = tc["description"]
        d_input = tc["input"]

        print(f"[{tc_id}] {desc}")

        # Validate
        errors = validate_input(d_input)
        if errors:
            print(f"  ✗ Skipped — validation errors: {errors}\n")
            continue

        # Generate
        user_prompt = build_user_prompt(d_input)
        start = time.time()
        try:
            report_text = generate_report(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=model,
                temperature=0.3,
            )
            elapsed = time.time() - start
            severity    = extract_severity(report_text)
            reoccupancy = extract_reoccupancy(report_text)

            print(f"  ✓ Done in {elapsed:.1f}s")
            print(f"    Severity    : {severity}")
            print(f"    Re-occupancy: {reoccupancy}")

            # Check that all 6 required sections appear in the output
            required_sections = [
                "1. SUMMARY",
                "2. DAMAGE SEVERITY ASSESSMENT",
                "3. STRUCTURAL IMPACT ANALYSIS",
                "4. RISK EVALUATION",
                "5. RECOMMENDED ACTIONS",
                "6. CONFIDENCE LEVEL",
            ]
            missing = [s for s in required_sections if s not in report_text]
            if missing:
                print(f"    ⚠ Missing sections: {missing}")
            else:
                print(f"    All 6 sections present ✓")

            if save_outputs:
                saved = save_report(report_text, d_input, output_dir="eval_reports")
                print(f"    Saved to: {saved}")

            results.append({
                "id": tc_id,
                "description": desc,
                "latency_s": round(elapsed, 2),
                "severity": severity,
                "reoccupancy": reoccupancy,
                "sections_ok": len(missing) == 0,
                "status": "OK",
            })

        except Exception as e:
            elapsed = time.time() - start
            print(f"  ✗ FAILED ({elapsed:.1f}s): {e}")
            results.append({
                "id": tc_id,
                "description": desc,
                "latency_s": round(elapsed, 2),
                "severity": "N/A",
                "reoccupancy": "N/A",
                "sections_ok": False,
                "status": f"ERROR: {e}",
            })
        print()

    # ---------------------------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"  EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'ID':<8} {'Status':<8} {'Latency':>10}  {'Severity':<20} {'Re-occupancy'}")
    print(f"  {'-'*65}")
    for r in results:
        print(
            f"  {r['id']:<8} {r['status']:<8} {r['latency_s']:>8.1f}s  "
            f"{r['severity']:<20} {r['reoccupancy']}"
        )
    total_ok = sum(1 for r in results if r["status"] == "OK")
    print(f"\n  Passed: {total_ok}/{len(test_cases)}")
    print(f"{'='*70}\n")

    # Save eval results to JSON
    out = Path("eval_results.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[✓] Full results written to: {out}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the Disaster Damage Report Generator")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--save-outputs", action="store_true",
                        help="Save each generated report to eval_reports/")
    args = parser.parse_args()
    run_evaluation(model=args.model, save_outputs=args.save_outputs)
