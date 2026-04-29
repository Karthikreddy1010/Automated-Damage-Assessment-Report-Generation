"""
compare_models.py — Side-by-side Qwen model comparison for the
Disaster Damage Report Generator.

Runs every test case in test_cases.json against each specified model
and prints a ranked comparison table (latency, quality score, section
completeness, severity accuracy).

Usage:
    # Compare the default set of Qwen models
    python compare_models.py

    # Compare specific models
    python compare_models.py --models qwen2.5:3b qwen3:4b qwen3:8b

    # Also save each generated report
    python compare_models.py --save-outputs

    # Run only 1 test case (quick smoke-test)
    python compare_models.py --limit 1
"""

import argparse
import json
import time
import sys
from pathlib import Path
from statistics import mean

from model import check_ollama_running, generate_report, list_available_models, DEFAULT_MODEL
from prompt import SYSTEM_PROMPT, build_user_prompt
from utils import validate_input, extract_severity, extract_reoccupancy, save_report

# ---------------------------------------------------------------------------
# Qwen model catalogue — edit freely
# ---------------------------------------------------------------------------
ALL_QWEN_MODELS = [
    "qwen2.5:3b",   # Baseline — fast, low RAM (~2 GB)
    "qwen3:4b",     # Newer generation, better instruction following
    "qwen3:8b",     # Higher quality, needs ~6-8 GB RAM
    "qwen3:14b",    # Best quality, needs ~10+ GB RAM
]

DEFAULT_COMPARE_MODELS = ["qwen2.5:3b", "qwen3:4b", "qwen3:8b"]

# Required sections that must appear in a valid report
REQUIRED_SECTIONS = [
    "1. SUMMARY",
    "2. DAMAGE SEVERITY ASSESSMENT",
    "3. STRUCTURAL IMPACT ANALYSIS",
    "4. RISK EVALUATION",
    "5. RECOMMENDED ACTIONS",
    "6. CONFIDENCE LEVEL",
]

# Expected severity labels per test case (for accuracy scoring)
EXPECTED_SEVERITY = {
    "TC-01": "Major",
    "TC-02": "Moderate",
    "TC-03": "Catastrophic",
    "TC-04": "Minor",
}

EXPECTED_REOCCUPANCY = {
    "TC-01": "Unsafe",
    "TC-02": "Conditional",
    "TC-03": "Unsafe",
    "TC-04": "Safe",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sections_present(text: str) -> int:
    """Count how many required sections appear in the report text."""
    return sum(1 for s in REQUIRED_SECTIONS if s in text)


def _severity_match(extracted: str, expected: str) -> bool:
    """Case-insensitive check that extracted severity matches expected."""
    return extracted.strip().lower() == expected.strip().lower()


def _reoccupancy_match(extracted: str, expected: str) -> bool:
    return extracted.strip().lower() == expected.strip().lower()


def _quality_score(sections: int, sev_ok: bool, reoc_ok: bool, latency: float) -> float:
    """
    Simple composite quality score (0–100):
      - Sections completeness : 50 pts  (each section = 50/6 ≈ 8.3 pts)
      - Severity accuracy      : 25 pts
      - Re-occupancy accuracy  : 25 pts
    Latency is NOT penalised here (reported separately).
    """
    section_score = (sections / len(REQUIRED_SECTIONS)) * 50
    sev_score     = 25 if sev_ok  else 0
    reoc_score    = 25 if reoc_ok else 0
    return round(section_score + sev_score + reoc_score, 1)


def _check_models_available(requested: list[str]) -> tuple[list[str], list[str]]:
    """Return (available, missing) split of the requested model list."""
    pulled = list_available_models()
    available = [m for m in requested if m in pulled]
    missing   = [m for m in requested if m not in pulled]
    return available, missing


# ---------------------------------------------------------------------------
# Core comparison runner
# ---------------------------------------------------------------------------

def run_comparison(
    models: list[str],
    save_outputs: bool = False,
    limit: int | None = None,
):
    if not check_ollama_running():
        print("\n[!] Ollama is not running. Start it with:  ollama serve\n")
        sys.exit(1)

    # ── Model availability check ─────────────────────────────────────────────
    available, missing = _check_models_available(models)

    if missing:
        print("\n[!] The following models are NOT pulled yet:")
        for m in missing:
            print(f"    ollama pull {m}")
        if not available:
            print("\n    No models available — pull at least one and retry.\n")
            sys.exit(1)
        print(f"\n[~] Continuing with available models: {available}\n")
    else:
        print(f"\n[✓] All requested models are available.\n")

    models = available  # Only run models that exist

    # ── Load test cases ──────────────────────────────────────────────────────
    with open("test_cases.json", "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    if limit:
        test_cases = test_cases[:limit]

    print(f"{'='*72}")
    print(f"  Disaster Damage Report Generator — Model Comparison")
    print(f"  Models : {', '.join(models)}")
    print(f"  Cases  : {len(test_cases)}")
    print(f"{'='*72}\n")

    # results[model][tc_id] = {...}
    all_results: dict[str, dict] = {m: {} for m in models}

    # ── Run each model over all test cases ───────────────────────────────────
    for model in models:
        print(f"\n{'─'*72}")
        print(f"  MODEL: {model}")
        print(f"{'─'*72}")

        for tc in test_cases:
            tc_id   = tc["id"]
            desc    = tc["description"]
            d_input = tc["input"]

            print(f"\n  [{tc_id}] {desc}")

            errors = validate_input(d_input)
            if errors:
                print(f"    ✗ Skipped — validation: {errors}")
                all_results[model][tc_id] = {"status": "SKIP"}
                continue

            user_prompt = build_user_prompt(d_input)
            start = time.time()
            try:
                report_text = generate_report(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    model=model,
                    temperature=0.3,
                )
                latency = time.time() - start

                severity    = extract_severity(report_text)
                reoccupancy = extract_reoccupancy(report_text)
                sections    = _sections_present(report_text)
                sev_ok      = _severity_match(severity, EXPECTED_SEVERITY.get(tc_id, ""))
                reoc_ok     = _reoccupancy_match(reoccupancy, EXPECTED_REOCCUPANCY.get(tc_id, ""))
                q_score     = _quality_score(sections, sev_ok, reoc_ok, latency)

                status_icon = "✓" if sections == len(REQUIRED_SECTIONS) else "⚠"
                print(f"    {status_icon} {latency:.1f}s | sections {sections}/{len(REQUIRED_SECTIONS)} "
                      f"| severity: {severity} ({'✓' if sev_ok else '✗'}) "
                      f"| re-occ: {reoccupancy} ({'✓' if reoc_ok else '✗'}) "
                      f"| score: {q_score}")

                if save_outputs:
                    saved = save_report(
                        report_text, d_input,
                        output_dir=f"compare_reports/{model.replace(':', '_')}"
                    )
                    print(f"    Saved: {saved}")

                all_results[model][tc_id] = {
                    "status":      "OK",
                    "latency_s":   round(latency, 2),
                    "severity":    severity,
                    "reoccupancy": reoccupancy,
                    "sections":    sections,
                    "sev_ok":      sev_ok,
                    "reoc_ok":     reoc_ok,
                    "q_score":     q_score,
                }

            except Exception as e:
                latency = time.time() - start
                print(f"    ✗ FAILED ({latency:.1f}s): {e}")
                all_results[model][tc_id] = {"status": f"ERROR: {e}"}

    # ── Summary tables ───────────────────────────────────────────────────────
    _print_summary(models, test_cases, all_results)
    _save_results(models, test_cases, all_results)


# ---------------------------------------------------------------------------
# Pretty-print summary
# ---------------------------------------------------------------------------

def _print_summary(models, test_cases, all_results):
    tc_ids = [tc["id"] for tc in test_cases]

    print(f"\n\n{'='*72}")
    print(f"  COMPARISON SUMMARY")
    print(f"{'='*72}\n")

    # ── Per-case breakdown ───────────────────────────────────────────────────
    col_w = max(len(m) for m in models) + 2

    header = f"  {'Case':<10}"
    for m in models:
        header += f"  {m:<{col_w}}"
    print(header)
    print("  " + "─" * (10 + (col_w + 2) * len(models)))

    for tc in test_cases:
        tc_id = tc["id"]
        row = f"  {tc_id:<10}"
        for m in models:
            r = all_results[m].get(tc_id, {})
            if r.get("status") == "OK":
                cell = f"{r['q_score']:>4.0f}pts {r['latency_s']:>5.1f}s"
            elif r.get("status", "").startswith("ERROR"):
                cell = "ERROR"
            else:
                cell = "SKIP"
            row += f"  {cell:<{col_w}}"
        print(row)

    # ── Aggregate model stats ────────────────────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  {'Metric':<28}" + "".join(f"  {m:<{col_w}}" for m in models))
    print(f"  {'─'*26}" + ("  " + "─" * col_w) * len(models))

    def stat_row(label, getter, fmt="{:.1f}"):
        row = f"  {label:<28}"
        for m in models:
            vals = [getter(all_results[m].get(tc["id"], {}))
                    for tc in test_cases
                    if all_results[m].get(tc["id"], {}).get("status") == "OK"]
            cell = fmt.format(mean(vals)) if vals else "N/A"
            row += f"  {cell:<{col_w}}"
        print(row)

    stat_row("Avg quality score (/100)",  lambda r: r.get("q_score", 0))
    stat_row("Avg latency (s)",           lambda r: r.get("latency_s", 0))
    stat_row("Avg sections present (/6)", lambda r: r.get("sections", 0))
    stat_row("Severity accuracy (%)",
             lambda r: 100 if r.get("sev_ok") else 0, fmt="{:.0f}%")
    stat_row("Re-occupancy accuracy (%)",
             lambda r: 100 if r.get("reoc_ok") else 0, fmt="{:.0f}%")

    # ── Winner ───────────────────────────────────────────────────────────────
    model_scores = {}
    for m in models:
        scores = [all_results[m][tc["id"]]["q_score"]
                  for tc in test_cases
                  if all_results[m].get(tc["id"], {}).get("status") == "OK"]
        model_scores[m] = mean(scores) if scores else 0

    best_quality  = max(model_scores, key=model_scores.get)
    best_latency  = min(
        models,
        key=lambda m: mean(
            [all_results[m][tc["id"]]["latency_s"]
             for tc in test_cases
             if all_results[m].get(tc["id"], {}).get("status") == "OK"]
        ) if any(all_results[m].get(tc["id"], {}).get("status") == "OK"
                 for tc in test_cases) else float("inf")
    )

    print(f"\n{'='*72}")
    print(f"  🏆  Best quality  : {best_quality}  ({model_scores[best_quality]:.1f}/100 avg)")
    print(f"  ⚡  Fastest model : {best_latency}")
    print(f"{'='*72}\n")

    # ── Pull hint for missing models ─────────────────────────────────────────
    pulled = list_available_models()
    not_tested = [m for m in ALL_QWEN_MODELS if m not in pulled]
    if not_tested:
        print("  Models not yet pulled (pull to include in comparison):")
        for m in not_tested:
            print(f"    ollama pull {m}")
        print()


def _save_results(models, test_cases, all_results):
    output = {
        "models": models,
        "test_cases": [tc["id"] for tc in test_cases],
        "results": all_results,
    }
    out = Path("compare_results.json")
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"[✓] Full results saved to: {out}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare multiple Qwen models on the Disaster Damage Report Generator"
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_COMPARE_MODELS,
        metavar="MODEL",
        help=(
            f"Ollama model tags to compare. Default: {DEFAULT_COMPARE_MODELS}\n"
            f"All known Qwen models: {ALL_QWEN_MODELS}"
        ),
    )
    parser.add_argument(
        "--all-qwen", action="store_true",
        help="Compare all known Qwen models (overrides --models)",
    )
    parser.add_argument(
        "--save-outputs", action="store_true",
        help="Save each generated report under compare_reports/<model>/",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only run the first N test cases (useful for a quick check)",
    )
    args = parser.parse_args()

    models_to_compare = ALL_QWEN_MODELS if args.all_qwen else args.models

    run_comparison(
        models=models_to_compare,
        save_outputs=args.save_outputs,
        limit=args.limit,
    )
