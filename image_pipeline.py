"""
image_pipeline.py — Image → Damage Report pipeline.

Accepts a satellite/aerial/ground-level disaster image, runs vision
analysis (OpenCV heuristics or optional CNN), merges with user-supplied
metadata, then calls the LLM to generate a structured damage report.

Usage:
    python image_pipeline.py --image path/to/photo.jpg \\
                             --disaster Hurricane \\
                             --location "Miami, Florida" \\
                             --building "Residential (Single-family)"

    python image_pipeline.py --image damage.png --save
"""

import argparse
import sys
from pathlib import Path

from model import generate_report, check_ollama_running, DEFAULT_MODEL
from prompt import SYSTEM_PROMPT, build_user_prompt
from utils import validate_input, save_report, extract_severity, extract_reoccupancy
from vision import analyze_image

# ---------------------------------------------------------------------------
# Defaults merged with vision output when user omits metadata fields
# ---------------------------------------------------------------------------
DEFAULT_META = {
    "disaster_type": "Unknown",
    "location":      "Unknown — image analysis",
    "building_type": "Residential (Single-family)",
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def run_image_pipeline(
    image_path: str,
    disaster_type: str = None,
    location: str = None,
    building_type: str = None,
    model: str = DEFAULT_MODEL,
    save: bool = False,
    temperature: float = 0.3,
) -> str:
    """
    Full image → report pipeline.

    Args:
        image_path:    Path to the input disaster image.
        disaster_type: Optional override (e.g. "Hurricane").
        location:      Optional override (e.g. "Miami, Florida").
        building_type: Optional override.
        model:         Ollama model tag.
        save:          Whether to write the report to disk.
        temperature:   LLM sampling temperature.

    Returns:
        Generated report text.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: {path.suffix}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # ------------------------------------------------------------------
    # Step 1 — Vision analysis
    # ------------------------------------------------------------------
    print(f"\n[*] Analyzing image: {path.name}")
    vision_out = analyze_image(str(path))
    method = vision_out.pop("_analysis_method", "unknown")
    print(f"[*] Vision method   : {method}")
    print(f"[*] Detected damage : {vision_out.get('damage_level')}")
    print(f"[*] Affected area   : {vision_out.get('affected_area')}")

    # ------------------------------------------------------------------
    # Step 2 — Merge metadata
    # ------------------------------------------------------------------
    damage_input = {
        **DEFAULT_META,
        **vision_out,
        # User-supplied fields override defaults
        "disaster_type": disaster_type or DEFAULT_META["disaster_type"],
        "location":      location      or DEFAULT_META["location"],
        "building_type": building_type or DEFAULT_META["building_type"],
    }

    # ------------------------------------------------------------------
    # Step 3 — Validate
    # ------------------------------------------------------------------
    errors = validate_input(damage_input)
    if errors:
        print(f"[!] Validation errors: {errors}")
        return ""

    # ------------------------------------------------------------------
    # Step 4 — Build prompt and call LLM
    # ------------------------------------------------------------------
    user_prompt = build_user_prompt(damage_input)

    print(f"\n[*] Generating report with {model} ...")
    report_text = generate_report(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=model,
        temperature=temperature,
    )

    severity    = extract_severity(report_text)
    reoccupancy = extract_reoccupancy(report_text)
    print(f"[✓] Done  |  Severity: {severity}  |  Re-occupancy: {reoccupancy}")
    print("\n" + "=" * 60)
    print(report_text)
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 5 — Optionally save
    # ------------------------------------------------------------------
    if save:
        out_path = save_report(report_text, damage_input, output_dir="image_reports")
        print(f"[✓] Saved to: {out_path}")

    return report_text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Image → Damage Report pipeline (Vision + LLM)"
    )
    parser.add_argument("--image",    required=True,  help="Path to disaster image")
    parser.add_argument("--disaster", default=None,   help='Disaster type, e.g. "Hurricane"')
    parser.add_argument("--location", default=None,   help='Location, e.g. "Miami, FL"')
    parser.add_argument("--building", default=None,   help='Building type')
    parser.add_argument("--model",    default=DEFAULT_MODEL)
    parser.add_argument("--save",     action="store_true", help="Save report to image_reports/")
    parser.add_argument("--temp",     type=float, default=0.3, help="LLM temperature")
    args = parser.parse_args()

    if not check_ollama_running():
        print("\n[!] Ollama is not running. Start it with:\n    ollama serve\n")
        sys.exit(1)

    run_image_pipeline(
        image_path=args.image,
        disaster_type=args.disaster,
        location=args.location,
        building_type=args.building,
        model=args.model,
        save=args.save,
        temperature=args.temp,
    )
