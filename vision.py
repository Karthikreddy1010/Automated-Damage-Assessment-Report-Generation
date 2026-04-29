"""
vision.py — Computer Vision module for the Disaster Damage Report Generator.

Pipeline (tries in order):
  1. Deep learning segmentation (seg_best_improved.pth or seg_best.pth)
     - U-Net++ / EfficientNet-B5 building segmentation (3-ch, single image)
  2. OpenCV per-image heuristics (spatial + colour + texture; unique per image)
  3. Filename keyword fallback

Checkpoint format expected  (matches Disaster_Damage_Assessment_Pipeline):
    {'state_dict': <OrderedDict>, 'best_iou': <float>}   ← seg checkpoints
"""

import os
import hashlib
from pathlib import Path

# ── Optional dependency checks ────────────────────────────────────────────
try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import torchvision.models as tv_models
    TV_AVAILABLE = True
except ImportError:
    TV_AVAILABLE = False

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALB_AVAILABLE = True
except ImportError:
    ALB_AVAILABLE = False

# ── Checkpoint paths ──────────────────────────────────────────────────────
# Segmentation models (U-Net++ / EfficientNet-B5, 3-channel input)
SEG_MODEL_PATHS = [
    "seg_best_improved.pth",
    "seg_best.pth",
]
# Classification model (DualResNet50, pre + post 224×224 patches)
CLS_MODEL_PATH = "cls_best.pth"

# xView2 4-class damage map (matches Config.DAMAGE_CLASSES in pipeline)
DAMAGE_CLASSES = {0: "no-damage", 1: "minor-damage",
                  2: "major-damage", 3: "destroyed"}


# ═════════════════════════════════════════════════════════════════════════════
# Model builders  (mirror the pipeline definitions exactly)
# ═════════════════════════════════════════════════════════════════════════════

def _build_seg_model(in_channels: int = 3, num_classes: int = 1):
    """U-Net++ with EfficientNet-B5 backbone — matches checkpoint architecture.

    The saved checkpoints (seg_best_improved.pth, etc.) were trained with
    EfficientNet-B5 (39 MBConv blocks, keys: encoder._conv_stem / encoder._blocks.0-38).
    Using B3 (26 blocks) caused a strict state-dict key mismatch that silently
    fell back to OpenCV, producing the same percentage for every model selection.
    """
    if not SMP_AVAILABLE:
        raise ImportError("pip install segmentation-models-pytorch")
    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b5",   # B5 = 39 blocks; matches .pth checkpoints
        encoder_weights=None,             # weights come from checkpoint
        in_channels=in_channels,
        classes=num_classes,
        activation=None,
        decoder_attention_type="scse",
    )


class _DualResNet50(nn.Module):
    """Siamese ResNet50 — matches DualResNet50 in the pipeline."""
    def __init__(self, num_classes: int = 4, dropout: float = 0.4):
        super().__init__()
        if not TV_AVAILABLE:
            raise ImportError("pip install torchvision")
        backbone = tv_models.resnet50(weights=None)
        self.encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout), nn.Linear(512, num_classes),
        )

    def encode(self, x):
        return self.pool(self.encoder(x)).flatten(1)

    def forward(self, pre, post):
        return self.classifier(torch.abs(self.encode(post) - self.encode(pre)))


# ═════════════════════════════════════════════════════════════════════════════
# Transforms  (identical to pipeline's get_seg_transforms / get_cls_transforms)
# ═════════════════════════════════════════════════════════════════════════════

def _seg_transform(img_np: "np.ndarray") -> "torch.Tensor":
    """Resize → normalise → tensor  (512 × 512, ImageNet stats)."""
    if ALB_AVAILABLE:
        tf = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        return tf(image=img_np)["image"].unsqueeze(0)           # (1, 3, 512, 512)
    else:
        # Fallback without albumentations
        import torch
        img = cv2.resize(img_np, (512, 512)).astype("float32") / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        std  = np.array([0.229, 0.224, 0.225], dtype="float32")
        img  = (img - mean) / std
        return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)   # (1,3,512,512)


def _cls_transform(patch_np: "np.ndarray") -> "torch.Tensor":
    """Resize → normalise → tensor  (224 × 224, ImageNet stats)."""
    if ALB_AVAILABLE:
        tf = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        return tf(image=patch_np)["image"].unsqueeze(0)         # (1, 3, 224, 224)
    else:
        import torch
        patch = cv2.resize(patch_np, (224, 224)).astype("float32") / 255.0
        mean  = np.array([0.485, 0.456, 0.406], dtype="float32")
        std   = np.array([0.229, 0.224, 0.225], dtype="float32")
        patch = (patch - mean) / std
        return torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0)


# ═════════════════════════════════════════════════════════════════════════════
# Public API
# ═════════════════════════════════════════════════════════════════════════════

def analyze_image(image_path: str, pre_image_path: str = None) -> dict:
    """
    Analyse a disaster image and return a damage_input-compatible dict.

    Args:
        image_path:     Path to the POST-disaster image.
        pre_image_path: Optional PRE-disaster image for the classifier stage.
                        If omitted, the post image is used as its own reference
                        (absolute-difference → near-zero, so the classifier
                        falls back on absolute texture/colour of the post patch).
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # ── Try deep-learning pipeline ────────────────────────────────────────
    if TORCH_AVAILABLE and SMP_AVAILABLE:
        seg_path = _find_seg_model()
        if seg_path:
            try:
                return _analyze_with_dl(str(path), seg_path, pre_image_path)
            except Exception as e:
                print(f"[vision] DL pipeline failed ({e}); falling back to OpenCV")

    # ── Try OpenCV heuristics ─────────────────────────────────────────────
    if CV2_AVAILABLE:
        try:
            return _analyze_with_opencv(str(path))
        except Exception as e:
            print(f"[vision] OpenCV failed ({e}); using filename fallback")

    return _analyze_filename_fallback(path.name)


def analyze_image_bytes(image_bytes: bytes, filename: str = "upload.jpg",
                        pre_image_bytes: bytes = None) -> dict:
    import tempfile
    suffix = Path(filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    pre_tmp_path = None
    if pre_image_bytes:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp2:
            tmp2.write(pre_image_bytes)
            pre_tmp_path = tmp2.name

    try:
        return analyze_image(tmp_path, pre_image_path=pre_tmp_path)
    finally:
        os.unlink(tmp_path)
        if pre_tmp_path:
            os.unlink(pre_tmp_path)


# ═════════════════════════════════════════════════════════════════════════════
# Method 1 — Deep-learning  (U-Net++ segmentation + DualResNet50 classification)
# ═════════════════════════════════════════════════════════════════════════════

def _find_seg_model() -> "str | None":
    for p in SEG_MODEL_PATHS:
        if Path(p).exists():
            return p
    return None


def _load_seg_model(ckpt_path: str):
    """
    Build U-Net++ and load weights from a pipeline checkpoint.

    The pipeline saves:  torch.save({'state_dict': model.state_dict(),
                                     'best_iou': ..., 'epoch': ...}, path)
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # ── Determine actual in_channels from checkpoint ───────────────────────
    # The first conv weight has shape (out, in_ch, kH, kW).
    # Inspect the state dict so we build the model with matching channels.
    state = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if state is None:
        raise RuntimeError(
            f"Checkpoint '{ckpt_path}' has no 'state_dict' key. "
            f"Found keys: {list(ckpt.keys())}"
        )

    # Find the stem conv weight to infer in_channels.
    # EfficientNet-B5 key: 'encoder._conv_stem.weight'  shape=(out, in, kH, kW).
    # Must skip depthwise convs whose shape is (out, 1, kH, kW).
    in_channels = 3   # pipeline default
    for stem_key in ("encoder._conv_stem.weight", "encoder.model.conv_stem.weight",
                     "encoder.conv1.weight"):
        if stem_key in state:
            in_channels = int(state[stem_key].shape[1])
            break
    else:
        # Fallback: first non-depthwise 4-D conv weight
        for k, v in state.items():
            if "conv" in k.lower() and v.dim() == 4 and int(v.shape[1]) > 1:
                in_channels = int(v.shape[1])
                break

    model = _build_seg_model(in_channels=in_channels)

    # ── Try strict load first; fall back to filtered load on mismatch ─────
    try:
        model.load_state_dict(state, strict=True)
        load_mode = "strict"
    except RuntimeError as strict_err:
        # Identify which keys are actually compatible
        model_keys  = set(model.state_dict().keys())
        ckpt_keys   = set(state.keys())
        missing     = model_keys - ckpt_keys
        unexpected  = ckpt_keys - model_keys
        compatible  = {k: v for k, v in state.items() if k in model_keys
                       and v.shape == model.state_dict()[k].shape}
        if len(compatible) < len(model_keys) * 0.5:
            # Less than 50% of weights matched — truly wrong architecture
            raise RuntimeError(
                f"Checkpoint '{Path(ckpt_path).name}' is incompatible "
                f"({len(compatible)}/{len(model_keys)} keys matched). "
                f"Original error: {strict_err}"
            ) from None
        model.load_state_dict(compatible, strict=False)
        load_mode = (
            f"partial ({len(compatible)}/{len(model_keys)} keys; "
            f"missing={len(missing)}, unexpected={len(unexpected)})"
        )
        print(f"[vision] Warning: loaded {Path(ckpt_path).name} in partial mode — {load_mode}")

    model.eval()
    iou = ckpt.get("best_iou", ckpt.get("val_iou", "?"))
    print(f"[vision] Seg model loaded: {Path(ckpt_path).name}  "
          f"(in_ch={in_channels}, IoU={iou}, load={load_mode})")
    return model, in_channels


def _load_cls_model():
    """
    Build DualResNet50 and load weights.  Returns None if checkpoint absent.
    """
    if not Path(CLS_MODEL_PATH).exists():
        return None
    ckpt  = torch.load(CLS_MODEL_PATH, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if state is None:
        raise RuntimeError(
            f"Cls checkpoint has no 'state_dict' key. Keys: {list(ckpt.keys())}"
        )
    model = _DualResNet50(num_classes=4)
    model.load_state_dict(state, strict=True)
    model.eval()
    f1 = ckpt.get("best_f1", ckpt.get("val_f1", "?"))
    print(f"[vision] Cls model loaded: {CLS_MODEL_PATH}  (F1={f1})")
    return model


def _make_seg_heatmap(
    orig_bgr: "np.ndarray",
    prob: "np.ndarray",
    valid_contours: list = None,
    contour_classes: list = None,
) -> bytes:
    """
    Build a heatmap overlay PNG from the segmentation probability map.

    Args:
        orig_bgr:        Original image in BGR (H × W × 3).
        prob:            Seg model sigmoid output (H × W), values 0–1.
                         H/W may differ from orig_bgr — auto-resized.
        valid_contours:  List of cv2 contours (one per detected building).
        contour_classes: Parallel list of predicted damage class (0–3) per contour.
                         When supplied, each building outline is drawn in the
                         corresponding damage colour on top of the heatmap.

    Returns:
        PNG-encoded bytes of the blended overlay image.
    """
    # Damage-class colours (BGR): green / yellow / orange / red
    CLASS_COLORS = {
        0: (34,  197,  94),   # no-damage  — green
        1: (250, 204,  21),   # minor      — yellow
        2: (249, 115,  22),   # major      — orange
        3: (239,  68,  68),   # destroyed  — red
    }

    h, w = orig_bgr.shape[:2]

    # ── 1. Probability map → colourmap ─────────────────────────────────────
    prob_u8  = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    prob_u8  = cv2.resize(prob_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)

    # ── 2. Blend heatmap with original ─────────────────────────────────────
    overlay = cv2.addWeighted(orig_bgr, 0.45, heat_bgr, 0.55, 0)

    # ── 3. Per-building contours coloured by damage class ──────────────────
    if valid_contours and contour_classes:
        for cnt, cls in zip(valid_contours, contour_classes):
            color = CLASS_COLORS.get(cls, (180, 180, 180))
            cv2.drawContours(overlay, [cnt], -1, color, thickness=2)
            # Filled semi-transparent tint inside each contour
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
            tint = np.zeros_like(overlay)
            tint[:] = color
            overlay = np.where(
                mask[:, :, None].astype(bool),
                cv2.addWeighted(overlay, 0.65, tint, 0.35, 0),
                overlay,
            )
    elif valid_contours:
        # Seg-only: draw white outlines for detected buildings
        cv2.drawContours(overlay, valid_contours, -1, (255, 255, 255), thickness=1)

    # ── 4. Legend ───────────────────────────────────────────────────────────
    if valid_contours and contour_classes:
        legend_items = [
            ("No damage",  CLASS_COLORS[0]),
            ("Minor",      CLASS_COLORS[1]),
            ("Major",      CLASS_COLORS[2]),
            ("Destroyed",  CLASS_COLORS[3]),
        ]
        lx, ly, lh, pad = 10, 10, 18, 6
        box_h = len(legend_items) * (lh + pad) + pad
        cv2.rectangle(overlay, (lx - pad, ly - pad),
                      (lx + 130, ly + box_h), (20, 20, 20), cv2.FILLED)
        for i, (label, color) in enumerate(legend_items):
            y0 = ly + i * (lh + pad)
            cv2.rectangle(overlay, (lx, y0), (lx + 14, y0 + 14), color, cv2.FILLED)
            cv2.putText(overlay, label, (lx + 20, y0 + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

    _, buf = cv2.imencode(".png", overlay)
    return buf.tobytes()


def _to_bgr3(img: "np.ndarray") -> "np.ndarray":
    """Normalise any cv2-loaded array to uint8 3-channel BGR."""
    if img is None:
        raise ValueError("Image is None")
    # 16-bit → 8-bit
    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    elif img.dtype not in (np.uint8,):
        img = np.clip(img, 0, 255).astype(np.uint8)
    # Channel normalisation
    if img.ndim == 2:                          # grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                    # BGRA / RGBA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.shape[2] == 1:                    # single-channel 3D
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img


def _analyze_with_dl(image_path: str, seg_ckpt: str,
                     pre_image_path: str = None) -> dict:
    """
    Full two-stage DL inference.

    Stage 1 — Seg model: predicts a binary building mask.
    Stage 2 — Cls model (if cls_best.pth present):
               classifies each detected building patch as
               no-damage / minor / major / destroyed.
               When no pre image is supplied, the post image is used
               as its own 'pre' reference (self-comparison).
    """
    if not CV2_AVAILABLE:
        raise ImportError("pip install opencv-python")

    # ── Load images ──────────────────────────────────────────────────────
    post_bgr = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if post_bgr is None:
        raise ValueError(f"cv2 could not read: {image_path}")
    post_bgr = _to_bgr3(post_bgr)          # normalise to 3-channel BGR
    post_rgb = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2RGB)

    if pre_image_path and Path(pre_image_path).exists():
        pre_bgr = cv2.imread(pre_image_path, cv2.IMREAD_UNCHANGED)
        pre_bgr = _to_bgr3(pre_bgr)
        pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
        has_pre = True
    else:
        pre_rgb = post_rgb.copy()          # self-reference fallback
        has_pre = False

    orig_h, orig_w = post_rgb.shape[:2]

    # ── Stage 1: Building segmentation ───────────────────────────────────
    seg_model, in_channels = _load_seg_model(seg_ckpt)

    # For 6-channel models (pre+post concat), stack the two images
    with torch.no_grad():
        if in_channels == 6:
            pre_t  = _seg_transform(pre_rgb)
            post_t = _seg_transform(post_rgb)
            inp    = torch.cat([pre_t, post_t], dim=1)   # (1, 6, 512, 512)
        else:
            inp = _seg_transform(post_rgb)               # (1, 3, 512, 512)

        logit = seg_model(inp)                           # (1, 1, 512, 512)
        prob  = torch.sigmoid(logit).squeeze().cpu().numpy()  # (512, 512)

    # Resize mask back to original resolution
    mask = (prob > 0.5).astype(np.uint8)
    mask_full = cv2.resize(mask, (orig_w, orig_h),
                           interpolation=cv2.INTER_NEAREST)
    building_coverage = float(mask_full.mean())          # fraction of pixels = buildings

    # ── Stage 2a: Always detect building contours from seg mask ─────────────
    # This runs regardless of whether cls_best.pth is available, so that
    # total_buildings is always a real count and affected_pct is meaningful.
    MIN_AREA = 100   # pixels — matches Config.SEG_MIN_AREA
    contours, _ = cv2.findContours(
        (mask_full * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid_contours = [
        cnt for cnt in contours
        if (lambda b: b[2] * b[3] >= MIN_AREA)(cv2.boundingRect(cnt))
    ]
    seg_building_count = len(valid_contours)   # buildings found by seg model

    # ── Stage 2b: Per-building damage classification (requires cls_best.pth) ─
    cls_model = None
    try:
        cls_model = _load_cls_model()
    except Exception as e:
        print(f"[vision] Cls model load failed ({e}); using seg-only scoring")

    damage_counts = {0: 0, 1: 0, 2: 0, 3: 0}   # xView2 class → building count
    contour_classes = []   # parallel list: predicted damage class per valid_contour

    if cls_model is not None:
        with torch.no_grad():
            for cnt in valid_contours:
                x, y, w, h = cv2.boundingRect(cnt)
                # Skip degenerate patches — cls transform requires at least 1×1
                if w < 1 or h < 1:
                    contour_classes.append(0)   # treat as no-damage
                    damage_counts[0] += 1
                    continue
                post_patch = post_rgb[y:y+h, x:x+w]
                pre_patch  = pre_rgb [y:y+h, x:x+w]
                if post_patch.size == 0 or pre_patch.size == 0:
                    contour_classes.append(0)
                    damage_counts[0] += 1
                    continue
                try:
                    pre_t  = _cls_transform(pre_patch)
                    post_t = _cls_transform(post_patch)
                    logit  = cls_model(pre_t, post_t)
                    pred   = int(logit.argmax(1).item())
                except Exception:
                    pred = 0   # fallback: no-damage on per-patch error
                damage_counts[pred] += 1
                contour_classes.append(pred)

    total_buildings = sum(damage_counts.values())   # > 0 only when cls ran

    # ── Aggregate damage level ────────────────────────────────────────────
    if total_buildings > 0:
        # ── cls_model path: full per-building classification available ──
        destroyed_pct  = damage_counts[3] / total_buildings
        major_pct      = damage_counts[2] / total_buildings
        minor_pct      = damage_counts[1] / total_buildings

        if destroyed_pct > 0.30:
            damage_level, integrity, repair_cat = \
                "Catastrophic", "Destroyed", "Total Loss"
        elif destroyed_pct > 0.08 or (destroyed_pct + major_pct) > 0.50:
            damage_level, integrity, repair_cat = \
                "Major", "Severely Compromised", "Major Reconstruction"
        elif major_pct > 0.20 or (major_pct + minor_pct) > 0.40:
            damage_level, integrity, repair_cat = \
                "Moderate", "Compromised", "Partial Repair"
        else:
            damage_level, integrity, repair_cat = \
                "Minor", "Intact", "Cosmetic"

        damaged_bldgs = total_buildings - damage_counts[0]
        affected_pct  = int((damaged_bldgs / total_buildings) * 100)
        struct_detail = (
            f"Building Integrity: {integrity}. Repair: {repair_cat}. "
            f"{damage_counts[3]} destroyed | {damage_counts[2]} major | "
            f"{damage_counts[1]} minor | {damage_counts[0]} no-damage "
            f"(of {total_buildings} buildings detected)."
        )
        surr_detail = (
            f"Seg model: {building_coverage:.1%} of scene is buildings "
            f"({seg_building_count} contours). "
            f"Damage classifier: {affected_pct}% of buildings damaged. "
            + ("Pre+Post comparison." if has_pre else "Single-image (self-reference).")
        )

    elif seg_building_count > 0:
        # ── seg-only path: buildings found but no cls_best.pth ─────────────
        # Use building_coverage as a proxy: coverage drives the damage estimate.
        # Rule of thumb calibrated on xView2 scenes — not inflated by *3.0.
        if building_coverage > 0.45:
            damage_level, integrity, repair_cat = \
                "Catastrophic", "Destroyed", "Total Loss"
            affected_pct = 90
        elif building_coverage > 0.25:
            damage_level, integrity, repair_cat = \
                "Major", "Severely Compromised", "Major Reconstruction"
            affected_pct = int(building_coverage * 150)        # 25-45 % → 37-67 %
        elif building_coverage > 0.10:
            damage_level, integrity, repair_cat = \
                "Moderate", "Compromised", "Partial Repair"
            affected_pct = int(building_coverage * 200)        # 10-25 % → 20-50 %
        else:
            damage_level, integrity, repair_cat = \
                "Minor", "Intact", "Cosmetic"
            affected_pct = max(int(building_coverage * 100), 5)

        affected_pct = min(affected_pct, 95)
        struct_detail = (
            f"Integrity: {integrity}. Repair: {repair_cat}. "
            f"{seg_building_count} building(s) detected by seg model "
            f"(coverage {building_coverage:.1%}). "
            f"Seg-only mode — no classification model active."
        )
        surr_detail = (
            f"Seg-only mode: {seg_building_count} building(s), "
            f"{building_coverage:.1%} scene coverage. "
            + ("Pre+Post comparison." if has_pre else "Single-image (self-reference).")
        )

    else:
        # ── Neither cls nor seg found any buildings ─────────────────────────
        # Treat raw seg coverage as a scene-level damage signal.
        if building_coverage > 0.40:
            damage_level, integrity, repair_cat = \
                "Catastrophic", "Destroyed", "Total Loss"
        elif building_coverage > 0.20:
            damage_level, integrity, repair_cat = \
                "Major", "Severely Compromised", "Major Reconstruction"
        elif building_coverage > 0.08:
            damage_level, integrity, repair_cat = \
                "Moderate", "Compromised", "Partial Repair"
        else:
            damage_level, integrity, repair_cat = \
                "Minor", "Intact", "Cosmetic"
        affected_pct  = int(building_coverage * 100)
        struct_detail = (
            f"Integrity: {integrity}. Repair: {repair_cat}. "
            f"No individual buildings isolated (seg coverage {building_coverage:.1%})."
        )
        surr_detail = (
            f"Seg mask coverage: {building_coverage:.1%} of scene flagged. "
            + ("Pre+Post comparison." if has_pre else "Single-image (self-reference).")
        )

    seg_name = Path(seg_ckpt).stem
    method   = f"DL/{seg_name}" + ("+DualResNet50" if cls_model else "+SegOnly")

    # _damage_score: weighted fraction of damaged buildings (or raw coverage if no cls)
    if total_buildings > 0:
        _score = round(
            (damage_counts.get(3, 0) * 1.0 + damage_counts.get(2, 0) * 0.5 +
             damage_counts.get(1, 0) * 0.15) / total_buildings, 4
        )
    else:
        # seg-only: use affected_pct / 100 as the normalised score
        _score = round(affected_pct / 100.0, 4)

    # ── Heatmap overlay ───────────────────────────────────────────────────
    import base64
    heatmap_b64 = None
    try:
        heatmap_bytes = _make_seg_heatmap(
            orig_bgr=post_bgr,
            prob=prob,
            valid_contours=valid_contours if valid_contours else None,
            contour_classes=contour_classes if contour_classes else None,
        )
        heatmap_b64 = base64.b64encode(heatmap_bytes).decode("utf-8")
    except Exception as e:
        print(f"[vision] Heatmap generation failed ({e}); skipping")

    return {
        "damage_level":       damage_level,
        "affected_area":      f"{affected_pct}%",
        "structural_damage":  struct_detail,
        "surrounding_damage": surr_detail,
        "_analysis_method":   method,
        "_damage_score":      _score,
        "_seg_buildings":     seg_building_count,
        "_heatmap_b64":       heatmap_b64,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Method 2 — OpenCV per-image heuristics (unique result per image)
# ═════════════════════════════════════════════════════════════════════════════

def _make_opencv_heatmap(
    img_bgr: "np.ndarray",
    block_scores: list,
    rows: int,
    cols: int,
    bh: int,
    bw: int,
    edges: "np.ndarray",
    disaster_hint: str = None,
) -> bytes:
    """
    Build a spatial damage-intensity heatmap from OpenCV heuristic outputs.

    The 3×3 block-score grid is bicubically upscaled to full resolution,
    colourised with COLORMAP_JET, and blended over the original image.
    Canny edges are overlaid in white so structural detail stays visible.
    A disaster-type tint badge is drawn in the top-right corner when a hint
    was detected (flood → blue, wildfire → orange, earthquake → grey, tornado → yellow).
    """
    h, w = img_bgr.shape[:2]

    # ── 1. Upscale 3×3 block scores to full image resolution ───────────────
    score_grid = np.array(block_scores, dtype=np.float32).reshape(rows, cols)
    # Normalise to 0-1 relative to this image's own max
    grid_max = score_grid.max()
    if grid_max > 0:
        score_grid /= grid_max
    score_full = cv2.resize(score_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    score_full = np.clip(score_full, 0.0, 1.0)

    # ── 2. Colourmap + blend ────────────────────────────────────────────────
    score_u8 = (score_full * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(score_u8, cv2.COLORMAP_JET)
    overlay  = cv2.addWeighted(img_bgr, 0.45, heat_bgr, 0.55, 0)

    # ── 3. Edge overlay — brightens edge pixels so structure stays readable ─
    edge_mask = edges > 0
    overlay[edge_mask] = np.clip(
        overlay[edge_mask].astype(np.int32) + 55, 0, 255
    ).astype(np.uint8)

    # ── 4. Block-grid lines (subtle) ───────────────────────────────────────
    for r in range(1, rows):
        y = r * bh
        cv2.line(overlay, (0, y), (w, y), (60, 60, 60), 1)
    for c in range(1, cols):
        x = c * bw
        cv2.line(overlay, (x, 0), (x, h), (60, 60, 60), 1)

    # ── 5. Block score labels ───────────────────────────────────────────────
    for ri in range(rows):
        for ci in range(cols):
            idx   = ri * cols + ci
            score = block_scores[idx]
            cx    = ci * bw + bw // 2 - 18
            cy    = ri * bh + bh // 2 + 6
            cv2.putText(overlay, f"{score:.2f}", (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    # ── 6. Disaster-hint badge (top-right) ─────────────────────────────────
    HINT_COLORS = {
        "Flood":      (180, 120,  30),
        "Wildfire":   ( 30, 110, 220),
        "Earthquake": (140, 140, 140),
        "Tornado":    ( 30, 200, 220),
    }
    if disaster_hint and disaster_hint in HINT_COLORS:
        color = HINT_COLORS[disaster_hint]
        label = f"hint: {disaster_hint}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bx = w - tw - 18
        by = 10
        cv2.rectangle(overlay, (bx - 6, by - 2), (bx + tw + 6, by + th + 4),
                      (20, 20, 20), cv2.FILLED)
        cv2.rectangle(overlay, (bx - 6, by - 2), (bx + tw + 6, by + th + 4),
                      color, 1)
        cv2.putText(overlay, label, (bx, by + th),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    _, buf = cv2.imencode(".png", overlay)
    return buf.tobytes()


def _analyze_with_opencv(image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"cv2 could not read: {image_path}")

    h, w   = img.shape[:2]
    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv    = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Global features
    edges      = cv2.Canny(gray, 80, 200)
    edge_ratio = float(np.mean(edges > 0))
    lap_var    = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_sat   = float(np.mean(hsv[:, :, 1]))
    mean_val   = float(np.mean(hsv[:, :, 2]))

    b_mean = float(np.mean(img[:, :, 0]))
    g_mean = float(np.mean(img[:, :, 1]))
    r_mean = float(np.mean(img[:, :, 2]))

    # Spatial 3×3 block analysis — gives unique score per image
    rows, cols = 3, 3
    bh, bw = h // rows, w // cols
    block_scores = []
    for ri in range(rows):
        for ci in range(cols):
            blk = gray[ri*bh:(ri+1)*bh, ci*bw:(ci+1)*bw]
            be  = float(np.mean(cv2.Canny(blk, 80, 200) > 0))
            bl  = min(float(cv2.Laplacian(blk, cv2.CV_64F).var()) / 1500.0, 1.0)
            block_scores.append(be * 0.6 + bl * 0.4)
    spatial_std = float(np.std(block_scores))
    spatial_max = float(max(block_scores))

    # Disaster hints from pixel statistics
    blue_dom  = b_mean / (r_mean + g_mean + 1e-5)
    green_dom = g_mean / (r_mean + b_mean + 1e-5)
    grey_sim  = 1.0 - (abs(r_mean - g_mean) + abs(g_mean - b_mean)) / 255.0
    burn_hint = (1 - min(mean_sat / 128.0, 1.0)) * (1 - min(mean_val / 160.0, 1.0))

    if blue_dom > 0.55 and mean_sat > 55:
        disaster_hint = "Flood"
    elif burn_hint > 0.25:
        disaster_hint = "Wildfire"
    elif grey_sim > 0.80 and mean_val < 130:
        disaster_hint = "Earthquake"
    elif edge_ratio > 0.25 and spatial_std > 0.12:
        disaster_hint = "Tornado"
    else:
        disaster_hint = None

    score = (
        min(edge_ratio  / 0.30,   1.0) * 0.30 +
        min(lap_var     / 1500.0, 1.0) * 0.20 +
        min(spatial_std / 0.20,   1.0) * 0.20 +
        min(spatial_max / 0.50,   1.0) * 0.15 +
        burn_hint                       * 0.10 +
        (1 - min(mean_val / 180.0, 1.0)) * 0.05
    )

    if score >= 0.65:
        damage_level, integrity, repair_cat = "Catastrophic", "Destroyed", "Total Loss"
    elif score >= 0.45:
        damage_level, integrity, repair_cat = "Major", "Severely Compromised", "Major Reconstruction"
    elif score >= 0.28:
        damage_level, integrity, repair_cat = "Moderate", "Compromised", "Partial Repair"
    else:
        damage_level, integrity, repair_cat = "Minor", "Intact", "Cosmetic"

    affected_pct = int(min(score * 130, 95))
    notes = [f"edge={edge_ratio:.3f}", f"texture={lap_var:.0f}",
             f"spatial_std={spatial_std:.3f}", f"peak_block={spatial_max:.3f}"]
    if mean_sat < 70:    notes.append("low-saturation (smoke/ash)")
    if mean_val < 90:    notes.append("dark-tones (burn/flood shadow)")
    if blue_dom > 0.55:  notes.append("blue-dominant (surface water)")
    if burn_hint > 0.20: notes.append("burn-signature")
    if green_dom > 0.45: notes.append("high-vegetation")

    hint_str = f" | hint: {disaster_hint}" if disaster_hint else ""
    
    # ── OpenCV heatmap ─────────────────────────────────────────────────────
    import base64
    heatmap_b64 = None
    try:
        heatmap_bytes = _make_opencv_heatmap(
            img_bgr=img,
            block_scores=block_scores,
            rows=rows, cols=cols,
            bh=bh, bw=bw,
            edges=edges,
            disaster_hint=disaster_hint,
        )
        heatmap_b64 = base64.b64encode(heatmap_bytes).decode("utf-8")
    except Exception as e:
        print(f"[vision] OpenCV heatmap generation failed ({e}); skipping")

    result = {
        "damage_level":      damage_level,
        "affected_area":     f"{affected_pct}%",
        "structural_damage": (
            f"Integrity: {integrity}. Repair: {repair_cat}. "
            + ", ".join(notes) + "."
        ),
        "surrounding_damage": (
            f"Score {score:.4f}/1.00 (OpenCV spatial{hint_str}). "
            f"~{affected_pct}% of scene shows damage. "
            f"Spatial spread std={spatial_std:.3f}."
        ),
        "_analysis_method": "OpenCV/spatial",
        "_damage_score":    round(score, 4),
        "_heatmap_b64":     heatmap_b64,
    }
    if disaster_hint:
        result["_disaster_hint"] = disaster_hint
    return result


# ═════════════════════════════════════════════════════════════════════════════
# Method 3 — Filename fallback
# ═════════════════════════════════════════════════════════════════════════════

def _analyze_filename_fallback(filename: str) -> dict:
    fn = filename.lower()
    if any(k in fn for k in ["destroy", "catastroph", "total_loss"]):
        dmg, pct = "Catastrophic", "90%"
    elif any(k in fn for k in ["major", "severe", "heavy"]):
        dmg, pct = "Major", "65%"
    elif any(k in fn for k in ["minor", "light", "no_damage"]):
        dmg, pct = "Minor", "10%"
    elif any(k in fn for k in ["moderate", "partial"]):
        dmg, pct = "Moderate", "40%"
    else:
        h   = int(hashlib.md5(fn.encode()).hexdigest(), 16) % 4
        dmg = ["Minor", "Moderate", "Major", "Catastrophic"][h]
        pct = ["15%",   "40%",      "65%",   "85%"][h]
    return {
        "damage_level":      dmg,
        "affected_area":     pct,
        "structural_damage": "Estimated from filename. Install opencv-python for image analysis.",
        "surrounding_damage": "No pixel analysis performed.",
        "_analysis_method":  "filename-fallback",
    }


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 2:
        print("Usage: python vision.py <post_image> [pre_image]")
        sys.exit(1)
    pre = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(analyze_image(sys.argv[1], pre_image_path=pre), indent=2))