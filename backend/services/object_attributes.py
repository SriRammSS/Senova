"""
Attribute extractor for object crops.
Extracts dominant colors, shape descriptors, context labels, and builds
a rich attribute_text string that enables open-vocabulary matching via CLIP.
"""
import colorsys
import logging
from PIL import Image

logger = logging.getLogger(__name__)

# (name, hue_range_deg_or_None, min_saturation, value_range)
_COLOR_TABLE = [
    ("red",    (345, 360), 0.35, (0.20, 1.00)),
    ("red",    (0,   15),  0.35, (0.20, 1.00)),
    ("orange", (15,  40),  0.35, (0.30, 1.00)),
    ("yellow", (40,  65),  0.35, (0.40, 1.00)),
    ("green",  (65,  165), 0.22, (0.12, 1.00)),
    ("cyan",   (165, 195), 0.28, (0.22, 1.00)),
    ("blue",   (195, 260), 0.22, (0.12, 1.00)),
    ("purple", (260, 290), 0.22, (0.12, 1.00)),
    ("pink",   (290, 345), 0.18, (0.45, 1.00)),
    ("brown",  (10,  40),  0.28, (0.08, 0.42)),
    ("white",  None,       0.00, (0.86, 1.00)),
    ("silver", None,       0.00, (0.56, 0.86)),
    ("gray",   None,       0.00, (0.20, 0.56)),
    ("black",  None,       0.00, (0.00, 0.20)),
]


def _rgb_to_color_name(r: int, g: int, b: int) -> str:
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h_deg = h * 360.0
    for name, h_range, min_s, (v_lo, v_hi) in _COLOR_TABLE:
        if not (v_lo <= v <= v_hi):
            continue
        if s < min_s:
            continue
        if h_range is None:
            return name
        lo, hi = h_range
        if lo <= h_deg < hi:
            return name
    return "unknown"


def extract_dominant_colors(crop: Image.Image, n_colors: int = 3) -> list[str]:
    """Return up to n_colors dominant color name strings from the crop.

    Fix 5: Inset the crop by 10% on each side before sampling to exclude
    background/shelf pixels that bleed into the bounding-box padding and cause
    wrong dominant colours (e.g. a black+gold box returning 'silver gray brown').
    """
    try:
        w, h = crop.width, crop.height
        inset_x = max(1, int(w * 0.10))
        inset_y = max(1, int(h * 0.10))
        # Only inset if the result is still meaningful (≥8×8 px)
        if (w - 2 * inset_x) >= 8 and (h - 2 * inset_y) >= 8:
            crop = crop.crop((inset_x, inset_y, w - inset_x, h - inset_y))
        small = crop.resize((28, 28)).convert("RGB")
        counts: dict[str, int] = {}
        for r, g, b in small.getdata():
            name = _rgb_to_color_name(r, g, b)
            if name != "unknown":
                counts[name] = counts.get(name, 0) + 1
        ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        return [name for name, _ in ranked[:n_colors]]
    except Exception as exc:
        logger.debug("Color extraction failed: %s", exc)
        return []


def extract_shape_descriptors(bbox: dict, image_size: tuple[int, int]) -> dict:
    """Compute aspect ratio, area fraction, size category, and coarse shape."""
    try:
        x1 = bbox.get("x1", 0)
        y1 = bbox.get("y1", 0)
        x2 = bbox.get("x2", 0)
        y2 = bbox.get("y2", 0)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        img_w = max(1, image_size[0])
        img_h = max(1, image_size[1])
        area_fraction = (w * h) / (img_w * img_h)
        aspect_ratio = w / h

        if aspect_ratio > 2.5:
            shape = "wide"
        elif aspect_ratio < 0.4:
            shape = "tall"
        elif 0.82 <= aspect_ratio <= 1.22:
            shape = "square"
        else:
            shape = "rectangular"

        if area_fraction > 0.25:
            size_cat = "large"
        elif area_fraction > 0.05:
            size_cat = "medium"
        else:
            size_cat = "small"

        return {
            "aspect_ratio": round(aspect_ratio, 2),
            "area_fraction": round(area_fraction, 4),
            "shape": shape,
            "size_category": size_cat,
        }
    except Exception as exc:
        logger.debug("Shape extraction failed: %s", exc)
        return {}


def extract_context_labels(
    detection: dict,
    all_detections: list[dict],
    proximity_px: float = 220.0,
) -> list[str]:
    """Return labels of other nearby detections, sorted by closeness."""
    try:
        b = detection["bbox"]
        cx = (b["x1"] + b["x2"]) / 2
        cy = (b["y1"] + b["y2"]) / 2
        neighbors: list[tuple[float, str]] = []
        for other in all_detections:
            if other is detection:
                continue
            ob = other["bbox"]
            ocx = (ob["x1"] + ob["x2"]) / 2
            ocy = (ob["y1"] + ob["y2"]) / 2
            dist = ((cx - ocx) ** 2 + (cy - ocy) ** 2) ** 0.5
            if dist <= proximity_px:
                neighbors.append((dist, other["label"]))
        neighbors.sort()
        seen: set[str] = set()
        result: list[str] = []
        for _, lbl in neighbors:
            if lbl not in seen:
                seen.add(lbl)
                result.append(lbl)
        return result[:5]
    except Exception as exc:
        logger.debug("Context label extraction failed: %s", exc)
        return []


def build_attribute_text(
    label: str,
    colors: list[str],
    shape: dict,
    context: list[str],
    ocr_text: str = "",
) -> str:
    """Build a compact, searchable natural-language description of the object."""
    parts: list[str] = []
    if colors:
        parts.extend(colors)
    size_cat = shape.get("size_category")
    shape_name = shape.get("shape")
    if size_cat:
        parts.append(size_cat)
    if shape_name and shape_name != "rectangular":
        parts.append(shape_name)
    parts.append(label)
    if ocr_text:
        parts.append(ocr_text.strip())
    if context:
        parts.append("near " + " and ".join(context[:3]))
    return " ".join(parts)


def extract_attributes(
    crop: Image.Image,
    detection: dict,
    all_detections: list[dict],
    image_size: tuple[int, int],
    ocr_text: str = "",
) -> dict:
    """Full attribute extraction pipeline for a single detected object crop."""
    colors = extract_dominant_colors(crop)
    shape = extract_shape_descriptors(detection["bbox"], image_size)
    context = extract_context_labels(detection, all_detections)
    attribute_text = build_attribute_text(detection["label"], colors, shape, context, ocr_text)
    return {
        "dominant_colors": colors,
        "shape_descriptors": shape,
        "context_labels": context,
        "attribute_text": attribute_text,
        "ocr_text": ocr_text,
    }
