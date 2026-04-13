from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MISSING_DEPS: List[str] = []
try:
    import cv2
except Exception:
    cv2 = None
    MISSING_DEPS.append("opencv-python")

try:
    import numpy as np
except Exception:
    np = None
    MISSING_DEPS.append("numpy")

try:
    import pandas as pd
except Exception:
    pd = None
    MISSING_DEPS.append("pandas")

try:
    from PIL import Image, ImageFilter
except Exception:
    Image = None
    ImageFilter = None
    MISSING_DEPS.append("Pillow")

try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None
    MISSING_DEPS.append("scikit-learn")


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
TARGET_SIZE = (1024, 1024)
SCENE_CANDIDATES = [
    "forest",
    "ocean",
    "mountain",
    "indoor",
    "city",
    "sky",
    "abstract",
    "garden",
    "grassland",
]


@dataclass
class SceneClassifier:
    processor: object
    model: object
    use_heuristic: bool = False


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def list_images(input_dir: Path) -> List[Path]:
    return sorted([p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file()])


def ensure_core_dependencies() -> None:
    if MISSING_DEPS:
        raise ImportError(
            "Missing required dependencies: "
            + ", ".join(sorted(set(MISSING_DEPS)))
            + ". Please run: pip install -r requirements.txt"
        )


def check_image_standard(image_path: Path) -> Tuple[int, int, str, Tuple[int, int]]:
    with Image.open(image_path) as img:
        width, height = img.size
        mode = img.mode
    arr = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    dpi = (72, 72)
    if arr is None:
        raise ValueError("Image cannot be read by OpenCV")
    return width, height, mode, dpi


def preprocess_image(image_path: Path, target_size: Tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("OpenCV failed to read image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    target_w, target_h = target_size

    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def extract_main_colors(rgb: np.ndarray, n_colors: int = 5) -> Dict[str, object]:
    pixels = rgb.reshape(-1, 3)
    kmeans = KMeans(n_clusters=n_colors, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centers = np.clip(np.round(kmeans.cluster_centers_), 0, 255).astype(int)

    counts = np.bincount(labels, minlength=n_colors)
    ratios = counts / counts.sum()
    order = np.argsort(-ratios)

    out: Dict[str, object] = {}
    for rank, idx in enumerate(order, start=1):
        color = tuple(centers[idx].tolist())
        out[f"color_{rank}_rgb"] = str(color)
        out[f"color_{rank}_hex"] = rgb_to_hex(color)
        out[f"color_{rank}_ratio"] = float(ratios[idx])
    return out


def extract_color_temperature_ratio(rgb: np.ndarray) -> Dict[str, float]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0

    neutral = (s < 0.15) | (v < 0.15)
    warm = ((h <= 60) | (h >= 330)) & (~neutral)
    cool = (~warm) & (~neutral)

    total = float(h.size)
    return {
        "warm_color_ratio": float(warm.sum() / total),
        "cool_color_ratio": float(cool.sum() / total),
        "neutral_color_ratio": float(neutral.sum() / total),
    }


def extract_saturation(rgb: np.ndarray) -> Dict[str, float]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    return {"saturation_mean": float(s.mean()), "saturation_std": float(s.std())}


def extract_brightness(rgb: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return {"brightness_mean": float(gray.mean()), "brightness_std": float(gray.std())}


def extract_contrast(rgb: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    contrast_rms = float(gray.std())

    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    local = np.abs(gray - blur)
    return {
        "contrast_rms": contrast_rms,
        "contrast_local_mean": float(local.mean()),
    }


def edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if cv2 is not None:
        return cv2.Canny(gray, threshold1=80, threshold2=180)
    pil_img = Image.fromarray(gray)
    edges = pil_img.filter(ImageFilter.FIND_EDGES)
    return np.array(edges)


def estimate_whitespace(rgb: np.ndarray, grid_size: int = 32, low_info_quantile: float = 0.35) -> Dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    edges = edge_map(rgb).astype(np.float32) / 255.0

    h, w = gray.shape
    block_h = h // grid_size
    block_w = w // grid_size
    scores = []
    blocks = []

    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = gy * block_h, (gy + 1) * block_h if gy < grid_size - 1 else h
            x0, x1 = gx * block_w, (gx + 1) * block_w if gx < grid_size - 1 else w
            g = gray[y0:y1, x0:x1]
            e = edges[y0:y1, x0:x1]
            local_var = float(g.var())
            edge_den = float(e.mean())
            info = 0.6 * edge_den + 0.4 * local_var
            scores.append(info)
            blocks.append((y0, y1, x0, x1))

    threshold = float(np.quantile(scores, low_info_quantile))
    whitespace_mask = np.zeros((h, w), dtype=np.uint8)
    for score, (y0, y1, x0, x1) in zip(scores, blocks):
        if score <= threshold:
            whitespace_mask[y0:y1, x0:x1] = 1

    ratio = float(whitespace_mask.mean())
    return {"whitespace_ratio": ratio, "_whitespace_mask": whitespace_mask}


def compute_visual_balance(rgb: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    edges = edge_map(rgb).astype(np.float32) / 255.0
    weight = 0.5 * gray + 0.5 * edges

    h, w = weight.shape
    left = float(weight[:, : w // 2].sum())
    right = float(weight[:, w // 2 :].sum())
    top = float(weight[: h // 2, :].sum())
    bottom = float(weight[h // 2 :, :].sum())

    lr_diff = abs(left - right) / (left + right + 1e-8)
    tb_diff = abs(top - bottom) / (top + bottom + 1e-8)
    balance = float(1.0 - 0.5 * (lr_diff + tb_diff))

    return {
        "visual_balance_score": balance,
        "left_right_weight_diff": float(lr_diff),
        "top_bottom_weight_diff": float(tb_diff),
    }


def compute_edge_density(rgb: np.ndarray) -> Dict[str, float]:
    edges = edge_map(rgb)
    den = float((edges > 0).mean())
    return {"edge_density": den, "_edge_img": edges}


def compute_image_complexity(rgb: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    prob = hist / (hist.sum() + 1e-12)
    entropy = float(-(prob * np.log2(prob + 1e-12)).sum())

    orb = cv2.ORB_create(nfeatures=1000)
    keypoints = orb.detect(gray, None)
    kp_count = float(len(keypoints))

    edge_den = compute_edge_density(rgb)["edge_density"]
    entropy_n = min(entropy / 8.0, 1.0)
    kp_n = min(kp_count / 1000.0, 1.0)
    complexity = float(0.4 * edge_den + 0.3 * entropy_n + 0.3 * kp_n)

    return {
        "image_entropy": entropy,
        "feature_point_count": kp_count,
        "image_complexity_score": complexity,
    }


def init_scene_classifier() -> Optional[SceneClassifier]:
    try:
        from transformers import CLIPModel, CLIPProcessor

        model_name = "openai/clip-vit-base-patch32"
        processor = CLIPProcessor.from_pretrained(model_name)
        model = CLIPModel.from_pretrained(model_name)
        return SceneClassifier(processor=processor, model=model)
    except Exception as exc:
        logging.warning("Scene classifier unavailable, fallback to heuristic mode: %s", exc)
        return SceneClassifier(processor=None, model=None, use_heuristic=True)


def heuristic_scene_classify(rgb: np.ndarray) -> Dict[str, object]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    edge_den = float((edge_map(rgb) > 0).mean())

    blue_ratio = float((((h >= 180) & (h <= 260)) & (s > 0.2)).mean())
    green_ratio = float((((h >= 70) & (h <= 170)) & (s > 0.2)).mean())
    bright_ratio = float((v > 0.75).mean())
    low_sat_ratio = float((s < 0.2).mean())

    scores = {
        "ocean": 0.7 * blue_ratio + 0.2 * bright_ratio + 0.1 * (1 - edge_den),
        "sky": 0.5 * blue_ratio + 0.35 * bright_ratio + 0.15 * (1 - edge_den),
        "forest": 0.7 * green_ratio + 0.2 * edge_den + 0.1 * (1 - bright_ratio),
        "grassland": 0.6 * green_ratio + 0.3 * bright_ratio + 0.1 * (1 - edge_den),
        "mountain": 0.35 * edge_den + 0.35 * low_sat_ratio + 0.3 * (1 - green_ratio),
        "city": 0.5 * edge_den + 0.3 * low_sat_ratio + 0.2 * (1 - green_ratio),
        "indoor": 0.4 * low_sat_ratio + 0.2 * edge_den + 0.4 * (1 - bright_ratio),
        "garden": 0.5 * green_ratio + 0.25 * edge_den + 0.25 * bright_ratio,
        "abstract": 0.5 * edge_den + 0.25 * s.std() + 0.25 * (1 - low_sat_ratio),
    }
    top3 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
    top1_label, top1_score = top3[0]
    soft_total = sum(v for _, v in top3) + 1e-9
    top3_fmt = [f"{k}:{(val / soft_total):.4f}" for k, val in top3]
    return {
        "scene_category": top1_label,
        "scene_confidence": float(top1_score),
        "scene_top3": ";".join(top3_fmt),
    }


def classify_scene(rgb: np.ndarray, classifier: Optional[SceneClassifier]) -> Dict[str, object]:
    if classifier is None:
        return {
            "scene_category": "unknown",
            "scene_confidence": np.nan,
            "scene_top3": "",
        }
    if classifier.use_heuristic:
        return heuristic_scene_classify(rgb)

    try:
        import torch

        pil_img = Image.fromarray(rgb)
        inputs = classifier.processor(text=SCENE_CANDIDATES, images=pil_img, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = classifier.model(**inputs)
            logits = outputs.logits_per_image[0]
            probs = logits.softmax(dim=0).cpu().numpy()

        order = np.argsort(-probs)
        top1 = int(order[0])
        top3 = [f"{SCENE_CANDIDATES[i]}:{probs[i]:.4f}" for i in order[:3]]
        return {
            "scene_category": SCENE_CANDIDATES[top1],
            "scene_confidence": float(probs[top1]),
            "scene_top3": ";".join(top3),
        }
    except Exception as exc:
        logging.warning("Scene classification failed: %s", exc)
        return {
            "scene_category": "unknown",
            "scene_confidence": np.nan,
            "scene_top3": "",
        }


def save_debug_images(base_name: str, out_dir: Path, rgb: np.ndarray, edge_img: np.ndarray, whitespace_mask: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{base_name}_preprocessed.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / f"{base_name}_edges.png"), edge_img)
    vis = (whitespace_mask * 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / f"{base_name}_whitespace.png"), vis)


def analyze_image(image_path: Path, classifier: Optional[SceneClassifier], vis_dir: Optional[Path]) -> Dict[str, object]:
    row: Dict[str, object] = {}
    width, height, mode, dpi = check_image_standard(image_path)

    if (width, height) != TARGET_SIZE or mode != "RGB":
        logging.warning(
            "%s not standard (size=%sx%s mode=%s dpi=%s), will be normalized to %sx%s RGB",
            image_path.name,
            width,
            height,
            mode,
            dpi,
            TARGET_SIZE[0],
            TARGET_SIZE[1],
        )

    rgb = preprocess_image(image_path, TARGET_SIZE)

    row.update(
        {
            "file_name": image_path.name,
            "width": TARGET_SIZE[0],
            "height": TARGET_SIZE[1],
        }
    )

    row.update(extract_main_colors(rgb))
    row.update(extract_color_temperature_ratio(rgb))
    row.update(extract_saturation(rgb))
    row.update(extract_brightness(rgb))
    row.update(extract_contrast(rgb))

    whitespace = estimate_whitespace(rgb)
    edge_info = compute_edge_density(rgb)
    row["whitespace_ratio"] = whitespace["whitespace_ratio"]

    row.update(compute_visual_balance(rgb))
    row["edge_density"] = edge_info["edge_density"]
    row.update(compute_image_complexity(rgb))
    row.update(classify_scene(rgb, classifier))

    if vis_dir is not None:
        save_debug_images(
            image_path.stem,
            vis_dir,
            rgb,
            edge_info["_edge_img"],
            whitespace["_whitespace_mask"],
        )

    return row


def save_to_excel(rows: List[Dict[str, object]], output_excel: Path) -> None:
    df = pd.DataFrame(rows)
    df.insert(0, "image_id", range(1, len(df) + 1))

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].round(4)

    output_excel.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_excel, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch healing-image feature extractor (Phase-1: 10 indicators)")
    parser.add_argument("--input_dir", type=str, required=True, help="Input image folder")
    parser.add_argument("--output_dir", type=str, default="output", help="Output folder")
    parser.add_argument("--output_excel", type=str, default="image_feature_analysis.xlsx", help="Excel file name")
    parser.add_argument("--save_debug", action="store_true", help="Save intermediate debug images")
    args = parser.parse_args()
    ensure_core_dependencies()

    setup_logging()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    vis_dir = output_dir / "visual_checks" if args.save_debug else None
    output_excel = output_dir / args.output_excel

    images = list_images(input_dir)
    if not images:
        raise FileNotFoundError(f"No jpg/jpeg/png images found in {input_dir}")

    classifier = init_scene_classifier()

    rows: List[Dict[str, object]] = []
    error_rows: List[Dict[str, str]] = []
    for img in images:
        try:
            row = analyze_image(img, classifier, vis_dir)
            rows.append(row)
            logging.info("Processed: %s", img.name)
        except Exception as exc:
            logging.exception("Failed to process %s", img.name)
            error_rows.append({"file_name": img.name, "error": str(exc)})

    save_to_excel(rows, output_excel)
    logging.info("Excel saved: %s", output_excel)

    if error_rows:
        err_path = output_dir / "error_log.csv"
        pd.DataFrame(error_rows).to_csv(err_path, index=False)
        logging.warning("Some images failed. Error log: %s", err_path)


if __name__ == "__main__":
    main()
