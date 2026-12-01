import argparse
import importlib
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "src" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
DETECTION_SIZE = (648, 486)
METHOD_CHOICES = {
    "1": ("original", "cloud_detection_original"),
    "2": ("otsu", "cloud_detection_OTSU"),
    "3": ("bsat", "cloud_detection_BSAT"),
}


def prompt_method():
    print("Choose cloud detection method:")
    print("  [1] Original (cloud_detection_original)")
    print("  [2] Otsu (cloud_detection_OTSU)")
    print("  [3] BSAT (cloud_detection_BSAT)")
    while True:
        choice = input("Press 1, 2, or 3 and hit Enter [default 2]: ").strip().lower()
        if choice == "":
            return "otsu", "cloud_detection_OTSU"
        if choice in METHOD_CHOICES:
            return METHOD_CHOICES[choice]
        for label, mod in METHOD_CHOICES.values():
            if choice in (label, mod.lower()):
                return label, mod
        print("Invalid selection. Enter 1, 2, or 3.")


def prompt_evaluation_set():
    binary_dir = PROJECT_ROOT / "data" / "datasets" / "evaluation" / "binary"
    print("Choose evaluation set:")
    print("  [1] Ideal (binary/ideal)")
    print("  [2] Difficult (binary)")
    while True:
        choice = input("Press 1 or 2 and hit Enter [default 1]: ").strip().lower()
        if choice == "":
            return binary_dir / "ideal"
        if choice in ("1", "ideal"):
            return binary_dir / "ideal"
        if choice in ("2", "difficult", "previous"):
            return binary_dir
        print("Invalid selection. Enter 1 or 2.")


def load_detector(method_name=None):
    if not method_name:
        return prompt_method()
    key = method_name.strip().lower()
    if key in METHOD_CHOICES:
        return METHOD_CHOICES[key]
    for label, mod in METHOD_CHOICES.values():
        if key in (label, mod.lower()):
            return label, mod
    return key, method_name


def find_image_pairs(input_dir):
    pairs = []
    for image_path in sorted(input_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if image_path.stem.lower() == "mask" or image_path.stem.lower().endswith(("_bin", "_mask")):
            continue

        ground_truth_path = image_path.with_name(f"{image_path.stem}_bin{image_path.suffix}")
        pairs.append((image_path, ground_truth_path if ground_truth_path.is_file() else None))
    return pairs


def find_mask_path(image_path, ground_truth_path):
    for extension in sorted(IMAGE_EXTENSIONS):
        mask_path = image_path.with_name(f"{image_path.stem}_mask{extension}")
        if mask_path.is_file():
            return mask_path

    if ground_truth_path is not None:
        for extension in sorted(IMAGE_EXTENSIONS):
            mask_path = ground_truth_path.with_name(f"{ground_truth_path.stem}_mask{extension}")
            if mask_path.is_file():
                return mask_path

    for mask_path in sorted(image_path.parent.iterdir()):
        if (
            mask_path.is_file()
            and mask_path.stem.lower() == "mask"
            and mask_path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            return mask_path

    raise FileNotFoundError(
        f"No mask found for {image_path.name}; expected a per-image *_mask file "
        "or a shared mask image in the dataset folder"
    )


def load_binary_mask(image_path, size):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    if (image.shape[1], image.shape[0]) != size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    return cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]


def compute_image_metrics(detected_mask, ground_truth_mask, evaluation_mask):
    valid_pixels = cv2.countNonZero(evaluation_mask)
    if valid_pixels == 0:
        return None

    valid_gt = cv2.bitwise_and(ground_truth_mask, evaluation_mask)
    valid_det = cv2.bitwise_and(detected_mask, evaluation_mask)

    tp = cv2.countNonZero(cv2.bitwise_and(valid_det, valid_gt))
    fp = cv2.countNonZero(cv2.bitwise_and(valid_det, cv2.bitwise_not(valid_gt)))
    fn = cv2.countNonZero(cv2.bitwise_and(cv2.bitwise_not(valid_det), valid_gt))
    gt_total = tp + fn

    detected_pct = (tp * 100.0 / gt_total) if gt_total else None
    missed_pct = (100.0 - detected_pct) if detected_pct is not None else None
    fp_pct = fp * 100.0 / valid_pixels
    iou = (tp * 100.0 / (tp + fp + fn)) if (tp + fp + fn) else 100.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_total": gt_total,
        "valid_pixels": valid_pixels,
        "detected_pct": detected_pct,
        "missed_pct": missed_pct,
        "fp_pct": fp_pct,
        "iou": iou,
    }


def make_comparison(
    original_image, detected_mask, ground_truth_mask, metrics,
    image_name, index, total, has_ground_truth=True,
):
    if not has_ground_truth:
        metric_text = "No ground truth; scores unavailable"
        false_positive_text = ""
        console_text = "no ground truth; scores unavailable"
    elif metrics is None:
        metric_text = "No valid pixels in mask  |  Intersection over Union: N/A"
        false_positive_text = "False positives: N/A"
        console_text = "no valid pixels in mask; Intersection over Union unavailable"
    else:
        false_positive_text = (
            f"False positives: {metrics['fp']} pixels "
            f"({metrics['fp_pct']:.2f}% of valid area)"
        )
        if metrics["detected_pct"] is not None:
            metric_text = (
                f"Detected: {metrics['detected_pct']:.2f}%  |  "
                f"Missed: {metrics['missed_pct']:.2f}%  |  Intersection over Union: {metrics['iou']:.2f}%"
            )
            console_text = (
                f"{metrics['detected_pct']:.2f}% detected, {metrics['missed_pct']:.2f}% missed; "
                f"{metrics['fp']} FP ({metrics['fp_pct']:.2f}%), Intersection over Union {metrics['iou']:.2f}%"
            )
        else:
            metric_text = f"No ground-truth clouds  |  Intersection over Union: {metrics['iou']:.2f}%"
            console_text = (
                f"no ground-truth clouds; {metrics['fp']} FP ({metrics['fp_pct']:.2f}%), "
                f"Intersection over Union {metrics['iou']:.2f}%"
            )

    width, height = DETECTION_SIZE
    header_height = 132
    panel = np.zeros((height + header_height, width * 3, 3), dtype=np.uint8)
    original_with_outline = cv2.resize(
        original_image, DETECTION_SIZE, interpolation=cv2.INTER_AREA
    )
    contours, _ = cv2.findContours(
        detected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(original_with_outline, contours, -1, (0, 255, 0), 2)
    panel[header_height:, :width] = original_with_outline
    panel[header_height:, width:width * 2] = cv2.cvtColor(detected_mask, cv2.COLOR_GRAY2BGR)
    if has_ground_truth:
        panel[header_height:, width * 2:] = cv2.cvtColor(ground_truth_mask, cv2.COLOR_GRAY2BGR)

    cv2.putText(panel, image_name, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, metric_text, (12, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, false_positive_text, (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"Image {index + 1}/{total}  |  Left/Right arrows: navigate  |  Q/Esc: quit",
        (12, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
    )
    cv2.putText(panel, "Detected outline", (12, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, "Detected", (width + 12, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, "Ground truth", (width * 2 + 12, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return panel, console_text


def format_overall_summary(method_name, evaluated_metrics):
    if not evaluated_metrics:
        return f"=== Overall Summary ({method_name}): No valid evaluations ==="

    tp_sum = sum(m["tp"] for m in evaluated_metrics)
    fp_sum = sum(m["fp"] for m in evaluated_metrics)
    fn_sum = sum(m["fn"] for m in evaluated_metrics)
    gt_sum = sum(m["gt_total"] for m in evaluated_metrics)
    valid_sum = sum(m["valid_pixels"] for m in evaluated_metrics)

    overall_det = (tp_sum * 100.0 / gt_sum) if gt_sum else 0.0
    overall_miss = 100.0 - overall_det if gt_sum else 0.0
    overall_fp = (fp_sum * 100.0 / valid_sum) if valid_sum else 0.0
    overall_iou = (tp_sum * 100.0 / (tp_sum + fp_sum + fn_sum)) if (tp_sum + fp_sum + fn_sum) else 100.0

    return "\n".join((
        f"=== Overall Summary ({method_name}, {len(evaluated_metrics)} images) ===",
        f"Detected: {overall_det:.2f}% | Missed: {overall_miss:.2f}%",
        f"False positives: {overall_fp:.2f}% of valid area",
        f"Score (Intersection over Union): {overall_iou:.2f}%",
    ))


def print_overall_summary(method_name, evaluated_metrics):
    print(f"\n{format_overall_summary(method_name, evaluated_metrics)}")


def get_navigation_action(key):
    if key in (ord("q"), ord("Q"), 27):
        return "quit"
    if key in (2424832, 65361):
        return "previous"
    if key in (2555904, 65363):
        return "next"
    return None


def create_comparison_for_pair(
    image_path, ground_truth_path, detector, result_path, index, total,
):
    mask_path = find_mask_path(image_path, ground_truth_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    detector.reset_tracking_state()
    _, _, _, detected_mask = detector.process_cloud_tracking(
        image,
        str(result_path),
        str(mask_path),
        return_cloud_mask=True,
    )
    detected_mask = cv2.resize(
        detected_mask, DETECTION_SIZE, interpolation=cv2.INTER_NEAREST
    )
    if ground_truth_path is not None:
        ground_truth_mask = load_binary_mask(ground_truth_path, DETECTION_SIZE)
        evaluation_mask = load_binary_mask(mask_path, DETECTION_SIZE)
        metrics = compute_image_metrics(detected_mask, ground_truth_mask, evaluation_mask)
    else:
        ground_truth_mask = np.zeros((DETECTION_SIZE[1], DETECTION_SIZE[0]), dtype=np.uint8)
        metrics = None
    comparison, metric_summary = make_comparison(
        image, detected_mask, ground_truth_mask, metrics,
        image_path.name, index, total, has_ground_truth=ground_truth_path is not None,
    )
    return comparison, metric_summary, metrics


def get_evaluation_set_label(input_dir):
    binary_dir = PROJECT_ROOT / "data" / "datasets" / "evaluation" / "binary"
    resolved_dir = input_dir.resolve()
    if resolved_dir == (binary_dir / "ideal").resolve():
        return "ideal"
    if resolved_dir == binary_dir.resolve():
        return "difficult"
    return input_dir.name


def save_comparison_showcases(
    image_pairs, detector, result_path, method_label, evaluation_set_label,
):
    output_dir = (
        PROJECT_ROOT / "data" / "datasets" / "evaluation"
        / "Comparison Result" / "0 saved results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink():
        raise OSError(f"Refusing to clear symlinked output directory: {output_dir}")

    safe_method_label = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in method_label
    )
    safe_evaluation_set_label = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in evaluation_set_label
    )
    for existing_path in output_dir.iterdir():
        if existing_path.is_dir() and not existing_path.is_symlink():
            shutil.rmtree(existing_path)
        else:
            existing_path.unlink()

    image_metrics = []
    for index, (image_path, ground_truth_path) in enumerate(image_pairs):
        comparison, _, metrics = create_comparison_for_pair(
            image_path, ground_truth_path, detector, result_path, index, len(image_pairs)
        )
        output_path = output_dir / (
            f"{safe_method_label}_{safe_evaluation_set_label}_"
            f"{image_path.stem}_comparison.png"
        )
        if not cv2.imwrite(str(output_path), comparison):
            raise OSError(f"Could not save comparison image: {output_path}")
        image_metrics.append((image_path.name, metrics))

    valid_metrics = [metrics for _, metrics in image_metrics if metrics is not None]
    score_lines = [
        f"Method: {method_label}",
        f"Evaluation set: {evaluation_set_label}",
        f"Images: {len(image_pairs)}",
        "",
        format_overall_summary(method_label, valid_metrics),
        "",
        "Per-image scores (Intersection over Union):",
    ]
    for image_name, metrics in image_metrics:
        score = f"{metrics['iou']:.2f}%" if metrics is not None else "N/A (no ground truth or valid pixels)"
        score_lines.append(f"{image_name}: {score}")

    scores_path = output_dir / f"{safe_method_label}_{safe_evaluation_set_label}_scores.txt"
    scores_path.write_text("\n".join(score_lines) + "\n", encoding="utf-8")
    print(f"Saved {len(image_pairs)} comparison images and scores to: {output_dir}")


def evaluate(input_dir, method_arg=None):
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Evaluation folder does not exist: {input_dir}")

    image_pairs = find_image_pairs(input_dir)
    if not image_pairs:
        raise FileNotFoundError(f"No supported images found in {input_dir}")

    method_label, module_name = load_detector(method_arg)
    detector = importlib.import_module(module_name)
    evaluated_metrics = {}

    with tempfile.TemporaryDirectory(prefix="cloud_detection_evaluation_") as temp_dir:
        result_path = Path(temp_dir) / "detection_result.jpg"
        window_name = f"Cloud detection evaluation ({method_label})"
        index = 0
        try:
            while 0 <= index < len(image_pairs):
                image_path, ground_truth_path = image_pairs[index]
                comparison, metric_summary, metrics = create_comparison_for_pair(
                    image_path, ground_truth_path, detector, result_path, index, len(image_pairs)
                )
                if ground_truth_path is not None and metrics is not None:
                    evaluated_metrics[image_path] = metrics

                print(f"[{index + 1}/{len(image_pairs)}] {image_path.name}: {metric_summary}")
                cv2.imshow(window_name, comparison)
                action = get_navigation_action(cv2.waitKeyEx(0))
                if action == "quit":
                    break
                if action == "previous":
                    index = max(0, index - 1)
                elif action == "next":
                    index = min(len(image_pairs) - 1, index + 1)
        finally:
            cv2.destroyAllWindows()

        print_overall_summary(method_label, list(evaluated_metrics.values()))
        save_choice = input(
            "Save comparison showcase images? This replaces the contents of "
            "'data/datasets/evaluation/Comparison Result/0 saved results' [y/N]: "
        ).strip().lower()
        if save_choice in ("y", "yes"):
            save_comparison_showcases(
                image_pairs,
                detector,
                result_path,
                method_label,
                get_evaluation_set_label(input_dir),
            )


def main():
    parser = argparse.ArgumentParser(
        description="Compare detected cloud shapes with matching *_bin ground-truth images."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Folder containing source images and their *_bin ground truth images. Prompts if omitted.",
    )
    parser.add_argument(
        "--method",
        default=None,
        help="Optional method ('1', '2', '3', 'original', 'otsu', 'bsat', or module name). Prompts if omitted.",
    )
    args = parser.parse_args()
    input_dir = args.input_dir.resolve() if args.input_dir else prompt_evaluation_set()
    evaluate(input_dir, args.method)


if __name__ == "__main__":
    main()