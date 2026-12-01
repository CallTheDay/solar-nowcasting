import gc
import os
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "src" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config


DETECTION_SIZE = (648, 486)

# These values carry cloud tracks across calls, just as in the original detector.
# reset_tracking_state() is useful when starting a separate dataset or camera session.
movement_history = []
accumulated_movements = {}
speed_history = {}
prev_centers = []
avg_rb_mask = None
mask_binary = None
mask_source_path = None
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def reset_tracking_state():
    global movement_history, accumulated_movements, speed_history, prev_centers
    global avg_rb_mask, mask_binary, mask_source_path

    movement_history = []
    accumulated_movements = {}
    speed_history = {}
    prev_centers = []
    avg_rb_mask = None
    mask_binary = None
    mask_source_path = None


def get_cardinal_direction(degrees):
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return directions[int((degrees % 360 + 22.5) / 45) % 8]


def process_cloud_tracking(img_raw, save_path_newest, mask_path, return_cloud_mask=False):
    global movement_history, accumulated_movements, speed_history, prev_centers, avg_rb_mask, mask_binary, mask_source_path, clahe

    # Detection and tracking use the same fixed-size frames as the original algorithm.
    min_frames_required = config.MIN_FRAMES_REQUIRED
    w, h = DETECTION_SIZE
    image_dimensions = (w, h)

    if img_raw is None:
        result = ("Unknown", "Unknown", "No Threat")
        return result + (None,) if return_cloud_mask else result

    if img_raw.shape[1] != w or img_raw.shape[0] != h:
        img_raw = cv2.resize(img_raw, image_dimensions, interpolation=cv2.INTER_AREA)

    # Load the camera's valid-sky mask once, then reuse it until the path changes.
    # Pixels outside the mask are excluded from both cloud detection and sky coverage.
    if avg_rb_mask is None:
        avg_rb_mask = np.zeros((h, w), dtype=np.float32)

    requested_mask_path = os.path.abspath(mask_path)
    if mask_binary is None or requested_mask_path != mask_source_path:
        mask_raw = cv2.imread(requested_mask_path) if os.path.isfile(requested_mask_path) else None
        if mask_raw is not None:
            mask_gray = cv2.cvtColor(mask_raw, cv2.COLOR_BGR2GRAY)
            mask_binary = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)[1]
            mask_binary = cv2.resize(mask_binary, image_dimensions, interpolation=cv2.INTER_NEAREST)
        else:
            mask_binary = np.full((h, w), 255, dtype=np.uint8)
        mask_source_path = requested_mask_path

    # Keep temporal smoothing consistent with the original, but use lighter
    # spatial cleanup so small cloud fragments are less likely to disappear.
    # alpha controls how quickly the accumulated binary cloud mask follows each frame.
    alpha = 0.8
    morph_k = np.ones((3, 3), np.uint8)
    gc.collect()

    # Shared with the original: R/B is a color feature that tends to separate
    # bright clouds from blue sky. Clipping avoids extreme ratios in dark pixels.
    blue_channel, _, red_channel = cv2.split(img_raw)
    r_b_feature = np.clip(red_channel.astype(np.float32) / (blue_channel.astype(np.float32) + 1e-6), 0.4, 1.6)
    del blue_channel, red_channel

    # Scale this frame's feature to 8-bit for OpenCV image operations.
    rb_norm = cv2.normalize(r_b_feature, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    del r_b_feature

    # Limit processing to the sky. CLAHE enhances local contrast in small tiles,
    # while its contrast limit helps avoid excessive amplification of noise.
    rb_masked = cv2.bitwise_and(rb_norm, rb_norm, mask=mask_binary)
    del rb_norm

    rb_clahe = clahe.apply(rb_masked)
    del rb_masked

    # Unlike the original fixed threshold (120), this method calculates a threshold
    # from this frame's valid-sky pixels. Masking here also excludes black
    # non-sky pixels from Otsu's histogram.
    valid_sky_mask = cv2.inRange(mask_binary, 1, 255)
    rb_clahe = cv2.bitwise_and(rb_clahe, rb_clahe, mask=valid_sky_mask)
    total_sky_pixels = cv2.countNonZero(valid_sky_mask)
    sky_vals = rb_clahe[valid_sky_mask > 0]

    # Skip thresholding only when contrast is extremely low. The original
    # stddev guard (20) rejected a cloud-heavy evaluation frame with stddev 16.
    # The percentile check catches a small bright tail (e.g. sparse clouds)
    # that standard deviation alone can miss when most pixels are clear sky.
    gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_mean = cv2.boxFilter(gray, -1, (25, 25), normalize=True)
    local_mean_square = cv2.boxFilter(gray * gray, -1, (25, 25), normalize=True)
    local_std = np.sqrt(np.maximum(local_mean_square - local_mean * local_mean, 0))
    texture_mask = cv2.compare(local_std, 2.0, cv2.CMP_GT)

    rb_thresh_raw = np.zeros((h, w), dtype=np.uint8)
    if sky_vals.size > 0:
        sky_std = float(np.std(sky_vals))
        sky_median = float(np.median(sky_vals))
        sky_iqr = float(np.percentile(sky_vals, 75) - np.percentile(sky_vals, 25))
        sky_upper_tail = float(np.percentile(sky_vals, 99.5) - sky_median)

        # A low-contrast, high-median feature distribution is a conservative
        # indication of an overcast deck. Such scenes should not be carved into
        # mixed clear/cloud regions by a weak Otsu split.
        is_overcast_uniform = (
            sky_std < 18.0
            and sky_iqr < 30.0
            and sky_upper_tail < 50.0
            and sky_median > 75.0
        )
        if is_overcast_uniform:
            rb_thresh_raw = valid_sky_mask.copy()
        else:
            otsu_ready = (
                sky_std > 15.0
                and sky_upper_tail > 20.0
            )
            if otsu_ready:
                # Otsu chooses a histogram split automatically for this image.
                # A modest offset below Otsu recovers dim cloud pixels. The higher
                # floor limits extra detections in bright/noisy conditions.
                otsu_thresh, _ = cv2.threshold(
                    sky_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                eff_thresh = max(otsu_thresh - 30.0, 70.0)
                _, rb_thresh_raw = cv2.threshold(
                    rb_clahe, eff_thresh, 255, cv2.THRESH_BINARY
                )
                rb_thresh_raw = cv2.bitwise_and(rb_thresh_raw, valid_sky_mask)

                # Warm illumination gradients can raise R/B across a smooth
                # sky and look cloud-like. Require local brightness texture.
                rb_thresh_raw = cv2.bitwise_and(rb_thresh_raw, texture_mask)

                candidate_pct = (
                    cv2.countNonZero(rb_thresh_raw) * 100.0 / total_sky_pixels
                )
                # With very little textured cloud evidence, prefer empty output
                # over assigning isolated gradient/noise pixels to cloud.
                if candidate_pct < 5.0:
                    rb_thresh_raw[:] = 0
    del rb_clahe

    # Convert the detected cloud area into the same qualitative sky summary
    # returned by the original algorithm.
    if total_sky_pixels > 0:
        cloud_percentage = (cv2.countNonZero(rb_thresh_raw) / total_sky_pixels) * 100
        if cloud_percentage < 10:
            sky_condition = "Clear"
        elif cloud_percentage < 30:
            sky_condition = "Mostly Clear"
        elif cloud_percentage < 60:
            sky_condition = "Partly Cloudy"
        elif cloud_percentage < 90:
            sky_condition = "Mostly Cloudy"
        else:
            sky_condition = "Overcast"
    else:
        sky_condition = "Unknown"

    # These downstream stages are shared with the original: blend detections
    # across frames, remove small/jagged regions, then retain sizable contours.
    cv2.accumulateWeighted(rb_thresh_raw, avg_rb_mask, alpha)
    rb_stable = cv2.threshold(avg_rb_mask.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)[1]
    rb_stable = cv2.morphologyEx(rb_stable, cv2.MORPH_OPEN, morph_k)

    rb_output = img_raw.copy()
    contours, _ = cv2.findContours(rb_stable, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 400]
    cloud_mask = None
    if return_cloud_mask:
        cloud_mask = np.zeros_like(rb_stable)
        cv2.drawContours(cloud_mask, valid_contours, -1, 255, cv2.FILLED)

    cv2.drawContours(rb_output, valid_contours, -1, (0, 0, 0), 1)

    current_centers = []
    frame_dxs = []
    frame_dys = []
    next_accumulated = {}
    next_speed_history = {}
    min_global_eta = float('inf')

    for cnt in valid_contours:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            current_centers.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))

    if prev_centers and current_centers:
        for c_idx, (cX, cY) in enumerate(current_centers):
            distances = [np.hypot(cX - pX, cY - pY) for (pX, pY) in prev_centers]
            min_distance_idx = int(np.argmin(distances))
            if distances[min_distance_idx] < 60:
                pX, pY = prev_centers[min_distance_idx]
                x, y, w_box, h_box = cv2.boundingRect(valid_contours[c_idx])

                dx = cX - pX
                dy = cY - pY
                if dx != 0 or dy != 0:
                    frame_dxs.append(dx)
                    frame_dys.append(dy)

                prev_total_dx, prev_total_dy = accumulated_movements.get((pX, pY), (0, 0))
                total_dx = prev_total_dx + dx
                total_dy = prev_total_dy + dy
                next_accumulated[(cX, cY)] = (total_dx, total_dy)

                current_frame_speed = np.hypot(dx, dy) / 10.0
                updated_speeds = (speed_history.get((pX, pY), []) + [current_frame_speed])[-4:]
                next_speed_history[(cX, cY)] = updated_speeds
                avg_speed = np.median(updated_speeds)

                if dy < 0 and avg_speed > 0:
                    x_top = cX - cY * (dx / dy)
                    if 0 <= x_top < w:
                        cv2.circle(rb_output, (cX, cY), 4, (0, 0, 255), -1)
                        dy_per_second = (abs(dy) / np.hypot(dx, dy)) * avg_speed if np.hypot(dx, dy) > 0 else abs(dy) / 10.0
                        if dy_per_second > 0.1:
                            eta_seconds = (y + h_box) / dy_per_second
                            min_global_eta = min(min_global_eta, eta_seconds)
                            obj_eta_text = f"Shade: {int(eta_seconds // 60)}m {int(eta_seconds % 60)}s"
                        else:
                            obj_eta_text = "Shade: Stagnant"
                    else:
                        obj_eta_text = "-"
                else:
                    obj_eta_text = "-"

                if total_dx == 0 and total_dy == 0:
                    obj_eta_text = "Shade: Tracking..."

                if obj_eta_text != "-":
                    cv2.putText(rb_output, obj_eta_text, (cX - 25, cY + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 255) if dy < 0 else (0, 100, 0), 1, cv2.LINE_AA)

        if frame_dxs and frame_dys:
            movement_history.append((np.median(frame_dxs), np.median(frame_dys)))
            if len(movement_history) > 90:
                movement_history.pop(0)

    accumulated_movements = next_accumulated
    speed_history = next_speed_history

    if len(movement_history) >= min_frames_required:
        dx_values = [v[0] for v in movement_history]
        dy_values = [v[1] for v in movement_history]

        def filter_outliers(data):
            q25, q75 = np.percentile(data, [25, 75])
            iqr = q75 - q25
            return [x for x in data if (q25 - 1.5 * iqr) <= x <= (q75 + 1.5 * iqr)]

        filtered_dx = filter_outliers(dx_values)
        filtered_dy = filter_outliers(dy_values)
        final_dx = np.mean(filtered_dx) if filtered_dx else np.mean(dx_values)
        final_dy = np.mean(filtered_dy) if filtered_dy else np.mean(dy_values)

        compass_movement_direction = (90 - np.degrees(np.arctan2(final_dy, final_dx))) % 360
        true_bearing = (config.CAMERA_DIRECTION + compass_movement_direction) % 360
        global_cardinal_result = f"{true_bearing:.1f} deg ({get_cardinal_direction(true_bearing)})"
    else:
        global_cardinal_result = "Calculating..."

    prev_centers = current_centers
    result_path = Path(save_path_newest)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(result_path), rb_output):
        raise OSError(f"Could not write cloud detection result: {result_path}")

    del rb_output, contours, valid_contours, rb_stable, rb_thresh_raw
    gc.collect()

    global_shade_eta = (
        f"{int(min_global_eta // 60)}m {int(min_global_eta % 60)}s"
        if min_global_eta != float('inf') else "No Threat"
    )

    result = (global_cardinal_result, sky_condition, global_shade_eta)
    return result + (cloud_mask,) if return_cloud_mask else result