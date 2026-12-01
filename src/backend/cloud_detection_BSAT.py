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

    min_frames_required = config.MIN_FRAMES_REQUIRED
    w, h = DETECTION_SIZE
    image_dimensions = (w, h)

    if img_raw is None:
        result = ("Unknown", "Unknown", "No Threat")
        return result + (None,) if return_cloud_mask else result

    if img_raw.shape[1] != w or img_raw.shape[0] != h:
        img_raw = cv2.resize(img_raw, image_dimensions, interpolation=cv2.INTER_AREA)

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

    alpha = 0.8
    # Keep cleanup smaller than the original so thin cloud regions survive.
    morph_k = np.ones((3, 3), np.uint8)
    gc.collect()

    # Normalized red-blue difference: V_n = (R - B) / (R + B) scaled to 0..255
    blue_channel, _, red_channel = cv2.split(img_raw)
    r = red_channel.astype(np.float32)
    b = blue_channel.astype(np.float32)
    del blue_channel, red_channel

    vn = (r - b) / (r + b + 1e-6)
    del r, b
    vn_norm = np.clip((vn + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)
    del vn

    valid_sky_mask = cv2.inRange(mask_binary, 1, 255)
    total_sky_pixels = cv2.countNonZero(valid_sky_mask)
    vn_masked = cv2.bitwise_and(vn_norm, vn_norm, mask=valid_sky_mask)

    # A top-hat residual alone loses broad cloud decks because they have no
    # nearby clear-sky background to subtract. Classify the original feature
    # first, using its distribution over valid sky pixels only.
    sky_vals = vn_norm[valid_sky_mask > 0]
    rb_thresh_raw = np.zeros((h, w), dtype=np.uint8)
    if sky_vals.size > 0:
        sky_median = float(np.median(sky_vals))
        sky_std = float(np.std(sky_vals))
        sky_q10, sky_q95 = np.percentile(sky_vals, [10, 95])

        is_clear_sky = sky_median < 95.0 and sky_q95 < 110.0
        is_uniform_overcast = (
            sky_median > 105.0 and sky_std < 6.5 and sky_q10 > 100.0
        )

        if is_uniform_overcast:
            rb_thresh_raw = valid_sky_mask.copy()
        elif not is_clear_sky and sky_median < 100.0:
            # Retain the local residual detector for low-red/blue scenes,
            # where the global feature does not reliably separate cloud from sky.
            # Opening estimates broad background variation; its kernel should
            # be larger than cloud texture without letting gradients dominate.
            bg_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (151, 151))
            bg_estimate = cv2.morphologyEx(vn_masked, cv2.MORPH_OPEN, bg_kernel)
            bsat_diff = cv2.subtract(vn_masked, bg_estimate)
            bsat_clahe = clahe.apply(bsat_diff)
            residual_vals = bsat_clahe[valid_sky_mask > 0]

            if (
                np.std(residual_vals) > 12.0
                and np.percentile(residual_vals, 99.5) - np.median(residual_vals) > 15.0
            ):
                otsu_thresh, _ = cv2.threshold(
                    residual_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                eff_thresh = max(otsu_thresh - 30.0, 10.0)
                _, rb_thresh_raw = cv2.threshold(
                    bsat_clahe, eff_thresh, 255, cv2.THRESH_BINARY
                )
                rb_thresh_raw = cv2.bitwise_and(rb_thresh_raw, valid_sky_mask)

            del bg_estimate, bsat_diff, bsat_clahe, residual_vals
        elif not is_clear_sky:
            otsu_thresh, _ = cv2.threshold(
                sky_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            # A conservative offset reduces false positives in sparse-cloud
            # scenes, while a high feature median signals a cloud-dominated sky.
            if sky_median > 125.0:
                threshold_offset = -5.0
            elif sky_median >= 112.0 and sky_std >= 13.0:
                threshold_offset = 10.0
            elif 105.0 <= sky_median < 110.0 and sky_std < 11.0:
                threshold_offset = 0.0
            elif sky_std < 9.0 or sky_std >= 13.0:
                threshold_offset = 10.0
            else:
                threshold_offset = 15.0

            eff_thresh = max(otsu_thresh + threshold_offset, 112.0)
            _, rb_thresh_raw = cv2.threshold(
                vn_norm, eff_thresh, 255, cv2.THRESH_BINARY
            )
            rb_thresh_raw = cv2.bitwise_and(rb_thresh_raw, valid_sky_mask)

    green_channel = img_raw[:, :, 1].astype(np.float32)
    blue_channel = img_raw[:, :, 0].astype(np.float32)
    gb_norm = np.clip(
        ((green_channel - blue_channel) / (green_channel + blue_channel + 1e-6) + 1.0)
        * 127.5,
        0,
        255,
    )
    gb_values = gb_norm[valid_sky_mask > 0]
    if gb_values.size > 0 and np.std(gb_values) > 6.0:
        rb_thresh_raw[gb_norm < 122.0] = 0
    del green_channel, blue_channel, gb_norm, gb_values, vn_norm, vn_masked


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