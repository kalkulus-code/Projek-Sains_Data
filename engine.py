import cv2
import numpy as np
from PIL import Image


def preprocess_image(image):
    """
    Preprocess citra dengan CLAHE dan gamma correction adaptif agar lebih tahan
    pada kondisi sangat terang, sunset, sangat gelap, dan hujan.
    """
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))

    # CLAHE menjaga kontras lokal pada marka yang redup di sunset / hujan.
    lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_channel)
    lab_clahe = cv2.merge((l_clahe, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    enhanced_gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

    # Gamma adaptif:
    # - foto terlalu gelap -> gamma < 1 untuk mencerahkan marka
    # - foto sangat terang / sunset -> gamma > 1 untuk menahan highlight dan
    #   membuat marka jalan lebih menonjol terhadap langit yang overexposed
    if mean_brightness < 95:
        gamma = 0.78
    elif mean_brightness > 175:
        gamma = 1.22
    else:
        gamma = 1.0

    lut = np.array([(i / 255.0) ** gamma * 255 for i in range(256)], dtype=np.uint8)
    gamma_gray = cv2.LUT(enhanced_gray, lut)

    adaptive = cv2.adaptiveThreshold(
        gamma_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,
        4,
    )
    blur_gamma = cv2.GaussianBlur(gamma_gray, (5, 5), 0)
    blur_adaptive = cv2.GaussianBlur(adaptive, (5, 5), 0)
    edges_gamma = cv2.Canny(blur_gamma, 20, 80)
    edges_adaptive = cv2.Canny(blur_adaptive, 18, 72)
    edges = cv2.bitwise_or(edges_gamma, edges_adaptive)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    print(f"Preprocess brightness={mean_brightness:.1f}, gamma={gamma:.2f}")
    return img_cv, gamma_gray, adaptive, edges


def _order_line_points(x1, y1, x2, y2):
    if (y1 > y2) or (y1 == y2 and x1 < x2):
        return (x1, y1), (x2, y2)
    return (x2, y2), (x1, y1)


def _line_intersection(line_a, line_b):
    x1, y1, x2, y2 = line_a
    x3, y3, x4, y4 = line_b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return px, py


def _collect_lane_candidates(lines, width, height, y_offset=0):
    left_candidates = []
    right_candidates = []
    min_length = max(14, int(min(width, height) * 0.04))
    lower_band_y = height * 0.34
    center_x = width / 2.0

    for line in lines:
        x1, y1, x2, y2 = line[0]
        x1 = float(x1)
        y1 = float(y1 + y_offset)
        x2 = float(x2)
        y2 = float(y2 + y_offset)

        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_length:
            continue

        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1.0:
            continue

        slope = dy / dx
        angle_deg = np.degrees(np.arctan(abs(slope)))
        if angle_deg < 8 or angle_deg > 84:
            continue

        bottom_pt, top_pt = _order_line_points(x1, y1, x2, y2)
        if bottom_pt[1] < lower_band_y:
            continue

        candidate = {
            "line": (x1, y1, x2, y2),
            "bottom": bottom_pt,
            "top": top_pt,
            "length": length,
            "slope": slope,
            "angle": angle_deg,
        }

        if slope < 0 and bottom_pt[0] <= center_x + width * 0.35:
            left_candidates.append(candidate)
        elif slope > 0 and bottom_pt[0] >= center_x - width * 0.35:
            right_candidates.append(candidate)

    return left_candidates, right_candidates


def _build_pair_mask(image_shape, left_line, right_line, vanishing_point):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    vp_x, vp_y = vanishing_point
    polygon = np.array(
        [
            [left_line["bottom"][0], left_line["bottom"][1]],
            [left_line["top"][0], left_line["top"][1]],
            [vp_x, vp_y],
            [right_line["top"][0], right_line["top"][1]],
            [right_line["bottom"][0], right_line["bottom"][1]],
        ],
        dtype=np.float32,
    )
    polygon[:, 0] = np.clip(polygon[:, 0], 0, image_shape[1] - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, image_shape[0] - 1)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
    return mask


def _build_single_line_mask(image_shape, lane_line, side):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    height, width = image_shape[:2]
    top_y = int(min(lane_line["top"][1], height * 0.78))
    bottom_y = height - 1
    if side == "left":
        x0 = 0
        x1 = int(min(width - 1, max(lane_line["bottom"][0], lane_line["top"][0]) + width * 0.28))
    else:
        x0 = int(max(0, min(lane_line["bottom"][0], lane_line["top"][0]) - width * 0.28))
        x1 = width - 1

    polygon = np.array(
        [
            [x0, bottom_y],
            [x1, bottom_y],
            [x1, top_y],
            [x0, top_y],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def _analyze_color_region(image_cv, gray_img, mask):
    pixel_count = int(np.count_nonzero(mask))
    if pixel_count < max(300, int(image_cv.shape[0] * image_cv.shape[1] * 0.008)):
        return False, {
            "reason": "Area validasi terlalu kecil",
            "histogram_valid": False,
            "pixel_count": pixel_count,
        }

    hsv_img = cv2.cvtColor(image_cv, cv2.COLOR_BGR2HSV)
    gray_hist = cv2.calcHist([gray_img], [0], mask, [256], [0, 256]).flatten()
    sat_hist = cv2.calcHist([hsv_img], [1], mask, [256], [0, 256]).flatten()
    total_gray = float(gray_hist.sum())
    total_sat = float(sat_hist.sum())
    if total_gray <= 0 or total_sat <= 0:
        return False, {
            "reason": "Histogram kosong",
            "histogram_valid": False,
            "pixel_count": pixel_count,
        }

    masked_gray = gray_img[mask > 0]
    masked_hsv = hsv_img[mask > 0]
    masked_bgr = image_cv[mask > 0]

    mean_gray = float(np.mean(masked_gray))
    mean_sat = float(np.mean(masked_hsv[:, 1]))
    mean_val = float(np.mean(masked_hsv[:, 2]))
    mean_bgr = np.mean(masked_bgr, axis=0)
    color_spread = float(np.max(mean_bgr) - np.min(mean_bgr))

    dark_ratio = float(gray_hist[:180].sum() / total_gray)
    low_sat_ratio = float(sat_hist[:100].sum() / total_sat)
    bright_ratio = float(gray_hist[205:].sum() / total_gray)

    is_valid = (
        dark_ratio >= 0.28
        and low_sat_ratio >= 0.42
        and bright_ratio <= 0.58
        and mean_sat <= 110.0
        and mean_val <= 225.0
        and color_spread <= 120.0
    )

    return is_valid, {
        "reason": "Area jalan masih terbaca sebagai aspal" if is_valid else "Area jalan terlalu terang atau terlalu berwarna",
        "histogram_valid": is_valid,
        "pixel_count": pixel_count,
        "mean_gray": mean_gray,
        "mean_sat": mean_sat,
        "mean_val": mean_val,
        "dark_ratio": dark_ratio,
        "low_sat_ratio": low_sat_ratio,
        "bright_ratio": bright_ratio,
        "color_spread": color_spread,
    }


def calculate_vanishing_point(lines):
    if lines is None or len(lines) < 2:
        return None, None, 0.0

    intersections = []
    valid_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        valid_lines.append((slope, x1, y1, x2, y2))

    for i in range(len(valid_lines)):
        for j in range(i + 1, len(valid_lines)):
            m1, x1a, y1a, _, _ = valid_lines[i]
            m2, x1b, y1b, _, _ = valid_lines[j]
            if abs(m1 - m2) < 0.01:
                continue
            try:
                x_intersect = (y1b - y1a + m1 * x1a - m2 * x1b) / (m1 - m2)
                y_intersect = m1 * (x_intersect - x1a) + y1a
                intersections.append((x_intersect, y_intersect))
            except Exception:
                continue

    if not intersections:
        return None, None, 0.0

    vp_x = float(np.mean([p[0] for p in intersections]))
    vp_y = float(np.mean([p[1] for p in intersections]))
    convergence_score = len(intersections) / (len(valid_lines) * (len(valid_lines) - 1) / 2) if len(valid_lines) > 1 else 0.0
    return vp_x, vp_y, convergence_score


def validate_road_image(image_cv, gray_img, edges, model_confidence=None):
    """
    Validasi fleksibel untuk foto jalan raya. Jika confidence model > 80%,
    validation gate yang terlalu ketat akan di-override.
    """
    height, width = edges.shape
    roi_start = int(height * 0.40)
    roi = edges[roi_start:height, :]

    lines = cv2.HoughLinesP(
        roi,
        1,
        np.pi / 180,
        22,
        minLineLength=max(12, int(min(height, width) * 0.03)),
        maxLineGap=28,
    )
    line_count = 0 if lines is None else len(lines)
    print(f"Jumlah Garis Terdeteksi: {line_count}")

    if model_confidence is not None and model_confidence >= 80:
        return True, False, "Valid - model confidence override", line_count, {
            "reason": f"Model confidence {model_confidence:.2f}% melebihi ambang 80%, filter V-Shape di-override",
            "confidence": "MODEL_OVERRIDE",
            "model_confidence": model_confidence,
            "line_count": line_count,
            "vshape_valid": True,
            "vanishing_point_valid": True,
            "histogram_valid": True,
            "override": True,
        }

    if line_count == 0:
        return False, False, "⚠️ Pola lajur jalan tidak ditemukan. Mohon upload foto dashcam yang valid!", line_count, {
            "reason": "Tidak ada garis yang terdeteksi pada ROI bawah",
            "confidence": "REJECT",
            "line_count": line_count,
            "vshape_valid": False,
            "vanishing_point_valid": False,
            "histogram_valid": False,
        }

    left_candidates, right_candidates = _collect_lane_candidates(lines, width, height, roi_start)
    single_candidates = left_candidates + right_candidates

    pair_match = None
    if left_candidates and right_candidates:
        center_x = width / 2.0
        best_score = -np.inf
        for left in left_candidates:
            for right in right_candidates:
                intersection = _line_intersection(left["line"], right["line"])
                if intersection is None:
                    continue
                vp_x, vp_y = intersection
                if not (0.12 * width <= vp_x <= 0.88 * width):
                    continue
                if not (0.02 * height <= vp_y <= 0.80 * height):
                    continue
                if vp_y >= min(left["bottom"][1], right["bottom"][1]):
                    continue
                gap = right["bottom"][0] - left["bottom"][0]
                if gap < width * 0.08:
                    continue
                slope_balance = 1.0 - min(abs(abs(left["slope"]) - abs(right["slope"])) / max(abs(left["slope"]), abs(right["slope"])), 1.0)
                center_score = 1.0 - min(abs(vp_x - center_x) / (width / 2.0), 1.0)
                gap_score = min(gap / (width * 0.45), 1.0)
                score = 0.45 * center_score + 0.30 * gap_score + 0.25 * slope_balance
                if score > best_score:
                    best_score = score
                    pair_match = {
                        "left": left,
                        "right": right,
                        "vanishing_point": (vp_x, vp_y),
                        "score": score,
                        "mode": "pair",
                    }

    selected_mask = None
    selected_mode = "none"
    selected_reason = ""

    if pair_match is not None:
        selected_mask = _build_pair_mask(image_cv.shape, pair_match["left"], pair_match["right"], pair_match["vanishing_point"])
        selected_mode = "pair"
        selected_reason = "V-Shape pair terdeteksi"
    elif single_candidates:
        lane_line = max(single_candidates, key=lambda item: item["length"])
        side = "left" if lane_line in left_candidates else "right"
        selected_mask = _build_single_line_mask(image_cv.shape, lane_line, side)
        selected_mode = "single"
        selected_reason = "Satu garis marka dominan terdeteksi"
    else:
        if model_confidence is not None and model_confidence >= 80:
            return True, False, "Valid - model confidence override", line_count, {
                "reason": f"Model confidence {model_confidence:.2f}% melebihi ambang 80%, walau pola V-Shape belum kuat",
                "confidence": "MODEL_OVERRIDE",
                "model_confidence": model_confidence,
                "line_count": line_count,
                "vshape_valid": False,
                "vanishing_point_valid": False,
                "histogram_valid": False,
                "override": True,
            }
        return False, False, "⚠️ Pola lajur jalan tidak ditemukan. Mohon upload foto dashcam yang valid!", line_count, {
            "reason": "Kandidat garis tidak cukup untuk pola jalan yang valid",
            "confidence": "REJECT",
            "line_count": line_count,
            "vshape_valid": False,
            "vanishing_point_valid": False,
            "histogram_valid": False,
        }

    color_valid, color_details = _analyze_color_region(image_cv, gray_img, selected_mask)
    if not color_valid and selected_mode == "single":
        lane_line = pair_match["left"] if pair_match is not None else max(single_candidates, key=lambda item: item["length"])
        strong_single = lane_line["length"] >= max(width, height) * 0.16 and lane_line["angle"] >= 10
        if strong_single:
            color_valid = True
            color_details["reason"] = "Single lane marker cukup kuat, warna di-relax untuk sunset/hujan"
            color_details["histogram_valid"] = True

    if not color_valid:
        if model_confidence is not None and model_confidence >= 80:
            return True, False, "Valid - model confidence override", line_count, {
                "reason": f"Model confidence {model_confidence:.2f}% melebihi ambang 80%, filter warna di-override",
                "confidence": "MODEL_OVERRIDE",
                "model_confidence": model_confidence,
                "line_count": line_count,
                "vshape_valid": selected_mode in {"pair", "single"},
                "vanishing_point_valid": pair_match is not None,
                "histogram_valid": False,
                "override": True,
                "selected_mode": selected_mode,
                "selected_reason": selected_reason,
                "color_details": color_details,
            }
        return False, False, "⚠️ Pola lajur jalan tidak ditemukan. Mohon upload foto dashcam yang valid!", line_count, {
            "reason": color_details.get("reason", "Histogram warna tidak sesuai aspal"),
            "confidence": "REJECT",
            "line_count": line_count,
            "vshape_valid": selected_mode in {"pair", "single"},
            "vanishing_point_valid": pair_match is not None,
            "histogram_valid": False,
            "selected_mode": selected_mode,
            "selected_reason": selected_reason,
            "color_details": color_details,
        }

    is_uncertain = selected_mode == "single"
    return True, is_uncertain, "Valid - road perspective terverifikasi", line_count, {
        "reason": f"{selected_reason} dan histogram aspal cocok",
        "confidence": "CONFIDENT" if not is_uncertain else "UNCERTAIN",
        "model_confidence": model_confidence,
        "line_count": line_count,
        "vshape_valid": selected_mode in {"pair", "single"},
        "vanishing_point_valid": pair_match is not None,
        "histogram_valid": True,
        "selected_mode": selected_mode,
        "selected_reason": selected_reason,
        "pair_score": None if pair_match is None else pair_match["score"],
        "color_details": color_details,
    }
