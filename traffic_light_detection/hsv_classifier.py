import cv2
import numpy as np

def classify_color_hsv(roi_bgr, min_ratio=0.05):
    if roi_bgr is None or roi_bgr.size == 0:
        return 'UNKNOWN', 0.0

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    total_pixels = float(roi_bgr.shape[0] * roi_bgr.shape[1])

    red_lower1 = np.array([0, 70, 70])
    red_upper1 = np.array([10, 255, 255])
    red_lower2 = np.array([170, 70, 70])
    red_upper2 = np.array([179, 255, 255])
    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, red_lower1, red_upper1),
        cv2.inRange(hsv, red_lower2, red_upper2),
    )

    yellow_mask = cv2.inRange(
        hsv, np.array([15, 70, 70]), np.array([35, 255, 255])
    )
    green_mask = cv2.inRange(
        hsv, np.array([40, 70, 70]), np.array([90, 255, 255])
    )

    ratios = {
        'RED': cv2.countNonZero(red_mask) / total_pixels,
        'YELLOW': cv2.countNonZero(yellow_mask) / total_pixels,
        'GREEN': cv2.countNonZero(green_mask) / total_pixels,
    }

    best_color = max(ratios, key=ratios.get)
    best_ratio = ratios[best_color]

    if best_ratio < min_ratio:
        return 'UNKNOWN', best_ratio

    return best_color, best_ratio
