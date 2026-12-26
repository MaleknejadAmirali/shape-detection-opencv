"""Core computer vision pipeline for detecting and classifying 2D shapes."""

import cv2
import numpy as np


DEFAULT_CONFIG = {
    "blur_kernel_size": (5, 5),
    "blur_sigma": 1.0,
    "canny_low_threshold": 50,
    "canny_high_threshold": 150,
    "min_contour_area": 500.0,
    "epsilon_factor": 0.02,
    "square_aspect_tolerance": 0.08,
    "min_circle_circularity": 0.78,
    "min_circle_vertices": 8,
    "contour_color": (0, 200, 0),
    "contour_thickness": 2,
    "label_color": (20, 20, 20),
    "label_bg_color": (245, 245, 245),
}


def preprocess_image(image, config=DEFAULT_CONFIG):
    """Convert BGR image to grayscale, blur noise, and extract Canny edges."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(
        gray,
        config["blur_kernel_size"],
        config["blur_sigma"],
    )
    return cv2.Canny(
        blurred,
        config["canny_low_threshold"],
        config["canny_high_threshold"],
    )


def compute_circularity(area, perimeter):
    """Compute circularity (4 * pi * area / perimeter^2); 1.0 is an ideal circle."""
    if perimeter <= 0.0:
        return 0.0
    return (4.0 * np.pi * area) / (perimeter * perimeter)


def classify_contour(contour, config=DEFAULT_CONFIG):
    """Classify a contour into Triangle, Square, Rectangle, Pentagon, Hexagon, or Circle."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    circularity = compute_circularity(area, perimeter)

    # Approximate contour to reduce minor edge jitter into dominant corners.
    epsilon = config["epsilon_factor"] * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, closed=True)
    vertex_count = len(approx)

    if vertex_count == 3:
        shape_name = "Triangle"
    elif vertex_count == 4:
        _, _, width, height = cv2.boundingRect(approx)
        aspect_ratio = width / float(height) if height > 0 else 0.0
        if abs(aspect_ratio - 1.0) <= config["square_aspect_tolerance"]:
            shape_name = "Square"
        else:
            shape_name = "Rectangle"
    elif vertex_count == 5:
        shape_name = "Pentagon"
    elif vertex_count == 6:
        shape_name = "Hexagon"
    elif (
        vertex_count >= config["min_circle_vertices"]
        and circularity >= config["min_circle_circularity"]
    ):
        # Guard against jagged/star contours that also have many vertices.
        shape_name = "Circle"
    else:
        shape_name = "Polygon (" + str(vertex_count) + "v)"

    return shape_name, vertex_count, area, circularity


def draw_shape_annotation(canvas, contour, label, bbox, config=DEFAULT_CONFIG):
    """Draw contour outline and a readable label badge above the detected shape."""
    x, y, _, _ = bbox
    cv2.drawContours(
        canvas,
        [contour],
        -1,
        config["contour_color"],
        config["contour_thickness"],
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    top_left_x = max(x, 0)
    top_left_y = max(y - text_h - baseline - 8, 0)
    bottom_right_x = min(top_left_x + text_w + 10, canvas.shape[1] - 1)
    bottom_right_y = min(top_left_y + text_h + baseline + 6, canvas.shape[0] - 1)

    cv2.rectangle(
        canvas,
        (top_left_x, top_left_y),
        (bottom_right_x, bottom_right_y),
        config["label_bg_color"],
        -1,
    )
    cv2.putText(
        canvas,
        label,
        (top_left_x + 5, bottom_right_y - baseline - 2),
        font,
        font_scale,
        config["label_color"],
        thickness,
        cv2.LINE_AA,
    )


def detect_shapes(image, config=DEFAULT_CONFIG):
    """Run full detection pipeline and return an annotated copy plus shape records."""
    edges = preprocess_image(image, config)

    # RETR_EXTERNAL focuses on outer silhouettes to avoid duplicate inner labels.
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    annotated = image.copy()
    detections = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < config["min_contour_area"]:
            continue

        shape_name, vertex_count, area, circularity = classify_contour(contour, config)
        bbox = cv2.boundingRect(contour)

        detections.append(
            {
                "name": shape_name,
                "vertices": vertex_count,
                "area": area,
                "circularity": circularity,
                "bounding_box": bbox,
                "contour": contour,
            }
        )

        draw_shape_annotation(annotated, contour, shape_name, bbox, config)

    return annotated, detections
