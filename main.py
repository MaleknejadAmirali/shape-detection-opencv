"""CLI entry point for the OpenCV Shape Detection System."""

import cv2
import numpy as np

from detector import DEFAULT_CONFIG, detect_shapes


def load_image(image_path):
    """Load an image from disk and validate readability."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to load image (missing, unsupported, or corrupted): " + image_path)
    return image


def main(
    input_path="images/sample_shapes.jpg",
    output_path="output/detected_shapes.png",
    min_area=500.0,
    display=True,
):
    """Run shape detection workflow."""
    try:
        original = load_image(input_path)
    except ValueError as exc:
        print("Error:", exc)
        return 1

    config = dict(DEFAULT_CONFIG)
    config["min_contour_area"] = float(min_area)

    annotated, detections = detect_shapes(original, config)

    if not cv2.imwrite(output_path, annotated):
        print("Warning: Failed to save output image to", output_path)

    print("Detected", len(detections), "shape(s) in", input_path)
    for idx, shape in enumerate(detections, start=1):
        x, y, w, h = shape["bounding_box"]
        print(
            " ",
            idx,
            shape["name"],
            "| vertices=",
            shape["vertices"],
            "| area=",
            int(round(shape["area"])),
            "| circularity=",
            round(shape["circularity"], 2),
            "| bbox=",
            (x, y, w, h),
        )

    if display:
        cv2.imshow("Original Image", original)
        cv2.imshow("Detected Shapes", annotated)
        print("Press any key in an OpenCV window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
