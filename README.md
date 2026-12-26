# Shape Detection System (Python + OpenCV)

A clean, modular computer vision application that detects and classifies basic 2D geometric shapes (**Triangles, Squares, Rectangles, Pentagons, Hexagons, and Circles**) using classical OpenCV and NumPy techniques—with **no machine learning or deep learning**.

## Features
- Loads local images with graceful error handling for missing or corrupted files.
- Preprocesses frames using grayscale conversion, Gaussian blur, and Canny edge detection.
- Extracts external contours and filters noise using a configurable minimum-area threshold.
- Classifies polygons via `cv2.approxPolyDP`, separates squares from rectangles using bounding-box aspect ratio, and validates circles using circularity + vertex count.
- Renders contour outlines and high-contrast labels above each shape, displays side-by-side OpenCV windows, and saves the annotated result.
- Uses only `cv2` and `numpy` as third-party imports in the core code.

## Technologies Used
- **Python 3**
- **OpenCV (`opencv-python`)**
- **NumPy**

## Project Structure
```text
shape-detection-opencv/
├── main.py
├── detector.py
├── requirements.txt
├── README.md
├── .gitignore
├── images/
│   └── sample_shapes.jpg
└── output/
    └── .gitkeep
```

## Installation
```bash
git clone https://github.com/<your-username>/shape-detection-opencv.git
cd shape-detection-opencv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run
```bash
# Default run (requires images/sample_shapes.jpg and output/ directory)
python main.py
```

Or import and call `main()` directly from Python:
```python
from main import main

main(
    input_path="images/sample_shapes.jpg",
    output_path="output/detected_shapes.png",
    min_area=500.0,
    display=False,
)
```

## Detection Algorithm
1. **Grayscale & Blur**: Converts BGR to grayscale and applies `cv2.GaussianBlur` to suppress noise.
2. **Edge Detection**: Runs `cv2.Canny` to highlight boundaries.
3. **Contour Extraction**: Uses `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` and drops contours below `min_contour_area`.
4. **Polygon Approximation**: Computes `epsilon = epsilon_factor * perimeter` and calls `cv2.approxPolyDP`.
5. **Geometric Classification**:
   - `3` vertices -> **Triangle**
   - `4` vertices -> **Square** if `|width/height - 1| <= square_aspect_tolerance`, else **Rectangle**
   - `5` vertices -> **Pentagon**
   - `6` vertices -> **Hexagon**
   - `>= 8` vertices and `circularity >= 0.78` (`4 * pi * area / perimeter^2`) -> **Circle**

## Example Input & Output
- Input: `images/sample_shapes.jpg`
- Output: `output/detected_shapes.png`

| Original Input | Detected Output |
| --- | --- |
| ![Input Shapes](images/sample_shapes.jpg) | ![Detected Shapes](output/detected_shapes.png) |

## Future Improvements
- Add live webcam / video stream mode.
- Support rotated bounding boxes (`cv2.minAreaRect`) for tilted rectangles and squares.
- Add unit tests with synthetic shapes to verify classification accuracy across rotations and scales.
- Export structured detections (JSON/CSV) alongside the annotated image.
