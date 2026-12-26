# Shape Detection System

## Project Overview
This project uses classical Computer Vision to detect and classify basic 2D geometric shapes in images. It uses OpenCV and NumPy contour analysis without machine learning or deep learning.

## Supported Shapes
- Triangles
- Squares
- Rectangles
- Pentagons
- Hexagons
- Circles

## Technologies Used
- Python 3
- OpenCV (`opencv-python` / `cv2`)
- NumPy

## Project Workflow
1. Load the image from disk and validate readability
2. Convert the image to grayscale
3. Apply Gaussian Blur to reduce noise
4. Extract edges using Canny Edge Detection
5. Find external contours and filter small noise by area
6. Approximate contours using `cv2.approxPolyDP()`
7. Classify polygons by vertex count, squares vs. rectangles by aspect ratio, and circles by circularity
8. Draw contour outlines and labels above each shape
9. Save the annotated output image
10. Display the original and processed images in OpenCV windows

## Detection Results

| Shape | Vertices | Area (px) | Circularity |
|---|---:|---:|---:|
| Hexagon | 6 | 23,674 | 0.83 |
| Circle | 8 | 24,375 | 0.90 |
| Pentagon | 5 | 19,621 | 0.79 |
| Rectangle | 4 | 31,689 | 0.72 |
| Triangle | 3 | 17,273 | 0.55 |
| Square | 4 | 29,230 | 0.79 |

## Project Structure

```text
shape-detection-opencv/
│
├── images/
│   └── sample_shapes.jpg
│
├── output/
│   └── .gitkeep
│
├── detector.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Clone or download this repository.
2. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the detector:

   ```bash
   python main.py
   ```

## Algorithm
The project uses a modular OpenCV pipeline (`detector.py`) and CLI entry point (`main.py`) with only `cv2` and `numpy` imported in the application code.

## Sample Input
![Sample Shapes](images/sample_shapes.jpg)

## Conclusion

This project demonstrates an end-to-end classical computer vision workflow for detecting and classifying 2D geometric shapes using OpenCV and NumPy.

The pipeline accurately classified all six supported shapes on the sample test chart while guarding against small noise contours and false-positive circles.

Through this project, I gained practical experience in image preprocessing, contour approximation, geometric feature classification, and structuring clean Python repositories.

## Future Improvements

- Add live webcam / video stream support.
- Support rotated bounding boxes (`cv2.minAreaRect`) for tilted shapes.
- Add automated unit tests with synthetic shapes.
- Export detections to JSON or CSV.

## Author
Amirali Maleknejad