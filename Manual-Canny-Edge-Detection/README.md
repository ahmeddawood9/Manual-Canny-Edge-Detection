Manual Canny Edge Detection (Python)
================================

A from-scratch implementation of the Canny Edge Detection algorithm using Python, NumPy, and OpenCV — without using cv2.Canny().

This project focuses on understanding the classical Canny pipeline step by step, rather than achieving perfect object isolation. The behavior observed in the results reflects realistic limitations of gradient-based edge detection.

--------------------------------------------------
WHAT THIS PROJECT DOES
--------------------------------------------------

- Implements the full Canny edge detection pipeline manually
- Visualizes intermediate stages (blur, gradients, NMS, final edges)
- Demonstrates how classical edge detection behaves on real-world images

--------------------------------------------------
CANNY PIPELINE IMPLEMENTED
--------------------------------------------------

1. Grayscale image input
2. Gaussian smoothing (noise and texture reduction)
3. Sobel gradient computation (Gx, Gy)
4. Gradient magnitude and direction
5. Non-maximum suppression
6. Double thresholding
7. Hysteresis edge tracking

Each stage is explicitly coded to highlight its role in edge formation.

--------------------------------------------------
RESULTS AND REALISTIC OBSERVATIONS
--------------------------------------------------

- Primary object edges (dog) are clearly visible
- Background textures such as sand and grass also produce edges
- This is expected behavior for classical Canny

Canny edge detection responds to intensity gradients, not semantic objects.
Therefore, pixels from textured backgrounds naturally appear as edges.

This project intentionally preserves these effects to demonstrate the true
limitations of classical edge detection algorithms.

--------------------------------------------------
LIMITATIONS
--------------------------------------------------

- No semantic understanding (not segmentation)
- Texture-heavy regions dominate in some areas
- Threshold values are manually tuned per image
- No adaptive or multi-scale thresholding

These limitations are inherent to the algorithm and not implementation errors.

--------------------------------------------------
PROJECT STRUCTURE
--------------------------------------------------

Manual-Canny-Edge-Detection/
│
├── src/
│   └── canny.py        (manual Canny implementation)
│
├── images/
│   └── p1.jpg          (input image)
│
├── results/
│   └── canny_output.png
│
└── README.txt

--------------------------------------------------
TECH STACK
--------------------------------------------------

- Python
- NumPy
- OpenCV (used only for basic operations such as Gaussian blur and Sobel filters)

--------------------------------------------------
WHY THIS PROJECT MATTERS
--------------------------------------------------

This project helped build a strong foundation in:

- Understanding gradient-based edge detection
- Analyzing the impact of noise and texture
- Learning why classical methods struggle in complex scenes

It serves as a base for advanced computer vision techniques such as:
- Harris Corner Detection
- SIFT
- CNN-based edge detection

