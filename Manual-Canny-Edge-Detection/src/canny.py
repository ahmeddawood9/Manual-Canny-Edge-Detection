import cv2
import numpy as np

# -----------------------------
# Helper functions
# -----------------------------
# Normalize image to 0-255 for display
def to_display(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Resize image keeping aspect ratio
def resize_img(img, width=600):
    h, w = img.shape
    scale = width / w
    return cv2.resize(img, (width, int(h*scale)))

# Non-Maximum Suppression
def non_max_suppression(mag, angle):
    h, w = mag.shape
    result = np.zeros((h, w), dtype=np.float32)
    angle = angle * 180 / np.pi
    angle[angle < 0] += 180
    for i in range(1, h-1):
        for j in range(1, w-1):
            q = r = 0
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = mag[i, j+1]; r = mag[i, j-1]
            elif (22.5 <= angle[i,j] < 67.5):
                q = mag[i+1, j-1]; r = mag[i-1, j+1]
            elif (67.5 <= angle[i,j] < 112.5):
                q = mag[i+1, j]; r = mag[i-1, j]
            elif (112.5 <= angle[i,j] < 157.5):
                q = mag[i-1, j-1]; r = mag[i+1, j+1]

            if mag[i,j] >= q and mag[i,j] >= r:
                result[i,j] = mag[i,j]
            else:
                result[i,j] = 0
    return result

# Hysteresis Thresholding
def hysteresis_thresholding(img, low, high):
    H, W = img.shape
    res = np.zeros((H, W), dtype=np.uint8)
    strong = 255
    weak = 75

    strong_i, strong_j = np.where(img >= high)
    weak_i, weak_j = np.where((img >= low) & (img < high))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    # Keep weak pixel only if connected to strong pixel
    for i in range(1, H-1):
        for j in range(1, W-1):
            if res[i,j] == weak:
                if 255 in res[i-1:i+2, j-1:j+2]:
                    res[i,j] = strong
                else:
                    res[i,j] = 0
    return res

# -----------------------------
# Main Pipeline
# -----------------------------
# 1. Load image
img = cv2.imread("dog.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32)

# 2. Gaussian blur - INCREASED KERNEL to kill sand texture
# Changed from (5,5) to (9,9)
blur = cv2.GaussianBlur(img, (9,9), 2.0)

# 3. Sobel gradients
Gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
Gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

# 4. Magnitude and angle for NMS
magnitude = np.sqrt(Gx**2 + Gy**2)
angle = np.arctan2(Gy, Gx)

# 5. Non-Maximum Suppression
nms_result = non_max_suppression(magnitude, angle)

# 6. Hysteresis Thresholding - ADJUSTED for "Only Dog"
# Lowered high threshold so we don't lose the dog, but the blur protects us from sand.
T_high = 70
T_low  = 25
edges = hysteresis_thresholding(to_display(nms_result), T_low, T_high)

# -----------------------------
# Display Logic
# -----------------------------
img_disp = resize_img(to_display(img))
blur_disp = resize_img(to_display(blur))
Gx_disp = resize_img(to_display(np.abs(Gx)))
Gy_disp = resize_img(to_display(np.abs(Gy)))
nms_disp = resize_img(to_display(nms_result))
edges_disp = resize_img(edges)

# Create Grid
top_row = np.hstack((img_disp, blur_disp))
bottom_row = np.hstack((Gx_disp, Gy_disp, nms_disp, edges_disp))
top_w = top_row.shape[1]
bottom_h, bottom_w = bottom_row.shape
bottom_row = cv2.resize(bottom_row, (top_w, bottom_h))
grid = np.vstack((top_row, bottom_row))

cv2.imshow("Result", grid)
cv2.waitKey(0)
cv2.destroyAllWindows()
