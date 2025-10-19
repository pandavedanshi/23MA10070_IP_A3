# assignment3_groupC_alt.py
# Alternate structured version for Group C
# Implements Part I (scratch) and Part II (texture segmentation)
# using OpenCV where allowed.

import os
import cv2
import numpy as np

# ------------------------------------------
# PART I : Basic morphological processing
# ------------------------------------------

def manual_hist_eq(gray):
    """Perform histogram equalization without cv2.equalizeHist."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_scaled = (cdf_masked - cdf_masked.min()) * 255 / (cdf_masked.max() - cdf_masked.min())
    cdf_filled = np.ma.filled(cdf_scaled, 0).astype('uint8')
    return cdf_filled[gray]

def apply_erosion(image, size):
    """Compute erosion using numpy (min filter)."""
    pad = size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad)), constant_values=255)
    h, w = image.shape
    eroded = np.empty_like(image)
    for r in range(h):
        for c in range(w):
            eroded[r, c] = np.min(padded[r:r+size, c:c+size])
    return eroded

def apply_dilation(image, size):
    """Compute dilation using numpy (max filter)."""
    pad = size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad)), constant_values=0)
    h, w = image.shape
    dilated = np.empty_like(image)
    for r in range(h):
        for c in range(w):
            dilated[r, c] = np.max(padded[r:r+size, c:c+size])
    return dilated

def morph_gradient(image, size):
    """Morphological gradient = dilation - erosion."""
    d = apply_dilation(image, size)
    e = apply_erosion(image, size)
    return cv2.subtract(d, e)

# ------------------------------------------
# PART II : Group C - Textural Segmentation
# ------------------------------------------

def texture_segmentation(base_img, out_dir, prefix):
    """Perform textural segmentation using morphological features."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # Derive morphological feature maps
    grad_img = base_img
    top_img = cv2.morphologyEx(grad_img, cv2.MORPH_TOPHAT, kernel)
    black_img = cv2.morphologyEx(grad_img, cv2.MORPH_BLACKHAT, kernel)

    cv2.imwrite(f"{out_dir}/{prefix}_tophat.jpg", top_img)
    cv2.imwrite(f"{out_dir}/{prefix}_bottomhat.jpg", black_img)

    # Prepare features for clustering
    f1 = grad_img.flatten()
    f2 = top_img.flatten()
    f3 = black_img.flatten()
    features = np.vstack((f1, f2, f3)).T.astype(np.float32)

    # Apply k-means (3 clusters)
    K = 3
    term_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 120, 0.1)
    _, labels, centers = cv2.kmeans(features, K, None, term_criteria, 12, cv2.KMEANS_PP_CENTERS)
    seg = labels.reshape(base_img.shape)

    seg_img = np.uint8(255 * seg / seg.max())
    cv2.imwrite(f"{out_dir}/{prefix}_segmentation.jpg", seg_img)

    # Outline boundaries of segmented regions
    edge = cv2.morphologyEx(seg_img, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    cv2.imwrite(f"{out_dir}/{prefix}_boundary.jpg", edge)

    print(f"[Group C] Textural segmentation completed for {prefix}")

# ------------------------------------------
# Master function per image
# ------------------------------------------

def handle_image(img_path, save_dir):
    fname = os.path.splitext(os.path.basename(img_path))[0]
    os.makedirs(save_dir, exist_ok=True)

    # Step 1: read and prepare grayscale
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    gray = np.uint8(gray)
    cv2.imwrite(f"{save_dir}/{fname}_uint8.jpg", gray)

    # Step 2: histogram equalization (scratch)
    eq_img = manual_hist_eq(gray)
    cv2.imwrite(f"{save_dir}/{fname}_equalized.jpg", eq_img)

    # Step 3: morphological ops (scratch)
    k = 3
    er = apply_erosion(eq_img, k)
    di = apply_dilation(eq_img, k)
    grad = morph_gradient(eq_img, k)

    cv2.imwrite(f"{save_dir}/{fname}_erosion.jpg", er)
    cv2.imwrite(f"{save_dir}/{fname}_dilation.jpg", di)
    cv2.imwrite(f"{save_dir}/{fname}_gradient.jpg", grad)

    print(f"[Part I] Morphological processing finished for {fname}")

    # Step 4: proceed to texture segmentation
    texture_segmentation(grad, save_dir, fname)

# ------------------------------------------
# Main script entry
# ------------------------------------------

def main():
    input_path = "input"
    output_path = "output_alt"
    os.makedirs(output_path, exist_ok=True)

    images = [f for f in os.listdir(input_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not images:
        print("⚠ No image files found in 'input' directory.")
        return

    for imfile in images:
        print(f"--> Processing {imfile}")
        fullpath = os.path.join(input_path, imfile)
        handle_image(fullpath, output_path)

    print("✅ All processing done. Results in 'output_alt/' folder.")

if __name__ == "__main__":
    main()