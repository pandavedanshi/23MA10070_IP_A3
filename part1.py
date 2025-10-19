import cv2
import numpy as np

img1 = cv2.imread('input/pic1.jpg',  cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('input/pic2.jpg',  cv2.IMREAD_GRAYSCALE)
img3 = cv2.imread('input/pic3.png',  cv2.IMREAD_GRAYSCALE)

img1 = np.uint8(img1)
img2 = np.uint8(img2)
img3 = np.uint8(img3)

def hist_equalization_scratch(img) :
    hist, _ = np.histogram(img.flatten(), 256, [0,256])
    cdf = hist.cumsum()
    cdf = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
    equalize = np.interp(img.flatten(), np.arange(256), cdf)
    return equalize.reshape(img.shape).astype(np.uint8)

equalized1 = hist_equalization_scratch(img1)
equalized2 = hist_equalization_scratch(img2)
equalized3 = hist_equalization_scratch(img3)

cv2.imwrite('output/equalized/pic1_equalized.jpg', equalized1)
cv2.imwrite('output/equalized/pic2_equalized.jpg', equalized2)
cv2.imwrite('output/equalized/pic3_equalized.jpg', equalized3)

def erosion_scratch(img, kernel_size) :
    pad = kernel_size // 2
    padded = np.pad(img, pad, mode='constant', constant_values=255)
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i,j] = np.min(padded[i:i+kernel_size, j:j+kernel_size])
    return out

def dilation_scratch(img, kernel_size) : 
    pad = kernel_size // 2
    padded = np.pad(img, pad, mode='constant', constant_values=0)
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i,j] = np.max(padded[i:i+kernel_size, j:j+kernel_size])
    return out

erosion1 = erosion_scratch(equalized1, 3)
dilation1 = dilation_scratch(equalized1, 3)
gradient1 = cv2.absdiff(dilation1, erosion1)

erosion2 = erosion_scratch(equalized2, 3)
dilation2 = dilation_scratch(equalized2, 3)
gradient2 = cv2.absdiff(dilation2, erosion2)

erosion3 = erosion_scratch(equalized3, 3)
dilation3 = dilation_scratch(equalized3, 3)
gradient3 = cv2.absdiff(dilation3, erosion3)

cv2.imwrite('output/erosion/pic1_erosion.jpg', erosion1)
cv2.imwrite('output/dilation/pic1_dilation.jpg', dilation1)
cv2.imwrite('output/gradient/pic1_grad.jpg', gradient1)

cv2.imwrite('output/erosion/pic2_erosion.jpg', erosion2)
cv2.imwrite('output/dilation/pic2_dilation.jpg', dilation2)
cv2.imwrite('output/gradient/pic2_grad.jpg', gradient2)

cv2.imwrite('output/erosion/pic3_erosion.jpg', erosion3)
cv2.imwrite('output/dilation/pic3_dilation.jpg', dilation3)
cv2.imwrite('output/gradient/pic3_grad.jpg', gradient3)