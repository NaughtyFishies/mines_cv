import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage 
from skimage import io, color, filters, util, data, transform, feature

def harris_corner_detector(image, alpha=0.05, threshold=1e-3, window_size=3, sigma=1.0):
    # 1. Compute image derivatives
    Ix = filters.sobel_h(image)
    Iy = filters.sobel_v(image)

    # 2. Compute products of derivatives
    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy

    # 3. Gaussian filter to smooth the squared derivatives
    Sxx = filters.gaussian(Ixx, sigma=sigma)
    Syy = filters.gaussian(Iyy, sigma=sigma)
    Sxy = filters.gaussian(Ixy, sigma=sigma)

    # 4. Compute cornerness 
    detM =  (Sxx * Syy) - (Sxy * Sxy)
    traceM = Sxx + Syy
    C = detM - (alpha * (traceM * traceM))

    # 5. Threshold C to remove weak corners
    C_thresh = (C > threshold * C.max()) * C

    # 6. Non-maximum suppression
    win_half_size = int(window_size // 2)
    corners = []
    for y in range(win_half_size, C.shape[0]-win_half_size):
        for x in range(win_half_size, C.shape[1]-win_half_size):
            if C_thresh[y, x] == np.max(C_thresh[y-win_half_size : y+win_half_size+1,  x-win_half_size : x+win_half_size+1]):
                if C_thresh[y, x] > 0:
                    corners.append((y, x))

    return corners, C

# load input image
img = util.img_as_float32( color.rgb2gray( io.imread('headshot.jpg') ) )
# img = transform.rescale(img, 1/3)
plt.imshow(img, cmap='gray')

# Harris corner detection
threshold=5e-2
alpha=0.05
window_size=3
sigma=2.0
corners, C = harris_corner_detector(img, alpha, threshold, window_size, sigma)

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(8,4))
ax[0].imshow(C, cmap='bwr')
ax[0].set_title("Cornerness")
ax[1].imshow(img, cmap='gray')
y, x = zip(*corners)
ax[1].scatter(x, y, c='r', s=2)
ax[1].set_title("Harris Corner Detection")

plt.figure(figsize=(6, 6))
plt.imshow(img, cmap='gray')
plt.scatter(x, y, c='r', s=8)
plt.axis('off')

# --- Save the overlay ---
plt.savefig("deliverables/cornersOverlayed.png", bbox_inches='tight', pad_inches=0, dpi=300)

plt.imsave("deliverables/grayHeadshot.jpg", img, cmap='gray')
plt.imsave("deliverables/cornerness.jpg", C)

plt.show()