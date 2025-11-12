import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img1 = cv.cvtColor(cv.imread('images/image1.jpg'), cv.COLOR_BGR2RGB)
img2 = cv.cvtColor(cv.imread('images/image2.jpg'), cv.COLOR_BGR2RGB)
img3 = cv.cvtColor(cv.imread('images/image3.jpg'), cv.COLOR_BGR2RGB)

sift = cv.SIFT_create()

kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)
kp3, des3 = sift.detectAndCompute(img2, None)

FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
matcher = cv.FlannBasedMatcher(index_params, search_params)
matches1 = matcher.knnMatch(des1, des2, k=2)
matches2 = matcher.knnMatch(des2, des3, k=2)

# Lowe's ratio test
good_matches1 = []
for m_n in matches1:
    m, n = m_n
    if m.distance < 0.75 * n.distance:
        good_matches1.append(m)

good_matches2 = []
for m_n in matches2:
    m, n = m_n
    if m.distance < 0.75 * n.distance:
        good_matches2.append(m)

print(f"Found {len(good_matches1)} good matches between image 1 and image 2.")
print(f"Found {len(good_matches2)} good matches between image 2 and image 3.")
 
src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches1]).reshape(-1,1,2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches1]).reshape(-1,1,2)
H1, mask1 = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
matches_mask1 = mask1.ravel().tolist()
print(f"H1:\n{H1}")

src_pts = np.float32([kp2[m.queryIdx].pt for m in good_matches2]).reshape(-1,1,2)
dst_pts = np.float32([kp3[m.trainIdx].pt for m in good_matches2]).reshape(-1,1,2)
H2, mask2 = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
matches_mask2 = mask2.ravel().tolist()
print(f"H2:\n{H2}")

draw_params = dict(matchColor=(0,255,0), singlePointColor=None, matchesMask=matches_mask1, flags=2)
matched_img1 = cv.drawMatches(img1, kp1, img2, kp2, good_matches1, None, **draw_params)

plt.figure(figsize=(15, 7))
plt.imshow(matched_img1)
plt.axis('off')
plt.tight_layout()
plt.savefig("deliverables/matched_img1.png")
plt.close()

draw_params = dict(matchColor=(0,255,0), singlePointColor=None, matchesMask=matches_mask2, flags=2)
matched_img2 = cv.drawMatches(img2, kp2, img3, kp3, good_matches2, None, **draw_params)

plt.figure(figsize=(15, 7))
plt.imshow(matched_img2)
plt.axis('off')
plt.tight_layout()
plt.savefig("deliverables/matched_img2.png")
plt.close()

h1, w1 = img1.shape[:2]
h2, w2 = img2.shape[:2]
h3, w3 = img3.shape[:2]

corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
corners3 = np.float32([[0, 0], [0, h3], [w3, h3], [w3, 0]]).reshape(-1, 1, 2)

corners1_warped = cv.perspectiveTransform(corners1, H1)

H2_inv = np.linalg.inv(H2)
corners3_warped = cv.perspectiveTransform(corners3, H2_inv)

all_corners = np.concatenate((corners1_warped, corners2, corners3_warped), axis=0)

[x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
[x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

translation = np.array([[1, 0, -x_min],
                        [0, 1, -y_min],
                        [0, 0, 1]], dtype=np.float64)

output_width = x_max - x_min
output_height = y_max - y_min

warped_img1 = cv.warpPerspective(img1, translation.dot(H1), (output_width, output_height))
warped_img2 = cv.warpPerspective(img2, translation, (output_width, output_height))
warped_img3 = cv.warpPerspective(img3, translation.dot(H2_inv), (output_width, output_height))

mask1 = (warped_img1.sum(axis=2) > 0).astype(np.uint8)
mask2 = (warped_img2.sum(axis=2) > 0).astype(np.uint8)
mask3 = (warped_img3.sum(axis=2) > 0).astype(np.uint8)

panorama = np.zeros((output_height, output_width, 3), dtype=np.float32)
weights = np.zeros((output_height, output_width), dtype=np.float32)

panorama += warped_img1.astype(np.float32) * mask1[:, :, np.newaxis]
weights += mask1

panorama += warped_img2.astype(np.float32) * mask2[:, :, np.newaxis]
weights += mask2

panorama += warped_img3.astype(np.float32) * mask3[:, :, np.newaxis]
weights += mask3

weights[weights == 0] = 1

panorama = (panorama / weights[:, :, np.newaxis]).astype(np.uint8)

plt.figure(figsize=(20, 10))
plt.imshow(panorama)
plt.axis('off')
plt.tight_layout()
plt.savefig("deliverables/panorama.png", dpi=150, bbox_inches='tight')
plt.close()