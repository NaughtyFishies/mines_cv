import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, feature, transform, draw, registration
from skimage.transform import probabilistic_hough_line
from skimage.feature import match_descriptors, plot_matches, SIFT

def detect_hough_lines(gray_img):
    edges = feature.canny(gray_img, sigma=2, low_threshold=0.1, high_threshold=0.2)
    lines = transform.probabilistic_hough_line(edges,threshold=2, line_length=20, line_gap=2)

    img_lines = np.zeros_like(gray_img)
    for line in lines:
        p0, p1 = line
        rr, cc = draw.line(p0[1], p0[0], p1[1], p1[0])
        img_lines[rr,cc] = 1
        

    plt.figure(figsize=(6,6))
    plt.imshow(img_lines, cmap='gray')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"deliverables/hough_lines.png")
    plt.close()

def rotate_img(gray_img, rotation):
    tform = transform.AffineTransform(scale=(1,1), rotation=rotation, translation=(70, -50))
    return transform.warp(gray_img, tform)

def generate_and_match_SIFT(img1, img2):
    descriptor_extractor = SIFT()
    descriptor_extractor.detect_and_extract(img1)
    keypoints1 = descriptor_extractor.keypoints
    descriptors1 = descriptor_extractor.descriptors

    descriptor_extractor.detect_and_extract(img2)
    keypoints2 = descriptor_extractor.keypoints
    descriptors2 = descriptor_extractor.descriptors

    matches = match_descriptors(descriptors1, descriptors2, max_ratio=0.7, cross_check=True)
    plt.figure(figsize=(6,6))
    plt.imshow(img1, cmap='gray')
    plt.scatter(keypoints1[:, 1], keypoints1[:, 0], c='r', s=5)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"deliverables/keypoints1.png")
    plt.close()

    plt.figure(figsize=(6,6))
    plt.imshow(img2, cmap='gray')
    plt.scatter(keypoints2[:, 1], keypoints2[:, 0], c='r', s=5)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"deliverables/keypoints2.png")
    plt.close()

    plt.figure(figsize=(12,6))
    plt.gray()
    fig, ax = plt.subplots(figsize=(12,6))
    plot_matches(ax, img1, img2, keypoints1, keypoints2, matches[::20], only_matches=True)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"deliverables/matches.png")
    plt.close()

def calculate_optical_flow(img1, img2):
    v,u = registration.optical_flow_ilk(img1, img2)
    norm = np.sqrt(u**2 + v**2)
    nvec = 20
    nl, nc = img1.shape
    step = max(nl // nvec, nc // nvec)
    y, x = np.mgrid[0:nl:step, 0:nc:step]
    u_ = u[0::step, 0::step]
    v_ = v[0::step, 0::step]

    plt.figure(figsize=(6,6))
    plt.imshow(norm, cmap="Oranges")
    plt.quiver(x, y, u_, v_, color='r', units='dots', angles='xy', scale_units='xy', lw=3)
    plt.axis('off')
    plt.savefig(f"deliverables/optical_flow.png")
    plt.close()

def main():
    image = io.imread('headshot.jpg')
    gray = color.rgb2gray(image)
    plt.imsave("deliverables/gray_headshot.png", gray, cmap="gray")
    detect_hough_lines(gray)
    rotated = rotate_img(gray, 0.5)
    plt.imsave("deliverables/rotated_headshot.png", rotated, cmap="gray")
    generate_and_match_SIFT(gray, rotated)
    calculate_optical_flow(gray, rotated)

    

if __name__ == "__main__":
    main()