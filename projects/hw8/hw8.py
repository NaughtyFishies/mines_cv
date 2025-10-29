import numpy as np
import cv2 as cv
import glob
import yaml

import matplotlib.pyplot as plt

criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# define checkerboard dimensions
CHECKERBOARD = (7, 7)  # number of inner corners per row and column;  ADJUST based on checkerboard's number of INNER squares
square_size = 25.0  # mm per square; CHANGE to your square side length

objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1],3), np.float32)
objp[:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1,2) * square_size

objpoints = []
imgpoints = []

images = glob.glob(r'calibration/PXL*.jpg')

counter = 0
for fname in images:  
    img = cv.imread(fname)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    ret, corners = cv.findChessboardCorners(gray, (CHECKERBOARD[0],CHECKERBOARD[1]), None)

    if ret == True:
        objpoints.append(objp)  

        corners2 = cv.cornerSubPix(gray,corners,(11,11),(-1,-1),criteria)
        imgpoints.append(corners2)

        counter += 1
        img = cv.drawChessboardCorners(img, (CHECKERBOARD[0],CHECKERBOARD[1]), corners2, ret)
        
        # cv.imshow('img', img)
        # cv.waitKey(1000)
        plt.imsave(f"deliverables/{fname}", cv.cvtColor(img, cv.COLOR_BGR2RGB), cmap="gray")


print("Number of images used for calibration: ", counter)

cv.destroyAllWindows()

# calibration
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

print(mtx)
print(dist)

# transform the matrix and distortion coefficients to writable lists
data = {'camera_matrix': np.asarray(mtx).tolist(),
        'dist_coeff': np.asarray(dist).tolist()}

# save it to a yaml file
with open("calibration_matrix.yaml", "w") as f:
    yaml.dump(data, f)