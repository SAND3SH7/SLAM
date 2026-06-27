import cv2
import numpy as np
import glob

# Chessboard size (inner corners)
CHECKERBOARD = (9, 6)

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

objpoints = []
imgpoints = []

images = glob.glob("images/*.jpg")

if len(images) == 0:
    print("No calibration images found!")
    exit()

for fname in images:

    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        objpoints.append(objp)

        corners2 = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria
        )

        imgpoints.append(corners2)

        cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)

        cv2.imshow("Corners", img)
        cv2.waitKey(300)

cv2.destroyAllWindows()

ret, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)

print("\nCalibration Successful!\n")

print("Camera Matrix:\n")
print(cameraMatrix)

print("\nDistortion:\n")
print(distCoeffs)

np.savez(
    "camera_params.npz",
    cameraMatrix=cameraMatrix,
    distCoeffs=distCoeffs
)

print("\nSaved camera_params.npz")
