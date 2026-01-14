import cv2 as cv
import numpy as np

IMAGE_PATH = "singlemarkersoriginal.jpg"
CALIB_PATH = "MultiMatrix.npz"
MARKER_SIZE = 0.05

calib_data = np.load(CALIB_PATH)
cam_mat = calib_data["camMatrix"]
dist_coef = calib_data["distCoef"]

img = cv.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

aruco = cv.aruco
marker_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_1000)

params = aruco.DetectorParameters()
detector = aruco.ArucoDetector(marker_dict, params)

marker_corners, marker_IDs, rejected = detector.detectMarkers(gray)

if marker_IDs is not None and len(marker_IDs) > 0:
    marker_IDs = marker_IDs.flatten()
    aruco.drawDetectedMarkers(img, marker_corners, marker_IDs)

    rVec, tVec, _ = aruco.estimatePoseSingleMarkers(marker_corners, MARKER_SIZE, cam_mat, dist_coef)

    for idx, (corners, id_val) in enumerate(zip(marker_corners, marker_IDs)):
        corners = corners.reshape(4, 2).astype(int)
        top_left = corners[0]

        distance = np.linalg.norm(tVec[idx][0])

        cv.drawFrameAxes(img, cam_mat, dist_coef, rVec[idx], tVec[idx], 0.03)  

        cv.putText(img, f"ID: {id_val}", (top_left[0], top_left[1]-10),
                   cv.FONT_HERSHEY_PLAIN, 1.3, (0,0,255), 2)

        cv.putText(img, f"Dist: {distance:.2f} m", (top_left[0], top_left[1]-30),
                   cv.FONT_HERSHEY_PLAIN, 1.3, (0,0,255), 2)

else:
    print("No markers detected.")

cv.imshow("Detected ArUco with Distance", img)
cv.waitKey(0)
cv.destroyAllWindows()