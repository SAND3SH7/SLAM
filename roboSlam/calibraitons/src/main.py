import cv2

from camera import Camera
from roboSlam.src.feature import FeatureExtractor
from roboSlam.src.matcher import FeatureMatcher
from roboSlam.src.visualization import Viewer

camera = Camera()

extractor = FeatureExtractor()

matcher = FeatureMatcher()

viewer = Viewer()

prev_des = None
prev_kp = None

print("Robot SLAM Started")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray, kp, des = extractor.detect(frame)

    image = viewer.draw(frame, kp)

    if prev_des is not None and des is not None:

        matches = matcher.match(prev_des, des)

        for m in matches:

            p1 = prev_kp[m.queryIdx].pt
            p2 = kp[m.trainIdx].pt

            cv2.line(
                image,
                (int(p1[0]), int(p1[1])),
                (int(p2[0]), int(p2[1])),
                (0,255,0),
                1
            )

    viewer.show(image)

    prev_des = des
    prev_kp = kp

    if cv2.waitKey(1) == ord('q'):
        break

camera.release()

cv2.destroyAllWindows()