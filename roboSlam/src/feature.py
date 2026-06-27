import cv2
from config import ORB_FEATURES


class FeatureExtractor:

    def __init__(self):

        self.orb = cv2.ORB_create(
            nfeatures=ORB_FEATURES
        )

    def detect(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        kp, des = self.orb.detectAndCompute(gray, None)

        return gray, kp, des
