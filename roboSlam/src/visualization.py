import cv2

class Viewer:

    def draw(self, frame, kp):

        return cv2.drawKeypoints(
            frame,
            kp,
            None,
            color=(0,0,255),
            flags=0
        )

    def show(self, frame):

        cv2.imshow("Robot SLAM", frame)