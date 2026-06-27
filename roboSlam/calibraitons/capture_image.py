import cv2
import os

cap = cv2.VideoCapture(0)

os.makedirs("images", exist_ok=True)

count = 0

print("Press SPACE to save an image")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Calibration", frame)

    key = cv2.waitKey(1)

    if key == ord(' '):
        filename = f"images/img_{count:02d}.jpg"
        cv2.imwrite(filename, frame)
        print("Saved:", filename)
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()