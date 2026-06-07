import numpy as np
import cv2 as cv

cap = cv.VideoCapture(0, cv.CAP_DSHOW)

image_points = np.array([
    [484, 111],
    [497, 369],
    [91,380],
    [91,122]
], dtype=np.float32)

real_points = np.array([
    [1.684, 0.762],
    [1.684, 0],
    [0, 0],
    [0, 0.762]
], dtype=np.float32)

H, _ = cv.findHomography(image_points, real_points)

prev_real = None

fps = cap.get(cv.CAP_PROP_FPS)
if fps == 0:
    fps = 30

while True:
    ret, frame = cap.read()

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])

    mask = cv.inRange(hsv, lower_blue, upper_blue)

    contours, _ = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    center = None
    real_center = None

    if len(contours) > 0:
        largest = max(contours, key=cv.contourArea)

        if cv.contourArea(largest) > 500:
            x, y, w, h = cv.boundingRect(largest)
            center = (x + w // 2, y + h // 2)

            cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), thickness=2)
            cv.circle(frame, center, 5, (0, 0, 255), -1)

    if center is not None:
        pt = np.array([[center]], dtype=np.float32)
        transformed = cv.perspectiveTransform(pt, H)
        real_center = transformed[0][0]

    if real_center is not None and prev_real is not None:
        dx = real_center[0] - prev_real[0]
        dy = real_center[1] - prev_real[1]

        distance = (dx**2 + dy**2) ** 0.5
        speed_mps = distance * fps

        cv.putText(frame, f"Speed: {speed_mps:.2f} m/s", (50,50),
                   cv.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), thickness=2)

    if real_center is not None:
        prev_real = real_center

    cv.imshow('Tracking', frame)

    if cv.waitKey(1) == ord('q'):
        break

cap.release()
cv.destroyAllWindows()