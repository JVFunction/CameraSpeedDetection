
import numpy as np
import cv2 as cv
import time

cap = cv.VideoCapture(0, cv.CAP_DSHOW)

image_points = np.array([
    [460, 127],
    [460, 372],
    [75,372],
    [75,127],
    [267, 127],
    [267, 372],
    [460, 249],
    [75, 249]
], dtype=np.float32)

W = 1.1938
H = 0.7715
real_points = np.array([
    [W, H],
    [W, 0],
    [0, 0],
    [0, H],
    [W/2, H],
    [W/2, 0],
    [W, H/2],
    [0, H/2]
], dtype=np.float32)

H, _ = cv.findHomography(image_points, real_points)

prev_real = None
prev_time = None

fps = cap.get(cv.CAP_PROP_FPS)
if fps == 0:
    fps = 30


total_distance = 0
tte = 0
is_moving = False
while True:
    ret, frame = cap.read()

    curr_time = time.time()

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    lower_blue = np.array([100, 80, 50])
    upper_blue = np.array([125, 255, 200])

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
        dt = curr_time - prev_time

        if dt > 0:
            speed_mps = distance / dt

            if speed_mps > 0.05:
                is_moving = True
            else:
                is_moving = False

            if is_moving:
                total_distance += distance
                tte += dt
                print(speed_mps)

            cv.putText(frame, f"Speed: {speed_mps:.2f} m/s", (50,50),
                   cv.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), thickness=2)




    if real_center is not None:
        prev_real = real_center
        prev_time = curr_time
    else:
        prev_real = None
        prev_time = None

    cv.imshow('Tracking', frame)

    if cv.waitKey(1) == ord('q'):
        if tte > 0:
            avg_speed = total_distance / tte
            print(f"Average Speed: {avg_speed:.2f} m/s")
            print(f"Total Distance: {total_distance:.2f} m")
            print(f"Total Moving Time: {tte:.2f} s")
        else:
            print("No Movement Detected")
        break

cap.release()
cv.destroyAllWindows()