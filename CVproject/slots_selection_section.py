import cv2
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "parking_slots.json")
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
CAMERA_BACKENDS = [
    ("DirectShow", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("Default", cv2.CAP_ANY),
]


def open_camera():
    for backend_name, backend in CAMERA_BACKENDS:
        camera = cv2.VideoCapture(CAMERA_INDEX, backend)

        if not camera.isOpened():
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        for _ in range(10):
            ret, frame = camera.read()
            if ret and frame is not None:
                print(f"Webcam started on index {CAMERA_INDEX} using {backend_name}.")
                return camera, frame

        camera.release()

    print(f"Cannot open webcam index {CAMERA_INDEX}. Try CAMERA_INDEX = 0, 1, or 2.")
    return None, None


# Camera source from control panel
cap, frame = open_camera()
if cap is None:
    exit()

image = frame.copy()
clone = image.copy()

parking_slots = []
points = []

# Mouse callback
def mouse_click(event, x, y, flags, param):
    global points, parking_slots, image

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)

        if len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]

            x_min = min(x1, x2)
            y_min = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)

            parking_slots.append({
                "x": x_min,
                "y": y_min,
                "w": w,
                "h": h
            })

            cv2.rectangle(image, (x_min, y_min),
                          (x_min + w, y_min + h),
                          (0, 255, 0), 2)
            print(f"Slot Added: {(x_min, y_min, w, h)}")

            points = []

cv2.namedWindow("Select Parking Slots")
cv2.setMouseCallback("Select Parking Slots", mouse_click)

print("Instructions:")
print("Click 2 points to create rectangle")
print("Press 's' to save slots")
print("Press 'r' to reset")
print("Press 'q' to quit")

while True:
    cv2.imshow("Select Parking Slots", image)
    key = cv2.waitKey(1)

    if key == ord('s'):
        with open(JSON_PATH, "w") as f:
            json.dump(parking_slots, f)
        print(f"Slots saved to {JSON_PATH}")

    elif key == ord('r'):
        image = clone.copy()
        parking_slots = []
        points = []
        print("Reset done.")

    elif key == ord('q'):
        break

cv2.destroyAllWindows()
cap.release()
