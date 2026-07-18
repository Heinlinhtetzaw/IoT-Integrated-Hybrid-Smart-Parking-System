import cv2
import json
import os
import sys

# Video path fromm control panel
if len(sys.argv) < 2:
    print("Please provide video path.")
    exit()
VIDEO_PATH = sys.argv[1]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "parking_slots.json")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Cannot open video")
    exit()

ret, frame = cap.read()
if not ret:
    print("Cannot read frame")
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
