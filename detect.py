from ultralytics import YOLO
import cv2

# Load YOLO model (downloads automatically first time)
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture("driving.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame)

    # Draw results on frame
    annotated_frame = results[0].plot()

    cv2.imshow("Vehicle Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
