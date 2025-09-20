import cv2
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO('yolov8n.pt')

# Initialize video
cap = cv2.VideoCapture('traffic_vid.mp4')

# Counting line coordinates (adjust to fit your video)
line_y = 400
vehicle_count = 0
tracked_ids = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO tracking
    results = model.track(frame, persist=True, tracker='bytetrack.yaml')

    # Draw counting line
    cv2.line(frame, (100, line_y), (frame.shape[1]-100, line_y), (255, 0, 0), 2)

    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            obj_id = int(box.id[0])  # Get the track ID

            # Check if the object crosses the counting line
            if y2 > line_y and obj_id not in tracked_ids:
                vehicle_count += 1
                tracked_ids.add(obj_id)

            # Draw bounding box and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'ID: {obj_id}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Display count
    cv2.putText(frame, f'Count: {vehicle_count}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow('Vehicle Counting', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
