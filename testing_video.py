from ultralytics import YOLO
import cv2

# Load trained YOLOv8 model
model = YOLO("traffic-detect.pt") 

# Open video file
video_path = "test_video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise FileNotFoundError("Video file not found or cannot be opened.")

# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Video writer to save output
out = cv2.VideoWriter(
    "output_detected.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

#  Process video frame by frame
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO inference on the frame
    results = model.predict(
        source=frame,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    # Draw predictions
    annotated_frame = results[0].plot()

    # Show video (real-time)
    cv2.imshow("YOLOv8 Video Detection", annotated_frame)

    # Save frame to output video
    out.write(annotated_frame)

    # Press 'q' to exit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()
