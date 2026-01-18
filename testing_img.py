from ultralytics import YOLO
import cv2


model = YOLO("traffic-detect.pt")
image_path = "test-real.jpg"
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError("Image not found. Check the image path.")

results = model.predict(
    source=img,
    conf=0.25,
    imgsz=640
)


annotated_img = results[0].plot()


cv2.imshow("YOLOv8 Detection", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()


for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    label = model.names[cls_id]
    print(f"Detected: {label}, Confidence: {conf:.2f}")
