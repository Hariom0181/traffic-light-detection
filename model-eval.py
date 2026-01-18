from ultralytics import YOLO

# Load your trained model
model = YOLO('/content/drive/MyDrive/yolo_models/traffic_light/best.pt')

# Run evaluation (validation)
metrics = model.val(
    data='/content/data.yaml',  # path to your data.yaml
    imgsz=640,
    conf=0.25
)

print(metrics)
