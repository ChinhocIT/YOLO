from ultralytics import YOLO

# load model tốt nhất lần train gần nhất
model = YOLO("D:/luu_tam/NCKH - Bai2/Code/runs/detect/train4/weights/best.pt")

# dự đoán trên ảnh test
results = model.predict(source='D:/luu_tam/NCKH - Bai2/Code/demo1-2/test/images', save=True, imgsz=640, conf=0.25)
