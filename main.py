from unittest import result
from roboflow import Roboflow
rf = Roboflow(api_key="ANDUDangpYXpPoO5rRAf")
project = rf.workspace("test-uwiwi").project("demo1-edv48")
version = project.version(2)
dataset = version.download("yolov11")

from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.train(
    data = 'D:/luu_tam/NCKH - Bai2/Code/demo1-2/data.yaml',
    epochs = 200,
    imgsz = 640,
    batch = 16,
    device = 0,
    workers = 0
)