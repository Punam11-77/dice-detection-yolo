from ultralytics import YOLO

model = YOLO(
    r"C:\Users\h27840\Desktop\runs\detect\train\weights\best.pt"
)

results = model(
    r"C:\Users\h27840\Desktop\test.jpg"
)

for box in results[0].boxes:

    cls = int(box.cls[0])

    print(
        "Detected:",
        model.names[cls]
    )