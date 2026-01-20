from ultralytics import YOLO
import cv2
import numpy as np

# Load YOLOv11 OBB model
model = YOLO("yolov11n-obb.pt")

cap = cv2.VideoCapture(0)

vehicle_classes = ["car", "bus", "truck", "motorcycle"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False)

    vehicle_count = 0

    for r in results:
        if r.obb is None:
            continue

        for obb in r.obb:
            cls_id = int(obb.cls[0])
            label = model.names[cls_id]

            if label in vehicle_classes:
                vehicle_count += 1

            x, y, w, h, angle = obb.xywhr[0].cpu().numpy()
            rect = ((x, y), (w, h), angle * 180 / np.pi)
            box = cv2.boxPoints(rect)
            box = np.intp(box)

            cv2.drawContours(frame, [box], 0, (0,255,0), 2)
            cv2.putText(frame, label, (int(x), int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    status = "LANCAR" if vehicle_count < 5 else "PADAT" if vehicle_count < 10 else "MACET"

    cv2.putText(frame, f"Kendaraan: {vehicle_count}", (20,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame, f"Status: {status}", (20,65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Backend YOLOv11 OBB", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
