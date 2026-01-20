from ultralytics import YOLO
import cv2
import numpy as np

# =====================================
# LOAD MODEL YOLOv11 OBB
# =====================================
model = YOLO("yolov11n-obb.pt")

# =====================================
# BUKA KAMERA (0 = webcam)
# =====================================
cap = cv2.VideoCapture(0)

# =====================================
# DAFTAR KELAS KENDARAAN
# (sesuai COCO / custom model)
# =====================================
vehicle_classes = [
    "car",
    "bus",
    \
    "truck",
    "motorcycle"
]

# =====================================
# LOOP UTAMA
# =====================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera tidak terbaca")
        break

    # =====================================
    # INFERENCE YOLOv11 OBB
    # =====================================
    results = model(
        frame,
        conf=0.4,
        iou=0.5,
        verbose=False
    )

    vehicle_count = 0

    for r in results:
        if r.obb is None:
            continue

        for obb in r.obb:
            cls_id = int(obb.cls[0])
            label = model.names[cls_id]

            # Hitung kendaraan
            if label in vehicle_classes:
                vehicle_count += 1

            # =====================================
            # AMBIL ROTATED BOUNDING BOX
            # xywhr = x, y, width, height, rotation
            # =====================================
            x, y, w, h, angle = obb.xywhr[0].cpu().numpy()

            # Konversi ke OpenCV format
            rect = ((x, y), (w, h), angle * 180 / np.pi)
            box = cv2.boxPoints(rect)
            box = np.intp(box)

            # Gambar bounding box miring
            cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)

            # Tampilkan label
            cv2.putText(
                frame,
                label,
                (int(x), int(y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # =====================================
    # LOGIKA STATUS LALU LINTAS
    # =====================================
    if vehicle_count < 5:
        status = "LANCAR"
        color = (0, 255, 0)
    elif vehicle_count < 10:
        status = "PADAT"
        color = (0, 255, 255)
    else:
        status = "MACET"
        color = (0, 0, 255)

    # =====================================
    # TAMPILKAN INFORMASI
    # =====================================
    cv2.putText(
        frame,
        f"Jumlah Kendaraan: {vehicle_count}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Status Lalu Lintas: {status}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("Traffic Control - YOLOv11 OBB", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================
# RELEASE RESOURCE
# =====================================
cap.release()
cv2.destroyAllWindows()
