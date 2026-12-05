import os
import uuid
from datetime import datetime
import cv2
from ultralytics import YOLO

CLASS_NAMES = [
    'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
    'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'
]

COMPLIANT_CLASSES = {'Hardhat', 'Safety Vest'}
VIOLATION_CLASSES = {'NO-Hardhat', 'NO-Safety Vest'}
OPTIONAL_PPE_CLASSES = {'Mask', 'NO-Mask'}

def load_yolo_model(model_path="models/best.pt"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model weights not found at '{model_path}'. "
            "Please download best.pt from Google Colab and place it in models/best.pt"
        )
    return YOLO(model_path)

def analyze_frame(model, image_bgr, conf_threshold=0.40, review_threshold=0.65, include_mask=False):
    results = model.predict(source=image_bgr, imgsz=640, conf=conf_threshold, verbose=False)
    result = results[0]

    annotated_bgr = result.plot()

    active_violations = set(VIOLATION_CLASSES)
    if include_mask:
        active_violations.add('NO-Mask')

    detections = []
    detected_violations = []
    helmet_count = 0
    vest_count = 0
    no_helmet_count = 0
    no_vest_count = 0
    person_count = 0

    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = result.names.get(cls_id, CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id))
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]

        detections.append({
            "class": cls_name,
            "confidence": round(conf, 4),
            "bbox": xyxy
        })

        if cls_name == 'Hardhat':
            helmet_count += 1
        elif cls_name == 'Safety Vest':
            vest_count += 1
        elif cls_name == 'NO-Hardhat':
            no_helmet_count += 1
        elif cls_name == 'NO-Safety Vest':
            no_vest_count += 1
        elif cls_name == 'Person':
            person_count += 1

        if cls_name in active_violations:
            detected_violations.append({
                "violation_type": cls_name,
                "confidence": conf,
                "is_low_confidence": conf < review_threshold,
                "bbox": xyxy
            })

    estimated_workers = max(person_count, helmet_count + no_helmet_count, vest_count + no_vest_count)
    violating_workers = max(no_helmet_count, no_vest_count)
    if estimated_workers > 0:
        violating_workers = min(estimated_workers, violating_workers)
        compliant_workers = max(0, estimated_workers - violating_workers)
    else:
        compliant_workers = 0

    return {
        "annotated_bgr": annotated_bgr,
        "detections": detections,
        "detected_violations": detected_violations,
        "summary": {
            "total_workers": estimated_workers,
            "compliant_workers": compliant_workers,
            "violating_workers": violating_workers,
            "helmet_detected": helmet_count > 0,
            "helmet_count": helmet_count,
            "no_helmet_count": no_helmet_count,
            "vest_detected": vest_count > 0,
            "vest_count": vest_count,
            "no_vest_count": no_vest_count,
        }
    }

def save_evidence_images(original_bgr, annotated_bgr):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6].upper()
    violation_id = f"HSE-{ts}-{short_id}"

    orig_path = f"evidence/original/{violation_id}_orig.jpg"
    ann_path = f"evidence/annotated/{violation_id}_ann.jpg"

    cv2.imwrite(orig_path, original_bgr)
    cv2.imwrite(ann_path, annotated_bgr)

    return violation_id, orig_path, ann_path
