"""
YOLO Detection Service (Integrated with SAHI + Class Thresholds + Size-Aware NMS)
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from shapely.geometry import Polygon
from typing import List, Dict
import numpy as np
import cv2
import os
import torch

app = FastAPI(title="YOLO Detection Service")

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_PATH = "../../runs/mega_train/yolo11x_nocache/weights/best.pt"
SLICE_SIZE = 512
OVERLAP_RATIO = 0.25
CONFIDENCE = 0.1
CONFIDENCE_SAHI = 0.1
IOU_THRESHOLD_DEFAULT = 0.50

print("Loading Models...")
yolo_model = YOLO(MODEL_PATH)

device_type = "cuda:0" if torch.cuda.is_available() else "cpu"
sahi_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=MODEL_PATH,
    confidence_threshold=CONFIDENCE_SAHI,
    device=device_type
)
print(f"Models Loaded on {device_type}.")

sessions = {}

class ImageRequest(BaseModel):
    session_id: str
    image_path: str

class DetectionResponse(BaseModel):
    session_id: str
    detections: List[Dict]
    count: int
    image_path: str

# ==========================================
# CLASS-LEVEL THRESHOLDS
# ==========================================
CLASS_THRESHOLDS = {
    'airplane':            {'global': 0.33,  'sahi': 0.62},
    'airport':             {'global': 0.24,  'sahi': 0.265},
    'baseball-diamond':    {'global': 0.565, 'sahi': 0.52},
    'basketball-court':    {'global': 0.40,  'sahi': 0.46},
    'bridge':              {'global': 0.15,  'sahi': 0.20},
    'chimney':             {'global': 0.405, 'sahi': 0.71},
    'container-crane':     {'global': 0.3,   'sahi': 0.3},
    'dam':                 {'global': 0.415, 'sahi': 0.24},
    'expressway-service-area': {'global': 0.315, 'sahi': 0.23},
    'expressway-toll-station': {'global': 0.655, 'sahi': 0.90},
    'golffield':           {'global': 0.34,  'sahi': 0.44},
    'ground-track-field':  {'global': 0.515, 'sahi': 0.42},
    'harbor':              {'global': 0.41,  'sahi': 0.185},
    'helicopter':          {'global': 0.3,   'sahi': 0.14},
    'helipad':             {'global': 0.3,   'sahi': 0.3},
    'overpass':            {'global': 0.14,  'sahi': 0.60},
    'roundabout':          {'global': 0.3,   'sahi': 0.3},
    'ship':                {'global': 0.27,  'sahi': 0.30},
    'soccer-ball-field':   {'global': 0.3,   'sahi': 0.38},
    'stadium':             {'global': 0.165, 'sahi': 0.61},
    'storage-tank':        {'global': 0.40,  'sahi': 0.675},
    'swimming-pool':       {'global': 0.11,  'sahi': 0.65},
    'tennis-court':        {'global': 0.415, 'sahi': 0.755},
    'trainstation':        {'global': 0.275, 'sahi': 0.42},
    'vehicle':             {'global': 0.24,  'sahi': 0.43},
    'windmill':            {'global': 0.45,  'sahi': 0.395},
}

DEFAULT_THRESHOLD = 0.3

def get_threshold_for(class_name, source):
    if class_name in CLASS_THRESHOLDS:
        return CLASS_THRESHOLDS[class_name].get(source, DEFAULT_THRESHOLD)
    return DEFAULT_THRESHOLD

# ==========================================
# LARGE/SMALL OBJECT LOGIC
# ==========================================
LARGE_OBJECTS = {
    'airplane','airport','baseball-diamond','basketball-court','bridge',
    'dam','expressway-service-area','expressway-toll-station',
    'golffield','ground-track-field','harbor','roundabout',
    'ship','soccer-ball-field','stadium','storage-tank','trainstation'
}

SMALL_OBJECTS = {
    'chimney','container-crane','helicopter','helipad','vehicle','windmill'
}

def is_large_object(class_name):
    if class_name in SMALL_OBJECTS:
        return False
    return True

# ==========================================
# POLYGON UTILS
# ==========================================
def poly_area(box):
    try:
        return Polygon(box).area
    except:
        return 0

def poly_iou(box1, box2):
    try:
        p1, p2 = Polygon(box1), Polygon(box2)
        if not p1.is_valid or not p2.is_valid:
            return 0
        if not p1.intersects(p2):
            return 0
        return p1.intersection(p2).area / p1.union(p2).area
    except:
        return 0

def poly_contains(b1, b2):
    try:
        return Polygon(b1).contains(Polygon(b2))
    except:
        return False

# ==========================================
# SIZE-AWARE + CONTAINMENT-AWARE MERGING
# ==========================================
def run_size_aware_nms(detections, image_area):
    for d in detections:
        d['_area'] = poly_area(d['box'])

    detections.sort(key=lambda x: x['conf'], reverse=True)
    keep = []

    while detections:
        cur = detections.pop(0)
        keep_flag = True
        removal = []

        for idx, other in enumerate(detections):
            if other['class'] != cur['class']:
                continue

            iou = poly_iou(cur['box'], other['box'])
            if iou < 0.02:
                continue

            a1, a2 = cur['_area'], other['_area']
            size_ratio = max(a1 / max(a2, 1e-6), a2 / max(a1, 1e-6))
            prefer_large = is_large_object(cur['class'])

            # --- Containment ---
            if poly_contains(cur['box'], other['box']) or poly_contains(other['box'], cur['box']):
                big = cur if a1 >= a2 else other
                small = other if a1 >= a2 else cur
                big_is_cur = (big is cur)

                if prefer_large:
                    if big_is_cur:
                        removal.append(idx)
                    else:
                        keep_flag = False
                        break
                else:
                    if big_is_cur:
                        keep_flag = False
                        break
                    else:
                        removal.append(idx)
                continue

            # --- Big vs small preference ---
            if size_ratio >= 1.5 and iou > 0.2:
                bigger_is_cur = a1 > a2

                if prefer_large:
                    if bigger_is_cur:
                        removal.append(idx)
                    else:
                        keep_flag = False
                        break
                else:
                    if bigger_is_cur:
                        keep_flag = False
                        break
                    else:
                        removal.append(idx)
                continue

            # --- Standard NMS fallback ---
            if iou >= IOU_THRESHOLD_DEFAULT:
                if cur['conf'] >= other['conf']:
                    removal.append(idx)
                else:
                    keep_flag = False
                    break

        for idx in sorted(removal, reverse=True):
            detections.pop(idx)

        if keep_flag:
            keep.append(cur)

    for d in keep:
        d.pop('_area', None)

    return keep

# ==========================================
# POLY → XYWHR
# ==========================================
def poly_to_xywhr(points):
    rect = cv2.minAreaRect(np.array(points, dtype=np.float32))
    (x, y), (w, h), angle = rect
    return [float(x), float(y), float(w), float(h), float(angle)]

# ==========================================
# ENDPOINT IMPLEMENTATION
# ==========================================
@app.post("/detect", response_model=DetectionResponse)
async def detect(req: ImageRequest):
    try:
        if not os.path.exists(req.image_path):
            raise HTTPException(404, f"Image path not found: {req.image_path}")

        orig = cv2.imread(req.image_path)
        if orig is None:
            raise HTTPException(400, "Could not read image")

        h, w = orig.shape[:2]
        image_area = float(h * w)

        raw = []

        # ================================
        # 1. GLOBAL YOLO (with thresholds)
        # ================================
        results = yolo_model.predict(orig, task="obb", conf=CONFIDENCE, verbose=False, imgsz=1024)

        if results[0].obb is not None:
            obb = results[0].obb
            for i in range(len(obb.cls)):
                corners = obb.xyxyxyxy[i].cpu().numpy().astype(int)
                cls_id = int(obb.cls[i])
                conf = float(obb.conf[i])
                class_name = results[0].names[cls_id]

                thr = get_threshold_for(class_name, "global")
                if conf < thr:
                    continue

                raw.append({
                    "box": corners.reshape(-1, 2),
                    "class": class_name,
                    "conf": conf
                })

        # ================================
        # 2. SAHI (with thresholds + tiny fragment pruning)
        # ================================
        sahi_results = get_sliced_prediction(
            image=orig,
            detection_model=sahi_model,
            slice_height=SLICE_SIZE,
            slice_width=SLICE_SIZE,
            overlap_height_ratio=OVERLAP_RATIO,
            overlap_width_ratio=OVERLAP_RATIO,
            verbose=0
        )

        for pred in sahi_results.object_prediction_list:
            class_name = pred.category.name
            conf = float(pred.score.value)

            thr = get_threshold_for(class_name, "sahi")
            if conf < thr:
                continue

            # extract box
            if pred.mask:
                mask = pred.mask.bool_mask.astype(np.uint8) * 255
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    rect = cv2.minAreaRect(cnts[0])
                    box = cv2.boxPoints(rect).astype(int)
                else:
                    continue
            else:
                bb = pred.bbox
                box = np.array([
                    [int(bb.minx), int(bb.miny)],
                    [int(bb.maxx), int(bb.miny)],
                    [int(bb.maxx), int(bb.maxy)],
                    [int(bb.minx), int(bb.maxy)],
                ])

            # tiny SAHI fragment removal for large classes
            area = poly_area(box)
            if is_large_object(class_name) and (area / image_area) < 0.005:
                continue

            raw.append({
                "box": box,
                "class": class_name,
                "conf": conf
            })

        # ================================
        # 3. SIZE-AWARE + THRESHOLD-AWARE NMS
        # ================================
        final_dets = run_size_aware_nms(raw, image_area=image_area)

        # ================================
        # 4. FORMAT RESPONSE (same as original)
        # ================================
        formatted = []
        for idx, det in enumerate(final_dets):
            xywhr = poly_to_xywhr(det["box"])
            formatted.append({
                "id": str(idx),
                "class_name": det["class"],
                "confidence": float(det["conf"]),
                "xywhr": xywhr,
                "box": det["box"].tolist(),
                "bbox_type": "obb"
            })

        sessions[req.session_id] = {
            "image_path": req.image_path,
            "detections": formatted
        }

        return {
            "session_id": req.session_id,
            "detections": formatted,
            "count": len(formatted),
            "image_path": req.image_path,
            "store_in_lattice": True
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, "Session not found")
    return sessions[session_id]

@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "cleared"}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "yolo-sahi"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8034)
