import logging
import os

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

OBJECT_MODEL_NAME = os.getenv("OBJECT_DETECTOR_MODEL", "yolov8n.pt")
OBJECT_CONFIDENCE = float(os.getenv("OBJECT_DETECTOR_MIN_CONF", "0.25"))
OBJECT_IMAGE_SIZE = int(os.getenv("OBJECT_DETECTOR_IMAGE_SIZE", "960"))
OBJECT_MAX_DETECTIONS = int(os.getenv("OBJECT_MAX_DETECTIONS", "8"))

_model: YOLO | None = None


def _device_name() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_detector() -> YOLO:
    global _model
    if _model is None:
        logger.info("Loading object detector model %s", OBJECT_MODEL_NAME)
        _model = YOLO(OBJECT_MODEL_NAME)
    return _model


def detect_objects(image) -> list[dict]:
    detector = get_detector()
    results = detector.predict(
        source=image,
        conf=OBJECT_CONFIDENCE,
        imgsz=OBJECT_IMAGE_SIZE,
        max_det=OBJECT_MAX_DETECTIONS,
        verbose=False,
        device=_device_name(),
    )

    detections = []
    for result in results:
        names = result.names
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            detections.append(
                {
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": confidence,
                    "bbox": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    },
                }
            )
    return detections
