from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from ultralytics import YOLO

# COCO class id for "giraffe" is 23
GIRAFFE_CLASS_ID = 23


@dataclass
class Detection:
    xyxy: Tuple[int, int, int, int]  # x1, y1, x2, y2
    conf: float


class YoloGiraffeCounter:
    """
    Wrapper around Ultralytics YOLOv8 for counting giraffes on images.
    """

    def __init__(self, model_name: str = "yolov8n.pt"):
        self.model = YOLO(model_name)

    def detect_giraffes(
        self,
        image_rgb: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> List[Detection]:
        """
        image_rgb: HxWx3 uint8 array in RGB
        Returns list of detections only for giraffe class.
        """
        results = self.model.predict(
            source=image_rgb,
            conf=conf_thres,
            iou=iou_thres,
            verbose=False,
        )

        dets: List[Detection] = []
        r = results[0]
        if r.boxes is None:
            return dets

        boxes = r.boxes
        cls = boxes.cls.detach().cpu().numpy().astype(int)
        conf = boxes.conf.detach().cpu().numpy()
        xyxy = boxes.xyxy.detach().cpu().numpy()

        for c, cf, bb in zip(cls, conf, xyxy):
            if c == GIRAFFE_CLASS_ID:
                x1, y1, x2, y2 = bb.tolist()
                dets.append(
                    Detection(
                        xyxy=(int(x1), int(y1), int(x2), int(y2)),
                        conf=float(cf),
                    )
                )
        return dets
