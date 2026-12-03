"""FastSAM object detector: segment everything, measure each object's real size with the RealSense
depth, and keep only objects of the wanted size (e.g. ~20 mm toy bricks).

Needs `ultralytics` (pip install ultralytics) and a FastSAM checkpoint (FastSAM-s.pt / FastSAM-x.pt).
"""
from dataclasses import dataclass

import os
import cv2
import numpy as np

import logging
from pathlib import Path
import torch
import openvino as ov
from ultralytics import FastSAM
from ultralytics.models.fastsam import FastSAMPredictor
from yoloDetection import Detection

@dataclass
class SizedDetection(Detection):
    size_m: tuple = (0.0, 0.0)  # (long side, short side) of the min-area rectangle, metres
    depth_m: float = 0.0        # median depth of the object's top surface
    mask: np.ndarray = None     # HxW bool


class OVWrapper:
    def __init__(self, ov_model, device="CPU", stride=32, ov_config={}) -> None:
        core = ov.Core()
        self.model = core.compile_model(ov_model, device, ov_config)
        self.stride = stride
        self.format = "openvino"
        self.pt = False
        self.fp16 = False
        self.names = {0: "object"}

    def __call__(self, im, **_):
        result = self.model(im)
        return torch.from_numpy(result[0]), torch.from_numpy(result[1])


class FastSamDetector:
    def __init__(self, weights="fastSAM-model/FastSAM-s.pt", device="CPU", imgsz=640, conf=0.4, iou=0.9,
                 object_size=0.02, size_tol=0.4, min_depth=0.15, max_depth=1.0):
        """object_size: wanted side length (m); both sides must be within +-size_tol (fraction) of it."""
        self.device, self.imgsz, self.conf, self.iou = device, imgsz, conf, iou
        self.object_size, self.size_tol = object_size, size_tol
        self.min_depth, self.max_depth = min_depth, max_depth

        w = Path(weights)
        self.model = FastSAM(str(w))
        # Ultralytics exports next to the .pt file: <dir>/<stem>_openvino_model/<stem>.xml
        self.ov_model_path = w.with_name(w.stem + "_openvino_model") / (w.stem + ".xml")

        overrides = dict(
            conf=0.25,
            task="segment",
            mode="predict",
            model=str(w),
            save=False,
            imgsz=self.imgsz
        )
        self.predictor = FastSAMPredictor(overrides=overrides)
        self._init_ov_predictor(device=device)

    def _convert_model(self, dynamic=False):
        if not self.ov_model_path.exists():
            self.model.export(
                format="openvino",
                dynamic=dynamic,
                half=True,
                imgsz=self.imgsz
            )

    def _init_ov_predictor(self, device="CPU"):
        self._convert_model()

        core = ov.Core()
        available_devices = core.available_devices
        if device.split(".")[0] not in available_devices:
            device = "CPU"

        ov_config = {}
        if "GPU" in device:
            ov_config = {"GPU_DISABLE_WINOGRAD_CONVOLUTION": "YES"}

        wrapped_model = OVWrapper(
            self.ov_model_path,
            device=device,
            stride=self.model.model.stride,
            ov_config=ov_config
        )
        self.predictor.model = wrapped_model
        self.model.predictor = self.predictor

    def segment(self, rgb):
        """All masks FastSAM finds: list of (HxW bool mask, conf)."""
        r = self.model(rgb[:, :, ::-1], retina_masks=True, imgsz=self.imgsz,
                       conf=self.conf, iou=self.iou, verbose=False)[0]
        if r.masks is None:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        confs = r.boxes.conf.cpu().numpy()
        return list(zip(masks, confs))

    def measure(self, mask, depth, K):
        """Real size of a mask from its min-area rectangle and median depth.
        Returns (long_m, short_m, z, box) or None if depth is unusable."""
        m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)  # drop noisy edge depth
        z = depth[(m > 0) & (depth > 0)]
        if z.size < 20:
            return None
        z = float(np.median(z))
        if not self.min_depth <= z <= self.max_depth:
            return None
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cnt = max(cnts, key=cv2.contourArea)
        (_, _), (w, h), _ = cv2.minAreaRect(cnt)
        mpp = z / (0.5 * (K[0, 0] + K[1, 1]))  # metres per pixel at the object's depth
        x, y, bw, bh = cv2.boundingRect(cnt)
        return max(w, h) * mpp, min(w, h) * mpp, z, (float(x), float(y), float(x + bw - 1), float(y + bh - 1))

    def size_ok(self, long_m, short_m):
        lo, hi = self.object_size * (1 - self.size_tol), self.object_size * (1 + self.size_tol)
        return lo <= short_m and long_m <= hi

    def detect(self, rgb, depth, K, return_all=False):
        """rgb HxWx3 uint8, depth HxW metres (aligned to rgb), K intrinsics.
        Returns size-matching detections sorted by confidence (return_all: every measured object)."""
        dets = []
        for mask, conf in self.segment(rgb):
            res = self.measure(mask, depth, K)
            if res is None:
                continue
            long_m, short_m, z, box = res
            if return_all or self.size_ok(long_m, short_m):
                dets.append(SizedDetection(0, "object", float(conf), box, (long_m, short_m), z, mask))
        return sorted(dets, key=lambda d: -d.conf)
