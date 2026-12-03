"""Check that both models run on the Intel GPU through OpenVINO and time them:
  1. FastSamDetector (samDetection.py)  -> size-filtered object detection
  2. RoboticGrasp    (roboticGrasp.py)  -> GR-ConvNet 2D grasp (+ 3D pose if the calibration exists)

Unlike the library classes this test does NOT fall back silently: if --device is not available
or a model is not actually executing on it, the test fails.

Usage:
    python test_gpu_inference.py                      # RealSense frame, GPU
    python test_gpu_inference.py --image frame.jpg    # file instead of a camera (constant --depth)
    python test_gpu_inference.py --device CPU         # compare
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

import util
from roboticGrasp import RoboticGrasp
from samDetection import FastSamDetector

ROOT = Path(__file__).resolve().parent


def executed_on(compiled):
    return compiled.get_property("EXECUTION_DEVICES")


def timed(fn, runs):
    fn()  # warm-up (GPU kernel compilation happens here)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t) * 1000)
    return out, float(np.mean(ts)), float(np.min(ts))


def get_frame(args):
    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            sys.exit(f"cannot read {args.image}")
        bgr = cv2.resize(bgr, (640, 480))
        K = np.array([[args.fx, 0, 320], [0, args.fx, 240], [0, 0, 1.0]])
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.full((480, 640), args.depth, np.float32), K
    from realsenseCamera import RealSenseCamera
    cam = RealSenseCamera()
    try:
        cam.warmup()
        rgb, depth = cam.read()
        return rgb, depth, cam.K
    finally:
        cam.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="GPU")
    p.add_argument("--sam-weights", default=str(ROOT / "fastSAM-model/FastSAM-s.pt"))
    p.add_argument("--grasp-model", default=str(ROOT / "convert-robotic-grasping/models/grconvnet-jacquard-v2/model.xml"))
    p.add_argument("--calib", default=str(ROOT / "hand-eye-calibration/hand_eye_result.json"))
    p.add_argument("--object-size", type=float, default=0.02)
    p.add_argument("--size-tol", type=float, default=0.4)
    p.add_argument("--runs", type=int, default=10, help="timed runs after one warm-up")
    p.add_argument("--image", default=None, help="use an image file instead of the RealSense")
    p.add_argument("--depth", type=float, default=0.35, help="constant depth (m) when --image is used")
    p.add_argument("--fx", type=float, default=610.0)
    p.add_argument("--save", default=str(ROOT / "out/test_gpu.jpg"))
    args = p.parse_args()

    avail = ov.Core().available_devices
    print("OpenVINO devices:", avail)
    if args.device.split(".")[0] not in avail:
        sys.exit(f"FAIL: {args.device} not available")

    rgb, depth, K = get_frame(args)
    print(f"frame {rgb.shape[1]}x{rgb.shape[0]}, depth valid {(depth > 0).mean() * 100:.0f}%")

    # ---------------------------------------------------------------- 1. FastSAM
    print("\n[1] FastSamDetector")
    det = FastSamDetector(args.sam_weights, args.device, object_size=args.object_size, size_tol=args.size_tol)
    sam_dev = executed_on(det.predictor.model.model)
    print("    executing on:", sam_dev)
    dets, mean_ms, min_ms = timed(lambda: det.detect(rgb, depth, K), args.runs)
    print(f"    {len(dets)} object(s) match {args.object_size * 1000:.0f}mm; {mean_ms:.0f} ms mean, {min_ms:.0f} ms best")
    for d in dets:
        print(f"      box={tuple(int(v) for v in d.box)} size={d.size_m[0] * 1000:.0f}x{d.size_m[1] * 1000:.0f}mm "
              f"depth={d.depth_m:.3f}m conf={d.conf:.2f}")

    # ---------------------------------------------------------------- 2. GR-ConvNet
    print("\n[2] RoboticGrasp (GR-ConvNet)")
    grasper = RoboticGrasp(args.grasp_model, args.device)
    grasp_dev = executed_on(grasper.compiled)
    print("    executing on:", grasp_dev)
    if dets:
        d = dets[0]
        center, box = d.center, d.box
    else:
        print("    no object matched; running the grasp network on the image centre instead")
        center, box = (rgb.shape[1] / 2, rgb.shape[0] / 2), None
    g2d, mean_ms2, min_ms2 = timed(lambda: grasper.predict_2d(rgb, depth, center, box), args.runs)
    print(f"    {mean_ms2:.0f} ms mean, {min_ms2:.0f} ms best")
    print(f"    grasp: pixel ({g2d.u:.0f}, {g2d.v:.0f}), angle {np.degrees(g2d.angle):.0f} deg, "
          f"width {g2d.width_px:.0f} px, quality {g2d.quality:.2f}")
    if Path(args.calib).exists():
        g3d = grasper.to_3d(g2d, depth, K, util.load_T_base_cam(args.calib))
        print(f"    3D: base xyz {np.round(g3d.center_base, 3)} m, width {g3d.width_m * 100:.1f} cm")

    # ---------------------------------------------------------------- debug image
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    c = np.array([g2d.u, g2d.v])
    h = np.array([np.cos(g2d.angle), np.sin(g2d.angle)]) * g2d.width_px / 2
    cv2.line(img, tuple(int(v) for v in c - h), tuple(int(v) for v in c + h), (0, 0, 255), 2)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.save, img)
    print("\nsaved", args.save)

    want = args.device.split(".")[0]
    ok = want in str(sam_dev) and want in str(grasp_dev)
    print("\nPASS" if ok else f"\nFAIL: a model is not executing on {want}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
