"""Open a camera, run FastSamDetector (OpenVINO) on a frame and show/save the result.

By default the colour stream is read with OpenCV (--camera N) which has no depth, so object sizes use a
fixed --depth (m) and approximate intrinsics. With --realsense the RealSense SDK gives real aligned depth
and intrinsics, so the printed sizes are measured.
Keys: SPACE = detect on the current frame, q / ESC = quit.

Usage:
    python test_fastsam.py --realsense                  # real depth (recommended)
    python test_fastsam.py --camera 4                   # colour only, assumed depth
    python test_fastsam.py --realsense --once --save out/fastsam.jpg
    python test_fastsam.py --camera 4 --once --save out/fastsam.jpg     # single shot, no window
"""
import argparse
import time

import cv2
import numpy as np

from samDetection import FastSamDetector


def run(det, bgr, depth, K, show_all):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = time.time()
    dets = det.detect(rgb, depth, K, return_all=True)
    dt = time.time() - t
    out = bgr.copy()
    kept = 0
    for d in dets:
        ok = det.size_ok(*d.size_m)
        kept += ok
        if not ok and not show_all:
            continue
        x1, y1, x2, y2 = map(int, d.box)
        col = (0, 255, 0) if ok else (0, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{d.size_m[0] * 1000:.0f}x{d.size_m[1] * 1000:.0f}mm", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    print(f"{len(dets)} masks, {kept} match {det.object_size * 1000:.0f}mm +-{det.size_tol * 100:.0f}%  ({dt * 1000:.0f} ms)")
    for d in dets:
        print(f"  box={tuple(int(v) for v in d.box)} size={d.size_m[0] * 1000:.0f}x{d.size_m[1] * 1000:.0f}mm "
              f"conf={d.conf:.2f} {'KEEP' if det.size_ok(*d.size_m) else ''}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--realsense", action="store_true", help="use the RealSense SDK (real depth + intrinsics)")
    p.add_argument("--camera", type=int, default=4)
    p.add_argument("--weights", default="fastSAM-model/FastSAM-s.pt")
    p.add_argument("--device", default="CPU", help="OpenVINO device: CPU, GPU, NPU")
    p.add_argument("--depth", type=float, default=0.35, help="assumed distance to the objects (m)")
    p.add_argument("--fx", type=float, default=610.0, help="approx. focal length in pixels (640x480)")
    p.add_argument("--object-size", type=float, default=0.02)
    p.add_argument("--size-tol", type=float, default=0.4)
    p.add_argument("--show-all", action="store_true", help="also draw masks that fail the size filter")
    p.add_argument("--once", action="store_true", help="capture one frame, print, save, exit")
    p.add_argument("--save", default=None)
    args = p.parse_args()

    det = FastSamDetector(args.weights, args.device, object_size=args.object_size, size_tol=args.size_tol)
    if args.realsense:
        from realsenseCamera import RealSenseCamera
        cam = RealSenseCamera()
        cam.warmup()
        K = cam.K

        def grab():
            rgb, depth = cam.read()
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth

        def close():
            cam.stop()
    else:
        K = np.array([[args.fx, 0, 320], [0, args.fx, 240], [0, 0, 1.0]])
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise SystemExit(f"cannot open camera {args.camera}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(15):
            cap.read()

        def grab():
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("cannot read a frame")
            return frame, np.full(frame.shape[:2], args.depth, np.float32)  # assumed constant depth

        def close():
            cap.release()

    try:
        if args.once:
            frame, depth = grab()
            out = run(det, frame, depth, K, args.show_all)
            if args.save:
                cv2.imwrite(args.save, out)
                print("saved", args.save)
            return
        result = None
        while True:
            frame, depth = grab()
            cv2.imshow("camera (SPACE = detect, q = quit)", frame)
            if result is not None:
                cv2.imshow("fastsam result", result)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                result = run(det, frame, depth, K, args.show_all)
    finally:
        close()
        if not args.once:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
