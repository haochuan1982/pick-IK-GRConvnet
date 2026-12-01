"""Live preview of camera index N (/dev/videoN). Press q or ESC to quit.

Usage:
    python preview_camera.py --camera 4
    python preview_camera.py --camera 4 --width 1280 --height 720
"""
import argparse

import cv2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0, help="camera index, e.g. 4 for /dev/video4")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    args = p.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"cannot read a frame from camera {args.camera}")
            cv2.imshow(f"camera {args.camera} (q/ESC to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
