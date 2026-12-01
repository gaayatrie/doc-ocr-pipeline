import argparse
from pathlib import Path

import cv2
import numpy as np


def warp_page(image, corners):
    tl, tr, br, bl = [np.array(p, dtype="float32") for p in corners]
    # Output size: the longer of each pair of opposite sides
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    src = np.array([tl, tr, br, bl], dtype="float32")
    dst = np.array([[0, 0], [width - 1, 0],
                    [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def main():
    parser = argparse.ArgumentParser(description="Click 4 corners, flatten the page")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    # Show a smaller copy so it fits on screen; remember the scale
    scale = 900 / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale)
    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow("Click corners")
    cv2.setMouseCallback("Click corners", on_click)
    print("Click: top-left, top-right, bottom-right, bottom-left.")
    print("Then press Enter. R = reset, Esc = quit.")

    while True:
        view = small.copy()
        for i, p in enumerate(points):
            cv2.circle(view, p, 6, (0, 0, 255), -1)
            cv2.putText(view, str(i + 1), (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if len(points) == 4:
            cv2.polylines(view, [np.array(points)], True, (0, 255, 0), 2)
        cv2.imshow("Click corners", view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            return
        if key in (ord("r"), ord("R")):
            points.clear()
        if key == 13 and len(points) == 4:
            break
    cv2.destroyAllWindows()

    # Convert clicks on the small copy back to full-size coordinates
    corners = [(x / scale, y / scale) for x, y in points]
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.image.stem}_warp.png"
    cv2.imwrite(str(out_path), warp_page(image, corners))
    print("Saved", out_path)


if __name__ == "__main__":
    main()