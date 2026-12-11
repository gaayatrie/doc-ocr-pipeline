import argparse
from pathlib import Path

import cv2


def find_lines(image, detect_side=1200, smear=30, rule_div=15, min_h=20,
               blue=False, sat=70):
    # Work on a smaller copy for speed, then scale the boxes back up
    scale = detect_side / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale)
    h, w = small.shape[:2]

    if blue:
        # Keep only blue-ish, saturated pixels: grey ruled lines drop out
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        ink = cv2.inRange(hsv, (95, sat, 20), (135, 255, 255))
    else:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # Local threshold, so shadows don't matter. Ink becomes white.
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 51, 15)
        # Remove ruled lines and margins: keep only long, thin strokes
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                             (max(w // rule_div, 15), 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 6))
        rules = cv2.add(cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel),
                        cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel))
        rules = cv2.dilate(rules,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
        ink = cv2.subtract(binary, rules)

    # Smear ink sideways so the letters and words of one line merge into a blob
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // smear, 15), 5))
    blobs = cv2.dilate(ink, kernel)
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        # Keep blobs that are wide enough and not too tall to be a text line
        if bw >= w * 0.08 and min_h <= bh <= h * 0.15:
            boxes.append((int(x / scale), int(y / scale),
                          int(bw / scale), int(bh / scale)))
    return sorted(boxes, key=lambda b: b[1])


def main():
    parser = argparse.ArgumentParser(description="Detect text lines")
    parser.add_argument("image", type=Path)
    parser.add_argument("--smear", type=int, default=30,
                        help="smaller = wider smear (merges more words)")
    parser.add_argument("--rule-div", type=int, default=15,
                        help="larger = shorter kernel, removes more ruled lines")
    parser.add_argument("--min-h", type=int, default=20,
                        help="drop boxes shorter than this (at 1200 px scale)")
    parser.add_argument("--blue", action="store_true",
                        help="keep only blue ink (ignores grey ruled lines)")
    parser.add_argument("--sat", type=int, default=70,
                        help="minimum colour saturation for --blue")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    boxes = find_lines(image, smear=args.smear, rule_div=args.rule_div,
                       min_h=args.min_h, blue=args.blue, sat=args.sat)
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    marked = image.copy()
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 0, 255), 4)
        cv2.putText(marked, str(i), (x, max(y - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        pad = 10
        crop = image[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
        cv2.imwrite(str(out_dir / f"{args.image.stem}_line{i}.png"), crop)

    cv2.imwrite(str(out_dir / f"{args.image.stem}_lines.png"), marked)
    print(f"Found {len(boxes)} lines")
    print("Saved", out_dir / f"{args.image.stem}_lines.png")


if __name__ == "__main__":
    main()