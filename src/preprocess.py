import argparse
from pathlib import Path

import cv2
import numpy as np

def invert(image):
    # Every pixel value v becomes 255 - v (white <-> black)
    return cv2.bitwise_not(image)


def to_binary(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu picks the black/white threshold automatically from the image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def remove_lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Invert so ink is white, which is what morphology expects
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find long vertical and horizontal strokes (the table lines)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    lines = cv2.add(v_lines, h_lines)
    lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    # Paint the lines out of the original, then flip back to dark text on white
    cleaned = cv2.subtract(binary, lines)
    return cv2.bitwise_not(cleaned)

def deskew(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    # Find line segments at least 300 px long (page and text edges)
    lines = cv2.HoughLinesP(edges, 1, 3.14159 / 180, threshold=200,
                            minLineLength=300, maxLineGap=20)
    angles = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -20 < a < 20:  # keep only near-horizontal lines
                angles.append(a)
    angle = float(np.median(angles)) if angles else 0.0
    print(f"Estimated tilt: {angle:.2f} degrees")
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
def adaptive_binary(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Each pixel is compared with the average of its 41x41 neighbourhood
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 15)
def denoise_adaptive(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Smooth the speckle first, so it is not mistaken for ink
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 15)

OPERATIONS = {"invert": invert, "binary": to_binary, "nolines": remove_lines,
              "deskew": deskew, "adaptive": adaptive_binary,
              "denoise": denoise_adaptive}

def main():
    parser = argparse.ArgumentParser(description="Preprocess an image")
    parser.add_argument("image", type=Path)
    parser.add_argument("--op", choices=OPERATIONS.keys(), default="invert")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.image.stem}_{args.op}.png"
    cv2.imwrite(str(out_path), OPERATIONS[args.op](image))
    print("Saved", out_path)


if __name__ == "__main__":
    main()