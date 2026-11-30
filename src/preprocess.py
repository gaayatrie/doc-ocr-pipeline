import argparse
from pathlib import Path

import cv2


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

OPERATIONS = {"invert": invert, "binary": to_binary, "nolines": remove_lines}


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