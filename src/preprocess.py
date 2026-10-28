import argparse
from pathlib import Path

import cv2


def invert(image):
    # Every pixel value v becomes 255 - v (white <-> black)
    return cv2.bitwise_not(image)


def main():
    parser = argparse.ArgumentParser(description="Invert an image")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.image.stem}_inverted.png"
    cv2.imwrite(str(out_path), invert(image))
    print("Saved", out_path)


if __name__ == "__main__":
    main()