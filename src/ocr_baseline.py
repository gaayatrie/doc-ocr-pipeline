import argparse
import json
from pathlib import Path

import cv2
import pytesseract
from pytesseract import Output

# Only needed if tesseract is not on PATH:
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\Admin\Desktop\Tessaract OCR files\tesseract.exe"


def ocr_with_confidence(image_path, lang="eng", psm=3):
    """Run Tesseract on one image and return a list of words with confidence."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # OpenCV loads images as BGR; pytesseract expects RGB.
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # --oem 1 = LSTM engine only; --psm = page segmentation mode
    config = f"--oem 1 --psm {psm}"
    data = pytesseract.image_to_data(
        rgb, lang=lang, config=config, output_type=Output.DICT
    )

    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        conf = float(data["conf"][i])
        # conf == -1 marks layout rows (blocks, lines), not actual words
        if conf < 0 or not text:
            continue
        words.append({
            "text": text,
            "conf": conf,
            "bbox": [data["left"][i], data["top"][i],
                     data["width"][i], data["height"][i]],
            "line": (data["block_num"][i], data["par_num"][i], data["line_num"][i]),
        })
    return words


def main():
    parser = argparse.ArgumentParser(description="Tesseract baseline OCR")
    parser.add_argument("image", type=Path)
    parser.add_argument("--psm", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    words = ocr_with_confidence(args.image, psm=args.psm)

    args.out.mkdir(exist_ok=True)
    out_file = args.out / f"{args.image.stem}.json"
    out_file.write_text(json.dumps(words, indent=2), encoding="utf-8")

    confs = [w["conf"] for w in words]
    low = [w for w in words if w["conf"] < 60]
    print(f"Words: {len(words)}")
    print(f"Mean confidence: {sum(confs) / max(len(confs), 1):.1f}")
    print(f"Words below 60 confidence: {len(low)}")
    print("Text:", " ".join(w["text"] for w in words)[:300])
    
    weakest = sorted(words, key=lambda w: w["conf"])[:10]
    for w in weakest:
        print(f'{w["conf"]:5.1f}  {w["text"]}')

if __name__ == "__main__":
    main()