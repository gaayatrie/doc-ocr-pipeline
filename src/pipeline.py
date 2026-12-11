import argparse
import json
import time
from pathlib import Path

import cv2
import pytesseract
from PIL import Image
from pytesseract import Output

import ocr_baseline  # sets the Tesseract path as a side effect
from hybrid import LocalVLM
from lines import find_lines

MAX_VLM_CHARS = 40  # a one-line crop should not produce a paragraph


def tesseract_line(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(rgb, config="--oem 1 --psm 7",
                                     output_type=Output.DICT)
    words = [(t.strip(), float(c)) for t, c in zip(data["text"], data["conf"])
             if t.strip() and float(c) >= 0]
    if not words:
        return "", 0.0
    return " ".join(w for w, _ in words), sum(c for _, c in words) / len(words)


def main():
    parser = argparse.ArgumentParser(description="Line detection + Tesseract + VLM")
    parser.add_argument("image", type=Path)
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--pad", type=int, default=10)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--smear", type=int, default=30)
    parser.add_argument("--rule-div", type=int, default=15)
    parser.add_argument("--min-h", type=int, default=20)
    parser.add_argument("--blue", action="store_true")
    parser.add_argument("--sat", type=int, default=70)
    args = parser.parse_args()

    start = time.time()
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    boxes = find_lines(image, smear=args.smear, rule_div=args.rule_div,
                       min_h=args.min_h, blue=args.blue, sat=args.sat)
    print(f"Detected {len(boxes)} lines")

    vlm = None
    results = []
    sent = 0
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        crop = image[max(y - args.pad, 0):y + h + args.pad,
                     max(x - args.pad, 0):x + w + args.pad]
        text, conf = tesseract_line(crop)
        if text and conf >= args.threshold:
            print(f'{i}: tesseract ({conf:.1f}): "{text}"')
            results.append({"text": text, "source": "tesseract", "conf": conf})
            continue
        if vlm is None:
            vlm = LocalVLM()
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        answer = vlm.read(pil, args.max_side, max_new_tokens=40)
        sent += 1
        if len(answer) > MAX_VLM_CHARS:
            print(f'{i}: VLM rejected (too long), keeping tesseract: "{text}"')
            results.append({"text": text, "source": "tesseract (vlm rejected)",
                            "conf": conf})
        else:
            print(f'{i}: tesseract ({conf:.1f}) "{text}" -> VLM "{answer}"')
            results.append({"text": answer, "source": "vlm",
                            "tesseract_text": text, "conf": conf})

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.image.stem}_pipeline.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Lines: {len(results)}, sent to VLM: {sent}")
    print(f"Time: {time.time() - start:.1f} s")
    print("Saved", out_file)


if __name__ == "__main__":
    main()