import argparse
import time
from pathlib import Path

import cv2

from ocr_baseline import ocr_with_confidence
from preprocess import denoise_adaptive

MAX_VLM_CHARS = 40  # a one-line re-read should never be a paragraph


def read_printed(path, threshold, use_vlm):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = out_dir / f"{path.stem}_denoise.png"
    cv2.imwrite(str(clean), denoise_adaptive(img))

    words = ocr_with_confidence(clean)
    if not words:
        return "", 0
    from hybrid import group_lines  # imported here so torch loads only if needed

    pieces, sent, vlm = [], 0, None
    for line in group_lines(words):
        if line["conf"] >= threshold or not use_vlm:
            pieces.append(line["text"])
            continue
        if vlm is None:
            from hybrid import LocalVLM
            from PIL import Image
            vlm = LocalVLM()
            page = Image.open(clean).convert("RGB")
        x0, y0, x1, y1 = line["box"]
        crop = page.crop((max(x0 - 10, 0), max(y0 - 10, 0),
                          min(x1 + 10, page.width), min(y1 + 10, page.height)))
        answer = vlm.read(crop, 512, max_new_tokens=40)
        sent += 1
        # Guard: keep Tesseract's text if the model's answer is far too long
        if len(answer) > 2 * max(len(line["text"]), 10):
            pieces.append(line["text"])
        else:
            pieces.append(answer)
    return "\n".join(pieces), sent


def read_handwriting(path, threshold, smear, blue):
    from PIL import Image
    from hybrid import LocalVLM
    from lines import find_lines
    from pipeline import tesseract_line

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    boxes = find_lines(img, smear=smear, blue=blue)
    print(f"Detected {len(boxes)} lines")

    vlm, pieces, sent = LocalVLM(), [], 0
    for x, y, w, h in boxes:
        crop = img[max(y - 10, 0):y + h + 10, max(x - 10, 0):x + w + 10]
        text, conf = tesseract_line(crop)
        if text and conf >= threshold:
            pieces.append(text)
            continue
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        answer = vlm.read(pil, 512, max_new_tokens=40)
        sent += 1
        pieces.append(text if len(answer) > MAX_VLM_CHARS else answer)
    return "\n".join(pieces), sent


def main():
    parser = argparse.ArgumentParser(description="Offline OCR: Tesseract + local VLM")
    parser.add_argument("image", type=Path)
    parser.add_argument("--handwriting", action="store_true",
                        help="detect text lines first (use for handwritten pages)")
    parser.add_argument("--blue", action="store_true",
                        help="handwriting mode: keep only blue ink")
    parser.add_argument("--smear", type=int, default=15)
    parser.add_argument("--threshold", type=float, default=50.0)
    parser.add_argument("--no-vlm", action="store_true",
                        help="printed mode: skip the VLM fallback")
    args = parser.parse_args()

    start = time.time()
    if args.handwriting:
        text, sent = read_handwriting(args.image, args.threshold,
                                      args.smear, args.blue)
    else:
        text, sent = read_printed(args.image, args.threshold, not args.no_vlm)

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    out_file = out / f"{args.image.stem}_ocr.txt"
    out_file.write_text(text + "\n", encoding="utf-8")

    print("\n" + text + "\n")
    print(f"Lines sent to the VLM: {sent}")
    print(f"Time: {time.time() - start:.1f} s")
    print("Saved", out_file)


if __name__ == "__main__":
    main()