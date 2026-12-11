import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForImageTextToText

from ocr_baseline import ocr_with_confidence

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
PROMPT = "Transcribe all the text in this image exactly."


class LocalVLM:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.float32)

    def read(self, image, max_side=512, max_new_tokens=100):
        image = image.copy()
        image.thumbnail((max_side, max_side))
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": PROMPT},
        ]}]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image],
                                return_tensors="pt", do_image_splitting=False)
        with torch.no_grad():
            output = self.model.generate(**inputs,
                                         max_new_tokens=max_new_tokens)
        text = self.processor.batch_decode(output, skip_special_tokens=True)[0]
        return text.split("Assistant:")[-1].strip().strip('"').strip()


def group_lines(words):
    # Tesseract tags every word with (block, paragraph, line); group on that
    lines = {}
    for w in words:
        lines.setdefault(tuple(w["line"]), []).append(w)
    result = []
    for ws in lines.values():
        x0 = min(w["bbox"][0] for w in ws)
        y0 = min(w["bbox"][1] for w in ws)
        x1 = max(w["bbox"][0] + w["bbox"][2] for w in ws)
        y1 = max(w["bbox"][1] + w["bbox"][3] for w in ws)
        result.append({
            "text": " ".join(w["text"] for w in ws),
            "conf": sum(w["conf"] for w in ws) / len(ws),
            "box": (x0, y0, x1, y1),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description="Tesseract + local VLM fallback")
    parser.add_argument("image", type=Path)
    parser.add_argument("--psm", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--pad", type=int, default=10)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--no-guard", action="store_true",
                        help="accept VLM output even if it is far too long")
    args = parser.parse_args()

    start = time.time()
    # exif_transpose applies the phone's rotation flag, as OpenCV does
    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    words = ocr_with_confidence(args.image, psm=args.psm)

    vlm = None
    results = []
    sent = 0
    rejected = 0

    if not words:
        print("Tesseract found nothing: sending the whole image to the VLM")
        vlm = LocalVLM()
        text = vlm.read(image, args.max_side)
        results.append({"text": text, "source": "vlm (nothing detected)"})
        sent = 1
    else:
        lines = group_lines(words)
        for line in lines:
            if line["conf"] >= args.threshold:
                results.append({"text": line["text"], "source": "tesseract",
                                "conf": round(line["conf"], 1)})
                continue
            if vlm is None:
                vlm = LocalVLM()
            x0, y0, x1, y1 = line["box"]
            crop = image.crop((max(x0 - args.pad, 0), max(y0 - args.pad, 0),
                               min(x1 + args.pad, image.width),
                               min(y1 + args.pad, image.height)))
            text = vlm.read(crop, args.max_side, max_new_tokens=40)
            sent += 1
            # Guard: a re-read of one line should not be far longer than it
            limit = 2 * max(len(line["text"]), 10)
            if not args.no_guard and len(text) > limit:
                rejected += 1
                print(f'conf {line["conf"]:5.1f}: REJECTED "{text[:40]}..."')
                results.append({"text": line["text"],
                                "source": "tesseract (vlm rejected)",
                                "conf": round(line["conf"], 1)})
                continue
            print(f'conf {line["conf"]:5.1f}: "{line["text"]}" -> "{text}"')
            results.append({"text": text, "source": "vlm",
                            "tesseract_text": line["text"],
                            "conf": round(line["conf"], 1)})

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.image.stem}_hybrid.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Lines: {len(results)}, sent to VLM: {sent}, rejected: {rejected}")
    print(f"Time: {time.time() - start:.1f} s")
    print("Saved", out_file)


if __name__ == "__main__":
    main()