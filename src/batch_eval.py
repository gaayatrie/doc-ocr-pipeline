import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from evaluate import edit_distance, normalize
from ocr_baseline import ocr_with_confidence
from preprocess import adaptive_binary, denoise_adaptive

LEVELS = ["clean", "medium", "hard"]
PREP = {"adaptive": adaptive_binary, "denoise": denoise_adaptive}


def score(ref, hyp):
    return (edit_distance(ref, hyp), len(ref),
            edit_distance(ref.split(), hyp.split()), len(ref.split()))


def run_hybrid(words, image_path, vlm, threshold, pad=10):
    # Imported here so Tesseract-only runs never load torch
    from PIL import Image, ImageOps
    from hybrid import group_lines

    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    pieces, sent = [], 0
    for line in group_lines(words):
        if line["conf"] >= threshold:
            pieces.append(line["text"])
            continue
        x0, y0, x1, y1 = line["box"]
        crop = image.crop((max(x0 - pad, 0), max(y0 - pad, 0),
                           min(x1 + pad, image.width),
                           min(y1 + pad, image.height)))
        answer = vlm.read(crop, 512, max_new_tokens=40)
        sent += 1
        # Length guard: a one-line re-read must not be far longer than the line
        if len(answer) > 2 * max(len(line["text"]), 10):
            pieces.append(line["text"])
        else:
            pieces.append(answer)
    return " ".join(pieces), sent


def main():
    parser = argparse.ArgumentParser(description="Batch evaluation")
    parser.add_argument("--methods", nargs="+",
                        default=["tesseract", "adaptive"],
                        choices=["tesseract", "adaptive", "denoise", "hybrid"])
    parser.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    parser.add_argument("--split", default="all",
                        choices=["all", "tune", "test"])
    parser.add_argument("--threshold", type=float, default=40.0)
    parser.add_argument("--hybrid-base", default="raw",
                        choices=["raw", "adaptive", "denoise"],
                        help="image the hybrid reads with Tesseract first")
    parser.add_argument("--limit", type=int, default=0,
                        help="max documents per level (0 = all)")
    args = parser.parse_args()

    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    docs = [d for d in manifest if d["level"] in args.levels
            and (args.split == "all" or d["split"] == args.split)]
    if args.limit:
        counts, kept = {}, []
        for d in docs:
            counts[d["level"]] = counts.get(d["level"], 0) + 1
            if counts[d["level"]] <= args.limit:
                kept.append(d)
        docs = kept

    vlm = None
    if "hybrid" in args.methods:
        from hybrid import LocalVLM
        vlm = LocalVLM()

    needed = {m for m in args.methods if m in PREP}
    if "hybrid" in args.methods and args.hybrid_base != "raw":
        needed.add(args.hybrid_base)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    totals, per_doc = {}, []
    start = time.time()

    for n, d in enumerate(docs, start=1):
        name = d["name"]
        raw = Path("data/raw") / f"{name}.png"
        ref = normalize(Path("data/ground_truth", f"{name}.txt")
                        .read_text(encoding="utf-8"))
        img = cv2.imread(str(raw))

        # Write each preprocessed image once
        paths = {}
        for prep in needed:
            p = Path("data/processed") / f"{name}_{prep}.png"
            cv2.imwrite(str(p), PREP[prep](img))
            paths[prep] = p

        for method in args.methods:
            sent = 0
            if method == "tesseract":
                words = ocr_with_confidence(raw)
                hyp = normalize(" ".join(w["text"] for w in words))
            elif method in PREP:
                words = ocr_with_confidence(paths[method])
                hyp = normalize(" ".join(w["text"] for w in words))
            else:
                base = raw if args.hybrid_base == "raw" else paths[args.hybrid_base]
                words = ocr_with_confidence(base)
                text, sent = run_hybrid(words, base, vlm, args.threshold)
                hyp = normalize(text)

            ce, cn, we, wn = score(ref, hyp)
            per_doc.append([name, d["level"], d["split"], method,
                            round(ce / cn * 100, 2), round(we / wn * 100, 2),
                            sent])
            for level in (d["level"], "all"):
                t = totals.setdefault((method, level, d["split"]),
                                      [0, 0, 0, 0, 0, 0])
                t[0] += ce; t[1] += cn; t[2] += we; t[3] += wn
                t[4] += 1; t[5] += sent
        print(f"[{n}/{len(docs)}] {name} done ({time.time() - start:.0f} s)")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    with open(out / "batch_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "level", "split", "method", "cer", "wer", "vlm_lines"])
        w.writerows(per_doc)

    print("\n| Method | Level | Split | Docs | CER | WER | VLM lines |")
    print("|---|---|---|---|---|---|---|")
    order = LEVELS + ["all"]
    for (method, level, split), t in sorted(
            totals.items(), key=lambda kv: (order.index(kv[0][1]), kv[0][2], kv[0][0])):
        print(f"| {method} | {level} | {split} | {t[4]} | "
              f"{t[0] / t[1] * 100:.2f}% | {t[2] / t[3] * 100:.2f}% | {t[5]} |")
    print(f"\nTotal time: {time.time() - start:.0f} s")
    print("Per-document results saved to outputs\\batch_results.csv")


if __name__ == "__main__":
    main()