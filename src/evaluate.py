import argparse
import json
from pathlib import Path


def normalize(text):
    text = text.lower()
    for curly, straight in [("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"')]:
        text = text.replace(curly, straight)
    return " ".join(text.split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i]
        for j, y in enumerate(b, start=1):
            cost = 0 if x == y else 1
            curr.append(min(prev[j] + 1,          # delete
                            curr[j - 1] + 1,      # insert
                            prev[j - 1] + cost))  # substitute or match
        prev = curr
    return prev[-1]


def load_hypothesis(name):
    # OCR output is either a JSON word list or a plain text file
    json_path = Path("outputs") / f"{name}.json"
    txt_path = Path("outputs") / f"{name}.txt"
    if json_path.exists():
        words = json.loads(json_path.read_text(encoding="utf-8"))
        return normalize(" ".join(w["text"] for w in words))
    return normalize(txt_path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Compute CER and WER")
    parser.add_argument("name", help="file name without extension, e.g. sample")
    parser.add_argument("--full", action="store_true",
                        help="reference covers the whole document")
    args = parser.parse_args()

    gt_path = Path("data/ground_truth") / f"{args.name}.txt"
    ref = normalize(gt_path.read_text(encoding="utf-8"))
    hyp = load_hypothesis(args.name)

    if not args.full:
        # Temporary shortcut: cut the OCR text after the last word of the reference
        last_word = ref.split()[-1]
        pos = hyp.find(last_word)
        if pos != -1:
            hyp = hyp[:pos + len(last_word)]

    cer = edit_distance(ref, hyp) / len(ref)
    wer = edit_distance(ref.split(), hyp.split()) / len(ref.split())

    print("REF:", ref)
    print("HYP:", hyp)
    print(f"CER: {cer:.2%}")
    print(f"WER: {wer:.2%}")


if __name__ == "__main__":
    main()