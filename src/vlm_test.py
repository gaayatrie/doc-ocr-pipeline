import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_PROMPT = "Transcribe all the text in this image exactly."


def main():
    parser = argparse.ArgumentParser(description="Run the local VLM on one image")
    parser.add_argument("image", type=Path)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    # Shrink the image: fewer pixels means less memory and faster inference
    image = Image.open(args.image).convert("RGB")
    image.thumbnail((args.max_side, args.max_side))

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.float32)

    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": args.prompt},
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt",
                       do_image_splitting=False)

    start = time.time()
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=100)
    text = processor.batch_decode(output, skip_special_tokens=True)[0]
    text = text.split("Assistant:")[-1].strip().strip('"').strip()

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.image.stem}_vlm.json"
    out_file.write_text(json.dumps([{"text": text}], indent=2), encoding="utf-8")

    print(text)
    print(f"Time: {time.time() - start:.1f} s")
    print("Saved", out_file)


if __name__ == "__main__":
    main()