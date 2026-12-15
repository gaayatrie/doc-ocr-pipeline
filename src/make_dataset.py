import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [r"C:\Windows\Fonts\arial.ttf",
                   r"C:\Windows\Fonts\times.ttf",
                   r"C:\Windows\Fonts\cour.ttf"]
EQUIPMENT = ["Pump", "Valve", "Heat Exchanger", "Compressor",
             "Pressure Vessel", "Storage Tank"]
LOCATIONS = ["Unit 3, Pump House", "Unit 1, Boiler Area", "Tank Farm B",
             "Compressor Station 2", "Unit 5, Cooling Tower"]
INSPECTORS = ["R. Sharma", "A. Menon", "S. Iyer", "K. Rao", "P. Nair"]
REMARKS = ["No leaks observed", "Minor corrosion on flange",
           "Gasket replaced during inspection", "Bearing noise above normal",
           "Insulation damaged near inlet", "Paint coating worn at base"]
READINGS = [("Pressure", "bar", 5, 40), ("Temperature", "C", 40, 180),
            ("Vibration", "mm/s", 1, 9), ("Flow rate", "m3/h", 20, 300)]


def make_text(rng):
    tag = f"{rng.choice('PVEKT')}-{rng.randint(100, 999)}{rng.choice('ABC')}"
    lines = [
        "INSPECTION REPORT",
        f"Report No: IR-2026-{rng.randint(1000, 9999)}",
        f"Date: {rng.randint(1, 28):02d}-{rng.randint(1, 12):02d}-2026",
        f"Equipment: {rng.choice(EQUIPMENT)} {tag}",
        f"Location: {rng.choice(LOCATIONS)}",
        f"Inspector: {rng.choice(INSPECTORS)}",
    ]
    for name, unit, lo, hi in READINGS:
        lines.append(f"{name}: {rng.uniform(lo, hi):.1f} {unit}")
    lines.append(f"Thickness reading: {rng.uniform(6, 12):.2f} mm")
    lines.append(f"Status: {rng.choice(['PASS', 'FAIL', 'REPAIR REQUIRED'])}")
    lines.append(f"Remarks: {rng.choice(REMARKS)}")
    lines.append(f"Next inspection due: {rng.randint(1, 28):02d}-"
                 f"{rng.randint(1, 12):02d}-2027")
    return lines


def render(lines, font_path, size=34):
    img = Image.new("L", (1240, 1754), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, size)
    y = 120
    for line in lines:
        draw.text((100, y), line, font=font, fill=20)
        y += 64
    return np.array(img)


def rotate(img, angle):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderValue=255)


def add_shadow(img, rng, strength):
    h, _ = img.shape
    y = np.linspace(0, 1, h)[:, None]
    centre = rng.uniform(0.3, 0.7)
    mask = 1 - strength * np.exp(-((y - centre) / 0.12) ** 2)
    return (img * mask).astype(np.uint8)


def low_contrast(img, scale=0.6, offset=100):
    return (img.astype(np.float32) * scale + offset).astype(np.uint8)


def add_noise(img, sigma, seed):
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def degrade(img, level, rng, seed):
    if level == "clean":
        return img
    if level == "medium":
        img = rotate(img, rng.uniform(-3, 3))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        return add_noise(img, 12, seed)
    img = rotate(img, rng.uniform(-5, 5))
    img = add_shadow(img, rng, 0.35)
    img = low_contrast(img, 0.6, 100)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return add_noise(img, 12, seed)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic reports")
    parser.add_argument("--per-level", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fonts = [f for f in FONT_CANDIDATES if Path(f).exists()]
    if not fonts:
        raise FileNotFoundError("None of the Windows fonts were found")

    rng = random.Random(args.seed)
    raw = Path("data/raw")
    gt = Path("data/ground_truth")
    raw.mkdir(parents=True, exist_ok=True)
    gt.mkdir(parents=True, exist_ok=True)

    manifest = []
    for level in ["clean", "medium", "hard"]:
        for i in range(1, args.per_level + 1):
            name = f"syn_{level}_{i:02d}"
            lines = make_text(rng)
            img = render(lines, rng.choice(fonts))
            img = degrade(img, level, rng, rng.randint(0, 10**6))
            cv2.imwrite(str(raw / f"{name}.png"), img)
            (gt / f"{name}.txt").write_text("\n".join(lines) + "\n",
                                            encoding="utf-8")
            manifest.append({"name": name, "level": level,
                             "split": "tune" if i % 2 == 0 else "test"})

    Path("data/manifest.json").write_text(json.dumps(manifest, indent=2),
                                          encoding="utf-8")
    print(f"Wrote {len(manifest)} documents")


if __name__ == "__main__":
    main()