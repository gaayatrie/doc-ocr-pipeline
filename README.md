# doc-ocr-pipeline

An offline OCR pipeline for confidential documents (inspection reports, handwritten notes, tables). Everything runs on the local machine: no cloud services and no API calls at inference time. It combines OpenCV preprocessing, Tesseract with per-word confidence, and a small on-device vision-language model (SmolVLM-256M) that re-reads lines Tesseract is unsure about. It was built and measured on a 4 GB RAM, 2-core, CPU-only laptop.

## Privacy by design
- Test documents (`data/`) and OCR outputs (`outputs/`) are excluded from git through `.gitignore`. No document is ever committed.
- All recognition runs locally. The only network access is a one-time download of the VLM weights from Hugging Face on first use; after that the model runs offline from the local cache.

## What it does
1. **Preprocess** the image (denoise, then local adaptive threshold; other operations are available).
2. **Tesseract** reads it and reports a confidence for every word.
3. Lines with **low confidence** (or no text at all) are cropped and re-read by a **local VLM**. An output-length guard rejects model answers that are far longer than the line they replace.
4. For handwriting, a **text-line detector** finds the lines first, because Tesseract often detects nothing on handwriting.

## Setup (Windows, tested on Python 3.11, Tesseract 5.5.3)
1. Install Tesseract (UB Mannheim build) with English language data.
2. In `src/ocr_baseline.py`, set `pytesseract.pytesseract.tesseract_cmd` to the full path of your `tesseract.exe`.
3. Create the environment and install dependencies. The CPU-only PyTorch build goes in first:
```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Versions used: torch 2.15.0 (CPU), transformers 5.25.0.

## Usage
```
python src\ocr_cli.py data\raw\page.png                       # printed page
python src\ocr_cli.py data\raw\page.png --no-vlm              # printed page, skip the VLM
python src\ocr_cli.py data\raw\note.jpg --handwriting --blue  # handwriting, blue ink on ruled paper
python src\make_dataset.py                                    # generate the synthetic test set
python src\batch_eval.py --methods tesseract adaptive denoise --split test
python src\evaluate.py <name> --full                          # score one output against data/ground_truth/<name>.txt
python src\preprocess.py data\raw\page.png --op denoise       # ops: invert, binary, nolines, deskew, adaptive, denoise
python src\perspective.py data\raw\photo.jpg                  # click 4 corners to flatten a photographed page
```

## Evaluation method
- CER and WER use Levenshtein edit distance divided by reference length. Group figures are pooled (total edits over total reference length), not averaged per page.
- Text is lowercased, curly quotes are normalised and whitespace is collapsed before comparison.
- Ground truth for real photos was transcribed by hand. Ground truth for synthetic pages is the exact text the generator drew.
- Synthetic pages are tagged `tune` or `test` in `data/manifest.json`. Settings were chosen on `tune` pages and each reported synthetic result below is from the `test` half.

## Dataset
- **Synthetic:** 30 inspection-report pages from `src/make_dataset.py` (fixed seed): 10 clean, 10 medium (small tilt, blur, noise), 10 hard (larger tilt, shadow band, reduced contrast, blur, noise). The noise is simulated Gaussian noise.
- **Real photos:** one printed page photographed in dim light with a shadow, one angled photo of a printed page, one table screenshot, one handwritten page, and one clean book page. One image of each kind.

## Results

### Synthetic pages (5 held-out pages per level)
| Level | Tesseract alone | Adaptive threshold | Denoise + adaptive threshold |
|---|---|---|---|
| clean | 0.56% CER / 2.16% WER | 0.56% / 2.16% | 0.06% / 0.43% |
| medium | 0.30% / 2.58% | 54.45% / 81.55% | 0.43% / 2.58% |
| hard | 53.80% / 66.81% | 89.91% / 96.07% | 0.24% / 1.31% |
| all 15 | 18.32% / 23.63% | 48.54% / 59.80% | 0.24% / 1.44% |

On the 5 hard `tune` pages the VLM fallback sent 0 lines to the model after denoising, so the hybrid equalled denoised Tesseract (0.98% CER, 6.49% WER).

### Real photos
| Image | Method | Scope | CER | WER |
|---|---|---|---|---|
| dim_01 (shadow) | Tesseract | whole page | 58.21% | 79.28% |
| dim_01 | Adaptive threshold | whole page | 18.86% | 63.06% |
| dim_01 | Denoise + adaptive threshold | whole page | 19.81% | 56.76% |
| table_01 | Tesseract, psm 3 | whole | 35.59% | 50.00% |
| table_01 | Tesseract, psm 6 | whole | 33.33% | 48.33% |
| table_01 | Tesseract, psm 11 | whole | 41.81% | 55.00% |
| table_01 | Otsu binarization | whole | 40.11% | 50.00% |
| table_01 | Grid-line removal v1 | whole | 28.25% | 71.67% |
| table_01 | Grid-line removal v2 (dilated mask) | whole | 9.60% | 38.33% |
| angled_01 | Tesseract | 3 lines | 42.22% | 50.00% |
| angled_01 | Deskew (Hough-line angle) | 3 lines | 34.44% | 58.33% |
| angled_01 | Perspective warp (4 hand-picked corners) | 3 lines | 0.00% | 0.00% |
| sample.png (light text on dark) | Tesseract | 3 lines | 3.15% | 20.00% |
| sample.png | Inversion | 3 lines | 2.36% | 12.00% |
| handwritten_01 | Tesseract | whole | 97.10% | 100.00% |
| handwritten_01 | Tesseract boxes + VLM fallback | whole | 97.10% | 100.00% |
| handwritten_01 | Line detector + VLM (all 5 lines) | whole | 36.23% | 78.57% |

### Handwriting, 5 hand-cropped lines (pooled)
| Method | CER | WER |
|---|---|---|
| Tesseract, psm 7 | 93.85% | 107.14% |
| SmolVLM-256M alone | 20.00% | 57.14% |
| Hybrid, no output guard | 56.92% | 85.71% |
| Hybrid, output-length guard | 30.77% | 71.43% |

### VLM fallback on a printed photo (dim_01, adaptive images)
| Method | CER | WER |
|---|---|---|
| Tesseract alone | 18.86% | 63.06% |
| Hybrid, threshold 70, no guard | 243.01% | 322.52% |
| Hybrid, threshold 70, length guard | 28.09% | 68.47% |
| Hybrid, threshold 40, length guard | 19.54% | 63.96% |

## Findings
- **Preprocessing choice matters more than model size on printed pages.** Plain adaptive thresholding turned speckle noise into ink and made synthetic hard pages worse (89.91% CER); blurring first fixed it (0.24%). On the real shadowed photo, adaptive thresholding cut CER from 58.21% to about 19%.
- **Failures can hide behind good confidence.** The table scored 84.9 mean confidence while a whole column was missing, because confidence only scores text that was detected. Page segmentation modes (psm 6, 11) and binarization did not recover it; removing the grid lines did (CER 35.59% to 9.60%).
- **Perspective was the real cause on the angled photo.** A rotation-only deskew gave a small CER gain but a worse WER; flattening the page with a perspective warp read the three scored lines perfectly.
- **The VLM only helps where Tesseract is very poor.** On handwriting, Tesseract found nothing or garbage (CER 93.85%); the 256M VLM reached 20.00% on hand-cropped lines. On printed pages it invented text (descriptions, LaTeX, loops) until an output-length guard was added, and even then it did not beat Tesseract.
- **The fallback can only re-read regions that something detects.** On a full handwritten page, Tesseract found 2 words, so the hybrid matched Tesseract alone. A separate text-line detector was needed.
- **Cost on a 2-core CPU:** about 12 to 20 s per VLM line, roughly 80 s for a five-line page. Printed pages that need no fallback take about 20 s.

## Limitations
- Most real-photo results are one image per case, so they show the method works, not how often.
- The synthetic noise is Gaussian noise that a blur is designed to remove, so its gains may not carry over to real photos. On the one real shadowed photo, denoising added nothing over plain adaptive thresholding.
- The perspective warp uses four hand-picked corners. It is semi-automatic.
- The handwriting line detector separates blue ink from grey ruled lines, so it only works for blue ink on ruled paper. It was tuned on the one page it is scored on.
- The angled_01 reference (3 lines) was chosen after inspecting outputs, and scores on partial references can hide errors elsewhere on the page.
- The confidence threshold (50) and output-length guard (40 characters) are hand-chosen and lightly tuned.
- The handwriting result comes from one page by one writer.