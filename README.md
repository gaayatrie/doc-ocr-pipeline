# doc-ocr-pipeline

An offline OCR pipeline for confidential industrial documents (inspection reports, handwritten notes, P&IDs). Everything runs locally, with no external API calls.

## Status
Work in progress. Currently implemented:
- Tesseract baseline with per-word confidence
- CER/WER evaluation script
- Preprocessing experiments (inversion, Otsu binarization)
- Page segmentation mode (psm) comparison on a table image
- Grid-line removal for tables
- Deskew (Hough-line angle estimate) and - Manual-corner perspective correction
- Adaptive thresholding
- Local VLM (SmolVLM-256M) tested on handwritten line crops
- Hybrid Tesseract + local VLM fallback (experimental)

Planned: deskew, denoise, a confidence-guided fallback to a small local vision-language model, a ~100-document evaluation, and a CLI or Streamlit interface.

## Privacy by design
Test documents (`data/`) and OCR outputs (`outputs/`) are excluded from version control through `.gitignore`. No document data is ever committed or sent to an external service.

## Setup (Windows)
1. Install Tesseract (UB Mannheim build) with English language data.
2. Create the environment and install dependencies:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
3. In `src/ocr_baseline.py`, set `pytesseract.pytesseract.tesseract_cmd` to your `tesseract.exe` path if it is not on PATH.
4. To install PyTorch use install torch --index-url https://download.pytorch.org/whl/cpu and pip install transformers.

## Usage
```
python src\ocr_baseline.py data\raw\sample.png
python src\ocr_baseline.py data\raw\table_01.png --psm 6
python src\preprocess.py data\raw\table_01.png --op binary
python src\evaluate.py sample
python src\evaluate.py table_01 --full
python src\preprocess.py data\raw\table_01.png --op nolines
python src\preprocess.py data\raw\angled_01.jpg --op deskew
python src\perspective.py data\raw\angled_01.jpg
python src\preprocess.py data\raw\dim_01.jpg --op adaptive
python src\vlm_test.py data\raw\hw_line3.jpg
python src\hybrid.py data\raw\hw_line1.jpg --psm 7 --threshold 40
python src\pipeline.py data\raw\handwritten_01.jpg --smear 15 --blue

```

## Evaluation method
- Ground truth is transcribed manually into `data/ground_truth/<name>.txt`.
- Text is lowercased, curly quotes are normalized, and whitespace is collapsed before comparison.
- CER and WER are computed with Levenshtein edit distance divided by reference length.
- Some rows score only the first few lines of a page (shown as "3 lines"). Partial scores can hide errors elsewhere on the page. Rows marked "whole" use full-page ground truth (`--full`).

## Results log
| Image | Method | Scope | CER | WER |
|---|---|---|---|---|
| sample.png | Tesseract, psm 3 | 3 lines | 3.15% | 20.00% |
| sample.png | Tesseract + invert, psm 3 | 3 lines | 2.36% | 12.00% |
| angled_01.jpg | Tesseract, psm 3 | 3 lines | 42.22% | 50.00% |
| angled_01.jpg | Tesseract + deskew v1 (min-area rect), psm 3 | 4 lines | 450.98%* | 706.67%* |
| angled_01.jpg | Tesseract + deskew v2 (Hough lines), psm 3 | 3 lines | 34.44% | 58.33% |
| angled_01.jpg | Tesseract + manual perspective warp, psm 3 | 3 lines | 0.00% | 0.00% |
| dim_01.jpg | Tesseract, psm 3 | 3 lines | 4.35% | 20.00% |
| table_01.png | Tesseract, psm 3 | whole | 35.59% | 50.00% |
| table_01.png | Tesseract, psm 6 | whole | 33.33% | 48.33% |
| table_01.png | Tesseract, psm 11 | whole | 41.81% | 55.00% |
| table_01.png | Tesseract + Otsu binarization, psm 3 | whole | 40.11% | 50.00% |
| table_01.png | Tesseract + line removal v1, psm 3 | whole | 28.25% | 71.67% |
| table_01.png | Tesseract + line removal v2 (dilated), psm 3 | whole | 9.60% | 38.33% |
| handwritten_01.jpg | Tesseract, psm 3 | whole | 97.10% | 100.00% |
| dim_01.jpg | Tesseract, psm 3 | whole | 58.21% | 79.28% |
| dim_01.jpg | Tesseract + adaptive threshold (41, 15), psm 3 | whole | 18.86% | 63.06% |
| handwritten_01 line crops (5) | Tesseract, psm 7 | 5 lines, pooled | 93.85% | 107.14% |
| handwritten_01 line crops (5) | SmolVLM-256M-Instruct (CPU) | 5 lines, pooled | 20.00% | 57.14% |
| handwritten_01 line crops (5) | Hybrid v1 (Tesseract + SmolVLM, threshold 70), psm 7 | 5 lines, pooled | 56.92% | 85.71% |
| dim_01.jpg (adaptive) | Hybrid v1 (threshold 70, no output check) | whole | 243.01% | 322.52% |
| dim_01.jpg (adaptive) | Hybrid v2 (threshold 70, length guard) | whole | 28.09% | 68.47% |
| dim_01.jpg (adaptive) | Hybrid v2 (threshold 40, length guard) | whole | 19.54% | 63.96% |
| handwritten_01 line crops (5) | Hybrid v2 (threshold 70, length guard), psm 7 | 5 lines, pooled | 30.77% | 71.43% |
| handwritten_01.jpg | Hybrid v2 (threshold 70, length guard) | whole | 97.10% | 100.00% |
| handwritten_01.jpg | Line detector (blue ink) + SmolVLM-256M, all 5 lines sent to VLM | whole | 36.23% | 78.57% |

*Inflated and not a real measurement: the evaluation shortcut failed to trim the OCR text, so the comparison covers the whole page. This early deskew rotated the page about 90 degrees and is kept only as a record of a failed attempt. The other angled_01 rows are scored on a shared 3-line reference (heading, title, first code line), so they are comparable with each other. Line numbers in the grey gutter are not in that reference.

## Findings so far
- Clean printed text: 93.5 mean confidence, with errors limited to a drop cap and missing spaces.
- Inversion improved the first 3 lines of the light-on-dark page (WER 20% to 12%) but introduced a new error elsewhere on the page.
- Dim photo: the first 3 lines scored well, but 14 words elsewhere on the page scored below 60 confidence, so full-page ground truth is needed.
- Table: a whole column was missed while mean confidence still read 84.9. Confidence only scores detected text.
- Table: changing the page segmentation mode (psm 6, 11) and Otsu binarization did not recover the Amps column, ruling out layout and contrast. Removing the grid lines did: CER fell from 35.59% to 9.60%. WER is still 38.33%, partly because missing spaces ("1a" vs "1 a") count as whole-word errors, and dilating the line mask damaged some header letters.
- Angled photo (scored on a shared 3-line reference): the heading lines were read in the wrong order (baseline CER 42.22%, WER 50.00%). Deskew alone gave a small CER gain but a worse WER (58.33%). Perspective correction with four manually chosen corners reached CER 0.00% and WER 0.00%, confirming perspective distortion as the main cause. Only the first 3 lines are scored, and the code lines below still contain errors. An earlier deskew that estimated the angle from all ink pixels rotated the page about 90 degrees and made OCR worse.
- Handwriting: Tesseract failed (CER 97%), which is the target case for the VLM fallback.
- Dim photo: the 3-line score (CER 4.35%) hid the problem. On the full page the baseline scored CER 58.21%, WER 79.28%, because the shadow band erased much of the code. Mean confidence still read 69.6.Adaptive thresholding recovered it (CER 18.86%, WER 63.06%); remaining errors are mostly digit/letter confusions. Parameters are untuned.
- Handwriting (5 hand-cropped lines, one writer): Tesseract found nothing on three lines and garbage on two (pooled CER 93.85%), while SmolVLM-256M on CPU reached pooled CER 20.00%, WER 57.14%, in about 12 to 14 s per line. Tesseract's confidence was low (8 to 26) or absent on these lines, which supports using it as the routing signal. The VLM still failed on one line, and crops were chosen by hand.
- Hybrid fallback (SmolVLM-256M): without an output check, it made the printed page far worse (CER 18.86% to 243.01%) because it invented text for crops. A length guard cut that to 28.09%, and a lower threshold (40) gave 19.54%, still no better than Tesseract alone. The VLM only helped on handwriting, where Tesseract found nothing or garbage (confidence below about 30). The threshold and guard are untuned and tested on one page.
- Hybrid on the full handwritten page matched Tesseract alone (CER 97.10%), because Tesseract detected only 2 regions and the VLM described both instead of transcribing them. The fallback can only re-read regions Tesseract detects, so a Tesseract-independent text-line detector is needed.
- Full-page handwriting: a Tesseract-independent line detector (blue-ink colour mask, horizontal smear) feeding crops to SmolVLM-256M took the page from CER 97.10% to 36.23% (WER 100.00% to 78.57%), at about 19 s per line on a 2-core CPU. Tesseract contributed no text on this page. The detector only works for blue ink on grey ruled paper and was tuned on one photo.

## Limitations
-One image per document type so far, so results are indicative only. Ground truth was transcribed by a single person.
-The 3-line reference for angled_01 was chosen after inspecting outputs, so its scores are indicative only.