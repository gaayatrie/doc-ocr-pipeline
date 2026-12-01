# doc-ocr-pipeline

An offline OCR pipeline for confidential industrial documents (inspection reports, handwritten notes, P&IDs). Everything runs locally, with no external API calls.

## Status
Work in progress. Currently implemented:
- Tesseract baseline with per-word confidence
- CER/WER evaluation script
- Preprocessing experiments (inversion, Otsu binarization)
- Page segmentation mode (psm) comparison on a table image
- Grid-line removal for tables
- Deskew (Hough-line angle estimate)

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

## Usage
```
python src\ocr_baseline.py data\raw\sample.png
python src\ocr_baseline.py data\raw\table_01.png --psm 6
python src\preprocess.py data\raw\table_01.png --op binary
python src\evaluate.py sample
python src\evaluate.py table_01 --full
python src\preprocess.py data\raw\table_01.png --op nolines
python src\preprocess.py data\raw\angled_01.jpg --op deskew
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
| angled_01.jpg | Tesseract, psm 3 | 4 lines | 40.20% | 46.67% |
| dim_01.jpg | Tesseract, psm 3 | 3 lines | 4.35% | 20.00% |
| table_01.png | Tesseract, psm 3 | whole | 35.59% | 50.00% |
| table_01.png | Tesseract, psm 6 | whole | 33.33% | 48.33% |
| table_01.png | Tesseract, psm 11 | whole | 41.81% | 55.00% |
| table_01.png | Tesseract + Otsu binarization, psm 3 | whole | 40.11% | 50.00% |
| handwritten_01.jpg | Tesseract, psm 3 | whole | 97.10% | 100.00% |
| table_01.png | Tesseract + line removal v1, psm 3 | whole | 28.25% | 71.67% |
| table_01.png | Tesseract + line removal v2 (dilated), psm 3 | whole | 9.60% | 38.33% |
| angled_01.jpg | Tesseract + deskew v1 (min-area rect), psm 3 | 4 lines | 450.98%* | 706.67%* |
| angled_01.jpg | Tesseract + deskew v1 (min-area rect), psm 3 | 4 lines | 450.98%* | 706.67%* |
| angled_01.jpg | Tesseract + deskew v2 (Hough lines), psm 3 | 4 lines | 33.33% | 46.67% |
*Inflated: the evaluation shortcut failed to trim the OCR text, so the comparison covers the whole page.

## Findings so far
- Clean printed text: 93.5 mean confidence, with errors limited to a drop cap and missing spaces.
- Inversion improved the first 3 lines of the light-on-dark page (WER 20% to 12%) but introduced a new error elsewhere on the page.
- Angled photo: words were read correctly but in the wrong order (WER 46.67%), which motivates deskew.
- Dim photo: the first 3 lines scored well, but 14 words elsewhere on the page scored below 60 confidence, so full-page ground truth is needed.
- Table: a whole column was missed while mean confidence still read 84.9. Confidence only scores detected text.
- Table: changing the page segmentation mode (psm 6, 11) and Otsu binarization did not recover the Amps column, ruling out layout and contrast. Removing the grid lines did: CER fell from 35.59% to 9.60%. WER is still 38.33%, partly because missing spaces ("1a" vs "1 a") count as whole-word errors, and dilating the line mask damaged some header letters.
- Handwriting: Tesseract failed (CER 97%), which is the target case for the VLM fallback.
*Inflated: the evaluation shortcut failed to trim the OCR text, so the comparison covers the whole page.
- Angled photo: a naive deskew (minimum-area rectangle over all ink) rotated the page about 90 degrees and made OCR worse. Estimating the angle from Hough lines gave -1.01 degrees and a small CER gain (40.20% to 33.33%), but WER stayed at 46.67%. Perspective distortion is the suspected remaining cause.

## Limitations
One image per document type so far, so results are indicative only. Ground truth was transcribed by a single person.