# Batch PDF Casualty Extractor

A simple Streamlit application to **batch-extract fatalities and injured counts** from accident investigation reports (PDF) using the OpenAI GPT API.

The app is designed for **text-selectable PDFs** and works directly on documents stored in the same GitHub repository.

---

## What this app does

- Scans a folder of PDF accident reports (default: `./2024/`)
- Extracts text per page from each PDF
- Selects only pages likely to contain casualty information (keyword-based)
- Uses OpenAI GPT to extract:
  - total fatalities
  - total injured
  - short evidence snippets
  - confidence level
- Caches results to avoid repeated API calls
- Outputs results as a downloadable CSV

This is intended as a **data extraction aid**, not a replacement for human verification.

---

## Requirements

- Python 3.9+
- Text-selectable PDFs (not scanned images)
- OpenAI API key

---

## Installation (local)

Clone the repository:

```bash
git clone https://github.com/strpws/batch-pdf-extractor.git
cd batch-pdf-extractor
