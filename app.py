import os
import re
import json
import time
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from openai import OpenAI


# ----------------------------
# Config
# ----------------------------
DEFAULT_PDF_DIR = "2024"
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_PATH = CACHE_DIR / "casualty_cache.jsonl"

KEYWORDS = [
    # English
    "fatal", "fatalit", "killed", "death", "died", "injur", "casualt", "wound",
    # Indonesian
    "meninggal", "tewas", "korban", "luka", "cedera", "fatalitas",
    # Date-ish hints
    "date", "tanggal", "time", "waktu", "occur", "kejadian"
]

MAX_PAGES_TO_SEND = 12
MAX_CHARS_TO_SEND = 45_000

MODEL_DEFAULT = "gpt-4o-mini"


# ----------------------------
# Helpers
# ----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cache() -> dict:
    cache = {}
    if not CACHE_PATH.exists():
        return cache
    with CACHE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cache[obj["file_hash"]] = obj["result"]
    return cache


def append_cache(file_hash: str, result: dict) -> None:
    with CACHE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"file_hash": file_hash, "result": result}, ensure_ascii=False) + "\n")


def extract_pages_text(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        pages.append((i + 1, text))
    return pages


def select_relevant_pages(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    pat = re.compile("|".join(re.escape(k) for k in KEYWORDS), re.IGNORECASE)
    scored = []
    for page_no, text in pages:
        if not text.strip():
            continue
        hits = len(pat.findall(text))
        if hits > 0:
            scored.append((hits, page_no, text))

    if not scored:
        return pages[: min(3, len(pages))]

    scored.sort(reverse=True, key=lambda x: x[0])
    selected = [(page_no, text) for _, page_no, text in scored[:MAX_PAGES_TO_SEND]]
    selected.sort(key=lambda x: x[0])
    return selected


def build_payload(selected_pages: list[tuple[int, str]]) -> str:
    chunks = []
    total_chars = 0
    for page_no, text in selected_pages:
        block = f"\n\n=== PAGE {page_no} ===\n{text.strip()}"
        if total_chars + len(block) > MAX_CHARS_TO_SEND:
            break
        chunks.append(block)
        total_chars += len(block)
    return "".join(chunks).strip()


def list_pdf_folders(base_dir: Path = Path(".")) -> list[str]:
    """
    Find folders under repo root that contain at least one PDF.
    Returns folder names (relative, e.g. '2024', 'knkt/2024' if you extend it later).
    For now: only top-level folders.
    """
    folders = []
    for p in base_dir.iterdir():
        if p.is_dir() and not p.name.startswith("."):
            if any(p.glob("*.pdf")):
                folders.append(p.name)
    # Sort nicely: numeric folders as years descending, otherwise alphabetical
    def sort_key(name: str):
        return (0, -int(name)) if name.isdigit() else (1, name.lower())
    return sorted(folders, key=sort_key)


# ----------------------------
# Schema
# ----------------------------
CASUALTY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "incident_date": {
            "type": ["string", "null"],
            "description": "Date of the incident/occurrence. Prefer ISO 8601 format YYYY-MM-DD. If unclear/not stated, null."
        },
        "fatalities_total": {
            "type": ["integer", "null"],
            "description": "Total number of people who died/fatalities in the accident described by the report."
        },
        "injured_total": {
            "type": ["integer", "null"],
            "description": "Total number of injured people (non-fatal injuries)."
        },
        "fatalities_reported_as": {
            "type": ["string", "null"],
            "description": "Short phrase exactly as reported (e.g., '2 fatalities', 'no fatalities', 'two occupants died')."
        },
        "injured_reported_as": {
            "type": ["string", "null"],
            "description": "Short phrase exactly as reported."
        },
        "evidence": {
            "type": "array",
            "description": "Up to 3 short snippets that justify the counts/date. Keep each snippet <= 200 chars. Include page number if possible.",
            "items": {"type": "string"},
            "maxItems": 3
        },
        "pages_used": {
            "type": "array",
            "description": "Which PDF page numbers were used as input to extraction.",
            "items": {"type": "integer"}
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"]
        },
        "notes": {
            "type": ["string", "null"],
            "description": "Any ambiguity (e.g., conflicting counts in different sections)."
        }
    },
    "required": [
        "incident_date",
        "fatalities_total",
        "injured_total",
        "fatalities_reported_as",
        "injured_reported_as",
        "evidence",
        "pages_used",
        "confidence",
        "notes",
    ]
}


def call_openai_extract(client: OpenAI, model: str, pdf_text: str, pages_used: list[int], pdf_file_name: str) -> dict:
    system = (
        "You extract key fields from accident reports. "
        "Return ONLY valid JSON matching the provided schema. "
        "Do not guess. If not explicitly stated, use null. "
        "For dates, prefer YYYY-MM-DD. "
        "If 'no fatalities' is stated, fatalities_total=0."
    )

    user = (
        f"PDF file name: {pdf_file_name}\n\n"
        "From the text below, extract:\n"
        "1) incident_date (date of occurrence)\n"
        "2) total fatalities\n"
        "3) total injured\n\n"
        "Text:\n"
        f"{pdf_text}\n"
    )

    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "casualty_extract",
                "schema": CASUALTY_SCHEMA,
                "strict": True
            }
        },
        max_output_tokens=450,
    )

    data = json.loads(resp.output_text)
    data["pages_used"] = pages_used
    return data


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Batch PDF Casualty Extractor 2.0", layout="wide")
st.title("Batch PDF Casualty Extractor (incident date + fatalities + injured)")

st.caption(
    "Reads PDFs from a repo folder, extracts relevant pages, "
    "calls OpenAI Responses API with Structured Outputs, and exports CSV."
)

api_key = None
if "OPENAI_API_KEY" in st.secrets:
    api_key = st.secrets["OPENAI_API_KEY"]
elif os.getenv("OPENAI_API_KEY"):
    api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("Missing OPENAI_API_KEY. Add it to .streamlit/secrets.toml (local) or Streamlit Cloud Secrets.")
    st.stop()

client = OpenAI(api_key=api_key)

# ---- NEW: folder dropdown (auto from repo folders containing PDFs)
available_folders = list_pdf_folders(Path("."))

if not available_folders:
    st.error("No folders containing PDFs were found in the repo root. Put PDFs in a folder like ./2024/*.pdf")
    st.stop()

default_idx = available_folders.index(DEFAULT_PDF_DIR) if DEFAULT_PDF_DIR in available_folders else 0
pdf_dir = st.selectbox("PDF folder", options=available_folders, index=default_idx)

# keep model as input (optional)
model = st.text_input("Model", value=MODEL_DEFAULT)

colA, colB, colC = st.columns(3)
with colA:
    max_pages = st.number_input("Max relevant pages to send", min_value=1, max_value=50, value=MAX_PAGES_TO_SEND)
with colB:
    max_chars = st.number_input("Max chars to send", min_value=5_000, max_value=200_000, value=MAX_CHARS_TO_SEND, step=5_000)
with colC:
    sleep_s = st.number_input("Sleep seconds between calls (rate-limit cushion)", min_value=0.0, max_value=5.0, value=0.2, step=0.1)

MAX_PAGES_TO_SEND = int(max_pages)
MAX_CHARS_TO_SEND = int(max_chars)

pdf_path = Path(pdf_dir)
pdf_files = sorted(pdf_path.glob("*.pdf")) if pdf_path.exists() else []

st.write(f"Found **{len(pdf_files)}** PDF(s) in `{pdf_dir}`")

cache = load_cache()

run = st.button("Run extraction on all PDFs")
if run:
    if not pdf_files:
        st.warning("No PDFs found in that folder.")
        st.stop()

    results = []
    progress = st.progress(0)
    status = st.empty()

    for idx, f in enumerate(pdf_files, start=1):
        status.write(f"Processing {idx}/{len(pdf_files)}: `{f.name}`")

        file_hash = sha256_file(f)

        # Always include pdf_file_name in final output, even when cached
        if file_hash in cache:
            out = cache[file_hash]
            out = {**out, "pdf_file_name": f.name, "cached": True}
            results.append(out)
            progress.progress(idx / len(pdf_files))
            continue

        try:
            pages = extract_pages_text(f)
            selected = select_relevant_pages(pages)
            pages_used = [p for p, _ in selected]
            payload = build_payload(selected)

            out = call_openai_extract(
                client,
                model=model,
                pdf_text=payload,
                pages_used=pages_used,
                pdf_file_name=f.name
            )

            out["pdf_file_name"] = f.name
            out["cached"] = False

            append_cache(file_hash, out)
            cache[file_hash] = out
            results.append(out)

        except Exception as e:
            results.append({
                "pdf_file_name": f.name,
                "cached": False,
                "incident_date": None,
                "fatalities_total": None,
                "injured_total": None,
                "fatalities_reported_as": None,
                "injured_reported_as": None,
                "evidence": [],
                "pages_used": [],
                "confidence": "low",
                "notes": f"ERROR: {type(e).__name__}: {e}",
            })

        progress.progress(idx / len(pdf_files))
        time.sleep(float(sleep_s))

    df = pd.DataFrame(results)

    # Make evidence readable in CSV
    if "evidence" in df.columns:
        df["evidence"] = df["evidence"].apply(lambda x: " | ".join(x) if isinstance(x, list) else x)

    preferred_order = [
        "incident_date",
        "pdf_file_name",
        "fatalities_total",
        "injured_total",
        "fatalities_reported_as",
        "injured_reported_as",
        "confidence",
        "evidence",
        "pages_used",
        "notes",
        "cached",
    ]
    cols = [c for c in preferred_order if c in df.columns] + [c for c in df.columns if c not in preferred_order]
    df = df[cols]

    st.subheader("Results")
    st.dataframe(df, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="casualty_extraction_results.csv",
        mime="text/csv",
    )
