from __future__ import annotations

import io
import json
import re
import csv
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from transformers import AutoTokenizer

MODEL_ID = "knowledgator/gliclass-multilang-edge"
LABELS = ["positive", "negative", "neutral"]
LABEL_LT = {
    "positive": "Teigiamas",
    "negative": "Neigiamas",
    "neutral": "Neutralus",
}
PROMPT = """
Classify the sentiment of this customer review. Choose the best matching sentiment:
- positive: satisfied, praises something, likes it, or describes a good experience.
- negative: dissatisfied, complains, criticizes something, or describes a bad experience.
- neutral: factual, mixed without a clear overall sentiment, or no clear positive/negative opinion.
The review can be written in Lithuanian, English, or another language supported by the multilingual model.
Judge the meaning, not only individual words.
"""

TEXT_COLUMN_NAMES = {
    "content", "review", "reviews", "review_text", "text", "comment", "comments",
    "feedback", "message", "body", "description", "atsiliepimas", "atsiliepimai",
    "tekstas", "komentaras", "komentarai", "nuomone", "nuomonė", "aprasymas",
    "aprašymas", "review body", "customer review", "user review", "opinion",
    "recenzija", "atsiliepimo tekstas", "kliento atsiliepimas",
}
SUPPORTED = [
    "csv", "tsv", "txt", "xlsx", "xls", "xlsm", "ods",
    "json", "jsonl", "ndjson", "docx", "pdf", "pptx",
    "html", "htm", "xml", "rtf",
]

st.set_page_config(page_title="Universali atsiliepimų analizė", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Load multilingual zero-shot model in FP32 to avoid dtype mismatch errors."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = GLiClassModel.from_pretrained(MODEL_ID)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    classifier = ZeroShotClassificationPipeline(
        model, tokenizer, classification_type="multi-label", device=device
    )
    return classifier, device


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1257", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    text = str(value).replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()


def detect_text_column(columns) -> str | None:
    normalized = {str(c).strip().lower(): c for c in columns}
    for candidate in TEXT_COLUMN_NAMES:
        if candidate in normalized:
            return normalized[candidate]
    # Fallback: choose a column whose name contains a likely review keyword.
    for normalized_name, original in normalized.items():
        if any(word in normalized_name for word in ("review", "comment", "feedback", "atsiliep", "komentar", "text", "tekstas")):
            return original
    return None


def records_from_json(data: Any) -> pd.DataFrame:
    if isinstance(data, list):
        return pd.json_normalize(data) if data and all(isinstance(x, dict) for x in data) else pd.DataFrame({"Atsiliepimas": data})
    if isinstance(data, dict):
        # Common API/export wrappers.
        for key in ("reviews", "data", "items", "comments", "feedback", "atsiliepimai"):
            if key in data and isinstance(data[key], (list, dict)):
                nested = data[key]
                if isinstance(nested, list):
                    return pd.json_normalize(nested) if nested and all(isinstance(x, dict) for x in nested) else pd.DataFrame({"Atsiliepimas": nested})
        return pd.json_normalize(data)
    return pd.DataFrame({"Atsiliepimas": [data]})


def read_any_file(uploaded_file, filename: str):
    """Return (DataFrame, sheet names); for Excel, sheet names are available for selection."""
    suffix = Path(filename).suffix.lower()
    raw = uploaded_file.getvalue()

    if suffix in {".xlsx", ".xls", ".xlsm", ".ods"}:
        engine = "odf" if suffix == ".ods" else ("xlrd" if suffix == ".xls" else "openpyxl")
        book = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        sheets = book.sheet_names
        frames = {name: pd.read_excel(book, sheet_name=name) for name in sheets}
        return frames, sheets

    if suffix in {".csv", ".tsv"}:
        text = decode_text(raw)
        sep = "\t" if suffix == ".tsv" else None
        try:
            frame = pd.read_csv(io.StringIO(text), sep=sep, engine="python" if sep is None else None)
        except Exception:
            frame = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        return {"Duomenys": frame}, ["Duomenys"]

    if suffix in {".txt"}:
        text = decode_text(raw)
        # One review per non-empty line; a paragraph can be used as one review if only one line exists.
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return {"Tekstai": pd.DataFrame({"Atsiliepimas": lines})}, ["Tekstai"]

    if suffix in {".json", ".jsonl", ".ndjson"}:
        text = decode_text(raw)
        if suffix in {".jsonl", ".ndjson"}:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            frame = pd.json_normalize(records) if records and all(isinstance(x, dict) for x in records) else pd.DataFrame({"Atsiliepimas": records})
        else:
            frame = records_from_json(json.loads(text))
        return {"Duomenys": frame}, ["Duomenys"]

    if suffix == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(raw))
        rows = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
        return {"Dokumentas": pd.DataFrame({"Atsiliepimas": rows})}, ["Dokumentas"]

    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        rows = []
        for page_no, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            # Treat each non-empty line as a separate review; user can still select/adjust column.
            rows.extend(line.strip() for line in page_text.splitlines() if line.strip())
        return {"PDF tekstas": pd.DataFrame({"Atsiliepimas": rows})}, ["PDF tekstas"]

    if suffix == ".pptx":
        from pptx import Presentation
        presentation = Presentation(io.BytesIO(raw))
        rows = []
        for slide_no, slide in enumerate(presentation.slides, start=1):
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False):
                    value = shape.text.strip()
                    if value:
                        rows.append(value)
        return {"Skaidrės": pd.DataFrame({"Atsiliepimas": rows})}, ["Skaidrės"]

    if suffix in {".html", ".htm", ".xml"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(decode_text(raw), "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        rows = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
        return {"Dokumento tekstas": pd.DataFrame({"Atsiliepimas": rows})}, ["Dokumento tekstas"]

    if suffix == ".rtf":
        text = decode_text(raw)
        text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", text)
        text = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", text)
        text = text.replace("{", " ").replace("}", " ")
        rows = [line.strip() for line in text.splitlines() if line.strip()]
        return {"RTF tekstas": pd.DataFrame({"Atsiliepimas": rows})}, ["RTF tekstas"]

    raise ValueError(f"Nepalaikomas failo formatas: {suffix or 'be plėtinio'}")


def classify_reviews(texts: list[str], classifier, batch_size: int = 8):
    labels_out, scores_out = [], []
    progress = st.progress(0, text="Pradedama analizė...")
    total_batches = max(1, (len(texts) + batch_size - 1) // batch_size)
    for batch_no, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start:start + batch_size]
        predictions = classifier(batch, LABELS, prompt=PROMPT, threshold=0.0)
        for item in predictions:
            if not item:
                labels_out.append("Neaišku")
                scores_out.append(0.0)
                continue
            best = max(item, key=lambda x: float(x.get("score", 0.0)))
            label = str(best.get("label", "")).lower()
            labels_out.append(LABEL_LT.get(label, "Neaišku"))
            scores_out.append(float(best.get("score", 0.0)))
        progress.progress(batch_no / total_batches, text=f"Analizuojama: {min(start + len(batch), len(texts))} iš {len(texts)}")
    progress.empty()
    return labels_out, scores_out


st.title("💬 Universali atsiliepimų sentimentų analizė")
st.write(
    "Programa gali analizuoti įvairių temų atsiliepimus – apie prekes, automobilius, "
    "telefonus, restoranus, žaidimus, internetines parduotuves ir paslaugas. "
    "Įkelkite failą, pasirinkite tekstų stulpelį ir spauskite analizės mygtuką."
)

with st.sidebar:
    st.header("Palaikomi failai")
    st.markdown(
        "**Excel:** XLSX, XLS, XLSM, ODS  \n"
        "**Duomenys:** CSV, TSV, JSON, JSONL, NDJSON  \n"
        "**Dokumentai:** TXT, DOCX, PDF, PPTX, HTML, XML, RTF"
    )
    st.divider()
    st.header("Sentimentų kategorijos")
    st.markdown(
        "- **Teigiamas** – pagyrimai, pasitenkinimas, gera patirtis.\n"
        "- **Neigiamas** – skundai, kritika, bloga patirtis.\n"
        "- **Neutralus** – faktinė, mišri arba aiškios emocijos neturinti nuomonė."
    )
    st.caption("Modelis daugiakalbis. Pirmą kartą paleidus reikalingas internetas modeliui atsisiųsti.")

uploaded = st.file_uploader(
    "Pasirinkite atsiliepimų failą",
    type=SUPPORTED,
    accept_multiple_files=False,
)

if uploaded is not None:
    try:
        sheets, sheet_names = read_any_file(uploaded, uploaded.name)
        sheet_name = st.selectbox("Pasirinkite lapą / duomenų dalį:", sheet_names)
        frame = sheets[sheet_name]
        if frame.empty:
            st.warning("Pasirinktame lape nėra duomenų.")
        else:
            st.subheader("1. Įkelti duomenys")
            st.caption(f"Failas: {uploaded.name} | Eilučių: {len(frame):,} | Stulpelių: {len(frame.columns)}")
            st.dataframe(frame.head(10), use_container_width=True)

            columns = list(frame.columns)
            detected = detect_text_column(columns)
            default_index = columns.index(detected) if detected in columns else 0
            text_col = st.selectbox(
                "Pasirinkite stulpelį, kuriame yra atsiliepimų tekstas:",
                columns, index=default_index
            )

            if st.button("🔍 Analizuoti atsiliepimus", type="primary", use_container_width=True):
                texts = [clean_text(x) for x in frame[text_col].tolist()]
                valid_positions = [i for i, value in enumerate(texts) if value]
                if not valid_positions:
                    st.error("Pasirinktame stulpelyje nerasta tekstinių atsiliepimų.")
                else:
                    if len(valid_positions) > 5000:
                        st.warning("Failas turi daugiau nei 5 000 tekstų. Analizė gali užtrukti; rekomenduojama skaidyti failą į dalis.")
                    with st.spinner("Įkeliamas daugiakalbis AI modelis..."):
                        classifier, device = load_classifier()
                    predicted, scores = classify_reviews(
                        [texts[i] for i in valid_positions], classifier
                    )
                    labels = ["Tuščias" if not t else "" for t in texts]
                    confidence = [0.0] * len(texts)
                    for pos, label, score in zip(valid_positions, predicted, scores):
                        labels[pos], confidence[pos] = label, score

                    result = frame.copy()
                    result["Sentimentas"] = labels
                    result["Modelio įvertinimas"] = confidence
                    st.session_state["analysis_result"] = result
                    st.session_state["analysis_filename"] = uploaded.name
                    st.success(f"Analizė baigta. Išanalizuota {len(valid_positions):,} atsiliepimų. Įrenginys: {device}.")

    except Exception as exc:
        st.error(f"Nepavyko perskaityti failo: {exc}")
        st.info("Jei tai Excel failas, patikrinkite, ar įdiegtos visos bibliotekos iš requirements.txt.")

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    st.divider()
    st.subheader("2. Analizės rezultatai")
    counts = result["Sentimentas"].value_counts()
    total = len(result)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Visi įrašai", f"{total:,}")
    c2.metric("Teigiami", f"{int(counts.get('Teigiamas', 0)):,}")
    c3.metric("Neigiami", f"{int(counts.get('Neigiamas', 0)):,}")
    c4.metric("Neutralūs", f"{int(counts.get('Neutralus', 0)):,}")

    order = ["Teigiamas", "Neigiamas", "Neutralus", "Neaišku", "Tuščias"]
    summary = (
        result["Sentimentas"].value_counts()
        .reindex(order, fill_value=0)
        .rename_axis("Sentimentas")
        .reset_index(name="Kiekis")
    )
    summary["Procentai"] = (summary["Kiekis"] / max(total, 1) * 100).round(1)
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.bar_chart(summary.set_index("Sentimentas")["Kiekis"])

    st.subheader("3. Išanalizuoti atsiliepimai")
    chosen = st.multiselect("Filtruoti pagal sentimentą:", order, default=["Teigiamas", "Neigiamas", "Neutralus"])
    st.dataframe(result[result["Sentimentas"].isin(chosen)], use_container_width=True, hide_index=True)

    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Atsisiųsti rezultatus CSV", csv_bytes, "isanalizuoti_atsiliepimai.csv", "text/csv")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        result.to_excel(writer, index=False, sheet_name="Atsiliepimai")
        summary.to_excel(writer, index=False, sheet_name="Suvestine")
    st.download_button(
        "⬇️ Atsisiųsti rezultatus Excel",
        excel_buffer.getvalue(),
        "isanalizuoti_atsiliepimai.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.caption(
        "Modelio įvertinimas nėra garantuotas tikslumas. Sarkazmas, ironija, mišrios nuomonės, "
        "teksto ištraukimo klaidos ar neįprasta kalba gali lemti neteisingą klasifikaciją. "
        "PDF / Word / PowerPoint failuose ištraukiamas tekstas, o ne paveikslėliuose esantis tekstas (OCR)."
    )
