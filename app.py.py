from __future__ import annotations

import io
from typing import Iterable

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
The review can be written in Lithuanian or English. Judge the meaning, not the language.
"""
TEXT_COLUMN_NAMES = {
    "content", "review", "reviews", "review_text", "text", "comment", "comments",
    "feedback", "message", "body", "description", "atsiliepimas", "atsiliepimai",
    "tekstas", "komentaras", "komentarai", "nuomone", "nuomonė", "aprasymas", "aprašymas",
}

st.set_page_config(page_title="Atsiliepimų sentimentų analizė", page_icon="💬", layout="wide")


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


def read_uploaded_file(uploaded_file, filename: str) -> pd.DataFrame:
    suffix = filename.lower().rsplit(".", 1)[-1]
    raw = uploaded_file.getvalue()
    if suffix == "csv":
        last_error = None
        for encoding in ("utf-8-sig", "cp1257", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=encoding)
            except Exception as exc:
                last_error = exc
        raise ValueError(f"Nepavyko perskaityti CSV failo: {last_error}")
    if suffix in {"xlsx", "xls"}:
        return pd.read_excel(io.BytesIO(raw))
    raise ValueError("Palaikomi tik CSV, XLSX ir XLS failai.")


def detect_text_column(columns: Iterable) -> str | None:
    normalized = {str(c).strip().lower(): c for c in columns}
    for candidate in TEXT_COLUMN_NAMES:
        if candidate in normalized:
            return normalized[candidate]
    return None


def classify_reviews(texts: list[str], classifier, batch_size: int = 8):
    labels_out, scores_out = [], []
    for start in range(0, len(texts), batch_size):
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
    return labels_out, scores_out


st.title("💬 Atsiliepimų sentimentų analizė")
st.write(
    "Programa skirta įvairių temų atsiliepimams: prekėms, paslaugoms, įmonėms, "
    "žaidimams, programėlėms ir kitiems objektams. Įkelkite CSV / Excel failą "
    "arba įrašykite atsiliepimus rankiniu būdu."
)

with st.sidebar:
    st.header("Sentimentų kategorijos")
    st.markdown(
        "- **Teigiamas** – pagyrimai, pasitenkinimas, gera patirtis.\n"
        "- **Neigiamas** – skundai, kritika, bloga patirtis.\n"
        "- **Neutralus** – faktinė, mišri arba aiškios emocijos neturinti nuomonė."
    )
    st.caption(
        "Naudojamas daugiakalbis GLiClass modelis. Pirmą kartą paleidus jis "
        "atsisiunčiamas iš Hugging Face, todėl reikalingas interneto ryšys."
    )

tab_file, tab_text = st.tabs(["📁 Įkelti failą", "✍️ Įvesti tekstus"])

with tab_file:
    uploaded = st.file_uploader(
        "Pasirinkite atsiliepimų failą", type=["csv", "xlsx", "xls"], key="upload_reviews"
    )
    if uploaded is not None:
        try:
            frame = read_uploaded_file(uploaded, uploaded.name)
            if frame.empty:
                st.error("Įkeltame faile nėra duomenų.")
            else:
                st.caption(f"Rasta {len(frame):,} eilučių ir {len(frame.columns)} stulpelių.")
                st.dataframe(frame.head(10), use_container_width=True)
                detected = detect_text_column(frame.columns)
                columns = list(frame.columns)
                default_index = columns.index(detected) if detected in columns else 0
                text_col = st.selectbox(
                    "Pasirinkite stulpelį su atsiliepimo tekstu:",
                    columns, index=default_index, key="file_text_col"
                )
                if st.button("🔍 Analizuoti failą", type="primary", key="analyze_file"):
                    texts = frame[text_col].fillna("").astype(str).str.strip().tolist()
                    valid_positions = [i for i, t in enumerate(texts) if t]
                    if not valid_positions:
                        st.error("Pasirinktame stulpelyje nėra tekstinių atsiliepimų.")
                    else:
                        with st.spinner("Įkeliamas daugiakalbis AI modelis ir analizuojami atsiliepimai..."):
                            classifier, device = load_classifier()
                            predicted, scores = classify_reviews(
                                [texts[i] for i in valid_positions], classifier
                            )
                        labels = ["Tuščias" if not t else "" for t in texts]
                        confidence = [0.0] * len(texts)
                        for pos, label, score in zip(valid_positions, predicted, scores):
                            labels[pos] = label
                            confidence[pos] = score
                        result = frame.copy()
                        result["Sentimentas"] = labels
                        result["Modelio įvertinimas"] = confidence
                        st.session_state["analysis_result"] = result
                        st.session_state["analysis_source"] = uploaded.name
                        st.success(f"Analizė baigta. Naudotas įrenginys: {device}.")
        except Exception as exc:
            st.error(f"Nepavyko perskaityti arba išanalizuoti failo: {exc}")

with tab_text:
    manual_text = st.text_area(
        "Įrašykite po vieną atsiliepimą kiekvienoje eilutėje:",
        placeholder="Puiki kokybė, pristatymas buvo greitas.\nPrekė atkeliavo sugadinta.\nPristatymas įvyko vakar.",
        height=180,
    )
    if st.button("🔍 Analizuoti įvestus tekstus", type="primary", key="analyze_text"):
        manual_reviews = [line.strip() for line in manual_text.splitlines() if line.strip()]
        if not manual_reviews:
            st.warning("Pirmiausia įrašykite bent vieną atsiliepimą.")
        else:
            with st.spinner("Įkeliamas daugiakalbis AI modelis ir analizuojami atsiliepimai..."):
                classifier, device = load_classifier()
                predicted, scores = classify_reviews(manual_reviews, classifier)
            result = pd.DataFrame({
                "Atsiliepimas": manual_reviews,
                "Sentimentas": predicted,
                "Modelio įvertinimas": scores,
            })
            st.session_state["analysis_result"] = result
            st.session_state["analysis_source"] = "Rankiniu būdu įvesti tekstai"
            st.success(f"Analizė baigta. Naudotas įrenginys: {device}.")

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    st.divider()
    st.subheader("Analizės rezultatai")
    counts = result["Sentimentas"].value_counts()
    total = len(result)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Iš viso", f"{total:,}")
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

    st.subheader("Atsiliepimai pagal sentimentą")
    chosen = st.multiselect(
        "Pasirinkite rodomas kategorijas:",
        order, default=["Teigiamas", "Neigiamas", "Neutralus"]
    )
    st.dataframe(
        result[result["Sentimentas"].isin(chosen)],
        use_container_width=True, hide_index=True
    )

    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Atsisiųsti rezultatus CSV",
        data=csv_bytes,
        file_name="surusiuoti_atsiliepimai.csv",
        mime="text/csv",
    )
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        result.to_excel(writer, index=False, sheet_name="Atsiliepimai")
        summary.to_excel(writer, index=False, sheet_name="Suvestine")
    st.download_button(
        "⬇️ Atsisiųsti rezultatus Excel",
        data=excel_buffer.getvalue(),
        file_name="surusiuoti_atsiliepimai.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.caption(
        "Modelio įvertinimas nėra garantuotas tikslumas. Sarkazmas, ironija, "
        "mišrios nuomonės, konteksto trūkumas ir neįprasta kalba gali lemti klaidas. "
        "Rezultatus svarbiems sprendimams turi peržiūrėti žmogus."
    )
