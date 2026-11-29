from __future__ import annotations

import json
import re
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Candy_Crush_Saga.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = RESULT_DIR / "figures"
REPORT_DIR = RESULT_DIR / "reports"
for folder in (MODEL_DIR, RESULT_DIR, FIGURE_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

LABELS = ["Neigiamas", "Neutralus", "Teigiamas"]


def clean_text(value: object) -> str:
    text = str(value).lower().strip()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def score_to_label(value):
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if 1 <= score <= 2:
        return "Neigiamas"
    if score == 3:
        return "Neutralus"
    if 4 <= score <= 5:
        return "Teigiamas"
    return None


def build_baseline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 1), max_features=30000,
            min_df=2, sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ])


def build_proposed():
    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), max_features=50000,
            min_df=2, sublinear_tf=True
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), max_features=50000,
            min_df=2, sublinear_tf=True
        )),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
    ])


def metric_dict(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_weighted": float(precision),
        "Recall_weighted": float(recall),
        "F1_weighted": float(f1),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Nerastas {DATA_PATH}. Įdėkite Candy_Crush_Saga.csv į data aplanką."
        )

    raw = pd.read_csv(DATA_PATH)
    required = {"content", "score"}
    if not required.issubset(raw.columns):
        raise ValueError(
            "CSV turi turėti stulpelius 'content' ir 'score'. "
            f"Rasti stulpeliai: {list(raw.columns)}"
        )

    data = raw.dropna(subset=["content", "score"]).copy()
    data["text"] = data["content"].map(clean_text)
    data["label"] = data["score"].map(score_to_label)
    data = data[(data["text"] != "") & data["label"].notna()].copy()
    data = data.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.20,
        random_state=42, stratify=data["label"]
    )

    models = {
        "Baseline_TFIDF_LogisticRegression": build_baseline(),
        "Proposed_WordCharTFIDF_LinearSVC": build_proposed(),
    }
    results = {
        "dataset": {
            "source_file": "data/Candy_Crush_Saga.csv",
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(data)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "class_distribution": {
                str(k): int(v) for k, v in data["label"].value_counts().items()
            },
            "split": "80/20, stratify, random_state=42",
            "label_rule": "1-2 stars=Neigiamas; 3=Neutralus; 4-5=Teigiamas",
        },
        "models": {},
    }

    predictions_for_plot = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - started
        predictions = model.predict(X_test)
        metrics = metric_dict(y_test, predictions)
        metrics["training_seconds"] = float(train_seconds)
        metrics["classification_report"] = classification_report(
            y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
        )
        matrix = confusion_matrix(y_test, predictions, labels=LABELS)
        metrics["confusion_matrix"] = matrix.tolist()
        results["models"][name] = metrics
        predictions_for_plot[name] = predictions
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(f"{name}: klaidų matrica")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{name}_confusion_matrix.png", dpi=180)
        plt.close(fig)

    # Comparison chart
    metric_names = ["Accuracy", "Precision_weighted", "Recall_weighted", "F1_weighted"]
    short_names = ["Baseline", "Proposed"]
    model_names = list(models.keys())
    x = range(len(metric_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, name in enumerate(model_names):
        vals = [results["models"][name][m] for m in metric_names]
        ax.bar([i + (idx - 0.5) * width for i in x], vals, width, label=short_names[idx])
    ax.set_xticks(list(x), ["Accuracy", "Precision", "Recall", "F1-score"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Reikšmė")
    ax.set_title("Baseline ir Proposed modelių metrikų palyginimas")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "model_comparison.png", dpi=180)
    plt.close(fig)

    # Training time chart (measured during this run, not an epoch learning curve).
    fig, ax = plt.subplots(figsize=(7, 4))
    times = [results["models"][n]["training_seconds"] for n in model_names]
    ax.bar(short_names, times)
    ax.set_ylabel("Laikas, sekundėmis")
    ax.set_title("Modelių apmokymo trukmė (vieno paleidimo matavimas)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "training_time.png", dpi=180)
    plt.close(fig)

    with open(RESULT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    pd.DataFrame({
        "Atsiliepimas": X_test.reset_index(drop=True),
        "Tikroji kategorija": y_test.reset_index(drop=True),
        "Baseline prognozė": predictions_for_plot[model_names[0]],
        "Proposed prognozė": predictions_for_plot[model_names[1]],
    }).to_csv(REPORT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    print(f"Pradiniai įrašai: {len(raw)}")
    print(f"Po valymo: {len(data)}")
    print(f"Mokymo įrašai: {len(X_train)}; testavimo įrašai: {len(X_test)}")
    for name, metrics in results["models"].items():
        print(f"\\n{name}")
        for key in ("Accuracy", "Precision_weighted", "Recall_weighted", "F1_weighted", "training_seconds"):
            print(f"  {key}: {metrics[key]:.4f}")
    print(f"\\nRezultatai išsaugoti: {RESULT_DIR}")


if __name__ == "__main__":
    main()
