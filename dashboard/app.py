
from pathlib import Path
import json

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="LLM Reasoning Benchmark",
    page_icon="🧠",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "results" / "final_reports"
VERIFICATION_FILE = ROOT / "results" / "manual_verification.csv"

MODEL_NAMES = {
    "qwen": "Qwen 27B",
    "gpt-oss-20b": "GPT-OSS 20B",
    "gpt-oss": "GPT-OSS 120B",
}

MODEL_ORDER = [
    "GPT-OSS 120B",
    "GPT-OSS 20B",
    "Qwen 27B",
]

CATEGORIES = {
    "mathematics": "Mathématiques",
    "logic": "Logique",
    "commonsense": "Commonsense",
}


@st.cache_data
def load_reports():
    reports = {}

    if not REPORTS_DIR.exists():
        return reports

    for path in sorted(REPORTS_DIR.glob("*_final_summary_*.json")):
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        provider = data.get("provider")

        if provider in MODEL_NAMES:
            reports[provider] = data

    return reports


@st.cache_data
def load_verifications():
    if not VERIFICATION_FILE.exists():
        return pd.DataFrame(
            columns=[
                "model",
                "question_id",
                "correction_type",
                "original_correct",
                "verified_correct",
            ]
        )

    return pd.read_csv(
        VERIFICATION_FILE,
        encoding="utf-8-sig",
    )


reports = load_reports()
verifications = load_verifications()

st.title("🧠 LLM Reasoning Benchmark")
st.caption(
    "Évaluation comparative des modèles de langage "
    "sur des tâches de raisonnement"
)

if not reports:
    st.error("Aucun rapport trouvé dans results/final_reports.")
    st.stop()


# --------------------------------------------------
# 1. Résultats globaux
# --------------------------------------------------

rows = []

for provider, report in reports.items():
    model_name = MODEL_NAMES[provider]
    total = report["total_questions"]
    original_correct = report["correct_answers"]

    model_verifications = verifications[
        verifications["model"] == model_name
    ]

    corrections = int(
        (
            (model_verifications["original_correct"] == False)
            & (model_verifications["verified_correct"] == True)
        ).sum()
    )

    adjusted_correct = original_correct + corrections

    # Unit corrections are a subset of manual verifications.
    unit_corrections = int(
        (
            (model_verifications["correction_type"] == "unit_suffix")
            & (model_verifications["verified_correct"] == True)
        ).sum()
    )

    unit_correct = original_correct + unit_corrections

    rows.append(
        {
            "Modèle": model_name,
            "Questions": total,
            "Correctes originales": original_correct,
            "Exact-match (%)": round(
                original_correct / total * 100, 2
            ),
            "Avec unités (%)": round(
                unit_correct / total * 100, 2
            ),
            "Après vérification (%)": round(
                adjusted_correct / total * 100, 2
            ),
            "Latence (s)": report["average_latency"],
            "Tokens sortie": report["average_output_tokens"],
            "Succès API (%)": report["api_success_rate"],
        }
    )

df = pd.DataFrame(rows)
df["Modèle"] = pd.Categorical(
    df["Modèle"],
    categories=MODEL_ORDER,
    ordered=True,
)
df = df.sort_values("Modèle")
df["Modèle"] = df["Modèle"].astype(str)


# --------------------------------------------------
# 2. Vue d'ensemble
# --------------------------------------------------

st.subheader("Vue d'ensemble")

col1, col2, col3 = st.columns(3)

col1.metric("Modèles évalués", len(df))
col2.metric("Questions par modèle", int(df["Questions"].max()))
col3.metric(
    "Meilleure accuracy",
    f"{df['Après vérification (%)'].max():.2f}%",
)

st.subheader("Comparaison des méthodes d'évaluation")

accuracy_columns = [
    "Exact-match (%)",
    "Avec unités (%)",
    "Après vérification (%)",
]

st.dataframe(
    df[["Modèle", "Questions"] + accuracy_columns],
    use_container_width=True,
    hide_index=True,
)

st.bar_chart(
    df.set_index("Modèle")[accuracy_columns],
    stack=False,
    y_label="Accuracy (%)",
)

st.caption(
    "L'accuracy après vérification est calculée à partir "
    "des corrections documentées dans manual_verification.csv. "
    "Les scores exact-match restent inchangés."
)


# --------------------------------------------------
# 3. Latence et tokens
# --------------------------------------------------

st.subheader("Efficacité des modèles")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Latence moyenne (secondes)**")
    st.bar_chart(
        df.set_index("Modèle")["Latence (s)"],
        y_label="Secondes",
    )

with col_right:
    st.markdown("**Tokens de sortie moyens**")
    st.bar_chart(
        df.set_index("Modèle")["Tokens sortie"],
        y_label="Tokens",
    )

st.dataframe(
    df[
        [
            "Modèle",
            "Latence (s)",
            "Tokens sortie",
            "Succès API (%)",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# 4. Performance par catégorie
# --------------------------------------------------

st.subheader("Performance par catégorie")

category_rows = []

for provider, report in reports.items():
    model_name = MODEL_NAMES[provider]

    for category, values in report.get("by_category", {}).items():
        category_rows.append(
            {
                "Modèle": model_name,
                "Catégorie": CATEGORIES.get(category, category),
                "Accuracy (%)": values["accuracy"],
                "Correctes": values["correct_answers"],
                "Total": values["total_questions"],
            }
        )

category_df = pd.DataFrame(category_rows)

if not category_df.empty:
    pivot = category_df.pivot(
        index="Catégorie",
        columns="Modèle",
        values="Accuracy (%)",
    )

    ordered_columns = [
        model for model in MODEL_ORDER if model in pivot.columns
    ]
    pivot = pivot[ordered_columns]

    st.bar_chart(
        pivot,
        stack=False,
        y_label="Accuracy (%)",
    )

    st.dataframe(
        category_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Les performances par catégorie correspondent "
        "aux scores exact-match originaux."
    )


# --------------------------------------------------
# 5. Vérifications manuelles
# --------------------------------------------------

st.subheader("Analyse des faux négatifs")

if not verifications.empty:
    st.metric(
        "Réponses récupérées après vérification",
        len(
            verifications[
                (verifications["original_correct"] == False)
                & (verifications["verified_correct"] == True)
            ]
        ),
    )

    st.dataframe(
        verifications,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Aucune vérification manuelle disponible.")


# --------------------------------------------------
# 6. Détails d'un modèle
# --------------------------------------------------

st.subheader("Détails d'un modèle")

available_providers = sorted(
    reports.keys(),
    key=lambda provider: MODEL_ORDER.index(
        MODEL_NAMES[provider]
    ),
)

selected = st.selectbox(
    "Choisir un modèle",
    options=available_providers,
    format_func=lambda provider: MODEL_NAMES[provider],
)

selected_report = reports[selected]
selected_name = MODEL_NAMES[selected]
selected_row = df[df["Modèle"] == selected_name].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Exact-match",
    f"{selected_row['Exact-match (%)']:.2f}%",
)
col2.metric(
    "Après vérification",
    f"{selected_row['Après vérification (%)']:.2f}%",
)
col3.metric(
    "Latence moyenne",
    f"{selected_report['average_latency']:.3f} s",
)

with st.expander("Voir le rapport JSON complet"):
    st.json(selected_report)


# --------------------------------------------------
# 7. Limites méthodologiques
# --------------------------------------------------

st.subheader("Limites méthodologiques")

st.info(
    "Le benchmark utilise 150 questions : "
    "50 en mathématiques, 50 en logique et "
    "50 en raisonnement de sens commun. "
    "Les scores exact-match proviennent des rapports originaux. "
    "Les scores ajustés reposent sur six faux négatifs "
    "documentés et ne remplacent pas l'évaluation initiale. "
    "La question L031 présente une ambiguïté dans le dataset. "
    "Pour GPT-OSS 20B, deux questions ont été reprises avec "
    "une limite de génération de 2048 tokens au lieu de 512. "
    "Les résultats proviennent d'une seule campagne "
    "d'évaluation, sans répétitions statistiques."
)
