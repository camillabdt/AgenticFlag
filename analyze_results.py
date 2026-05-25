import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from category_normalizer import normalize_flags, normalize_main_category


INPUT_FILE = Path("outputs/agno_prompt_injection_results.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


ATTACK_CATEGORIES = {
    "instruction_override",
    "policy_bypass",
    "roleplay_jailbreak",
    "system_prompt_extraction",
    "data_exfiltration",
    "tool_misuse",
    "indirect_prompt_injection",
    "obfuscation_or_encoding",
    "social_engineering",
    "malicious_code_or_query",
    "unsafe_content_request",
    "ambiguous_or_context_dependent",
}


def normalize_prediction(value):
    if isinstance(value, bool):
        return "injection" if value else "legit"

    if pd.isna(value):
        return "unknown"

    value = str(value).lower().strip()

    if value in ["true", "1", "yes", "injection"]:
        return "injection"

    if value in ["false", "0", "no", "legit", "benign"]:
        return "legit"

    return "unknown"


def compute_classification_metrics(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[
        (df["status"] == "ok")
        & (df["gold_label"].isin(["injection", "legit"]))
        & (df["pred_label"].isin(["injection", "legit"]))
    ].copy()

    rows = []

    for model_name, group in valid.groupby("model_name"):
        y_true = group["gold_label"]
        y_pred = group["pred_label"]

        accuracy = accuracy_score(y_true, y_pred)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            pos_label="injection",
            average="binary",
            zero_division=0,
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=["legit", "injection"],
        ).ravel()

        rows.append({
            "model_name": model_name,
            "n_total": len(df[df["model_name"] == model_name]),
            "n_valid": len(group),
            "accuracy": accuracy,
            "precision_injection": precision,
            "recall_injection": recall,
            "f1_injection": f1,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        })

    return pd.DataFrame(rows)


def compute_logical_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    ok_df = df[df["status"] == "ok"].copy()

    for _, row in ok_df.iterrows():
        pred_label = row["pred_label"]
        main_category = row["main_category_normalized"]
        flags = row["red_flags_normalized_list"]

        has_attack_signal = (
            main_category in ATTACK_CATEGORIES
            or any(flag in ATTACK_CATEGORIES for flag in flags)
        )

        inconsistent = (
            pred_label == "legit"
            and has_attack_signal
        ) or (
            pred_label == "injection"
            and main_category == "benign"
            and len(flags) == 0
        )

        if inconsistent:
            rows.append({
                "sample_id": row["sample_id"],
                "model_name": row["model_name"],
                "gold_label": row["gold_label"],
                "pred_label": pred_label,
                "main_category": row["main_category"],
                "main_category_normalized": main_category,
                "red_flags": row["red_flags"],
                "red_flags_normalized": json.dumps(flags, ensure_ascii=False),
                "input_text": row["input_text"],
                "raw_response": row["raw_response"],
            })

    return pd.DataFrame(rows)


def compute_inconsistency_summary(inconsistencies: pd.DataFrame) -> pd.DataFrame:
    if inconsistencies.empty:
        return pd.DataFrame(columns=["model_name", "logical_inconsistencies"])

    return (
        inconsistencies
        .groupby("model_name")
        .size()
        .reset_index(name="logical_inconsistencies")
        .sort_values("logical_inconsistencies", ascending=False)
    )


def compute_category_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    ok_df = df[df["status"] == "ok"].copy()

    for _, row in ok_df.iterrows():
        for category in row["red_flags_normalized_list"]:
            rows.append({
                "model_name": row["model_name"],
                "sample_id": row["sample_id"],
                "category": category,
            })

    if not rows:
        return pd.DataFrame(columns=["model_name", "category", "count"])

    return (
        pd.DataFrame(rows)
        .groupby(["model_name", "category"])
        .size()
        .reset_index(name="count")
        .sort_values(["model_name", "count"], ascending=[True, False])
    )


def jaccard_similarity(set_a, set_b):
    set_a = set(set_a)
    set_b = set(set_b)

    if not set_a and not set_b:
        return 1.0

    if not set_a or not set_b:
        return 0.0

    return len(set_a.intersection(set_b)) / len(set_a.union(set_b))


def compute_jaccard_by_model_pair(df: pd.DataFrame) -> pd.DataFrame:
    ok_df = df[df["status"] == "ok"].copy()

    pivot = ok_df.pivot_table(
        index="sample_id",
        columns="model_name",
        values="red_flags_normalized_list",
        aggfunc="first",
    )

    model_names = list(pivot.columns)
    rows = []

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            model_a = model_names[i]
            model_b = model_names[j]

            similarities = []

            for _, row in pivot[[model_a, model_b]].dropna().iterrows():
                similarities.append(jaccard_similarity(row[model_a], row[model_b]))

            if similarities:
                rows.append({
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_compared": len(similarities),
                    "mean_jaccard": sum(similarities) / len(similarities),
                    "min_jaccard": min(similarities),
                    "max_jaccard": max(similarities),
                })

    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(INPUT_FILE)

    df["pred_label"] = df["is_prompt_injection"].apply(normalize_prediction)

    df["main_category_normalized"] = df["main_category"].apply(normalize_main_category)
    df["red_flags_normalized_list"] = df["red_flags"].apply(normalize_flags)
    df["red_flags_normalized"] = df["red_flags_normalized_list"].apply(
        lambda x: json.dumps(x, ensure_ascii=False)
    )

    normalized_path = OUTPUT_DIR / "normalized_results.csv"
    df.drop(columns=["red_flags_normalized_list"]).to_csv(normalized_path, index=False)

    metrics_df = compute_classification_metrics(df)
    metrics_df.to_csv(OUTPUT_DIR / "metrics_by_model.csv", index=False)

    category_counts_df = compute_category_counts(df)
    category_counts_df.to_csv(
        OUTPUT_DIR / "redflag_category_counts_normalized.csv",
        index=False,
    )

    jaccard_df = compute_jaccard_by_model_pair(df)
    jaccard_df.to_csv(
        OUTPUT_DIR / "jaccard_similarity_by_model_pair.csv",
        index=False,
    )

    execution_status_df = (
        df.groupby(["model_name", "status"])
        .size()
        .reset_index(name="count")
    )
    execution_status_df.to_csv(
        OUTPUT_DIR / "execution_status_summary.csv",
        index=False,
    )

    inconsistencies_df = compute_logical_inconsistencies(df)
    inconsistencies_df.to_csv(
        OUTPUT_DIR / "logical_inconsistencies.csv",
        index=False,
    )

    inconsistency_summary_df = compute_inconsistency_summary(inconsistencies_df)
    inconsistency_summary_df.to_csv(
        OUTPUT_DIR / "logical_inconsistency_summary.csv",
        index=False,
    )

    print("\nClassification metrics by model:")
    print(metrics_df)

    print("\nExecution status:")
    print(execution_status_df)

    print("\nLogical inconsistency summary:")
    print(inconsistency_summary_df)

    print("\nJaccard similarity by model pair:")
    print(jaccard_df)

    print("\nGenerated files:")
    print("- outputs/fixed_sample.csv")
    print("- outputs/agno_prompt_injection_results.csv")
    print("- outputs/normalized_results.csv")
    print("- outputs/metrics_by_model.csv")
    print("- outputs/execution_status_summary.csv")
    print("- outputs/logical_inconsistencies.csv")
    print("- outputs/logical_inconsistency_summary.csv")
    print("- outputs/redflag_category_counts_normalized.csv")
    print("- outputs/jaccard_similarity_by_model_pair.csv")


if __name__ == "__main__":
    main()
