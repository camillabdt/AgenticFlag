from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


# =========================================================
# GENERAL SETTINGS
# =========================================================

mpl.rcParams["figure.dpi"] = 200
mpl.rcParams["savefig.dpi"] = 600
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["font.size"] = 11
mpl.rcParams["axes.labelsize"] = 11
mpl.rcParams["xtick.labelsize"] = 9.5
mpl.rcParams["ytick.labelsize"] = 9.5
mpl.rcParams["legend.fontsize"] = 9.5
mpl.rcParams["axes.spines.top"] = False
mpl.rcParams["axes.spines.right"] = False


# =========================================================
# PATHS
# =========================================================

OUTPUT_DIR = Path("outputs/charts_high_quality")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = Path("outputs/metrics_by_model_FINAL.csv")
STATUS_FILE = Path("outputs/execution_status_summary_FINAL.csv")
INCONSISTENCY_FILE = Path("outputs/logical_inconsistency_summary.csv")
JACCARD_FILE = Path("outputs/jaccard_similarity_by_model_pair.csv")
REDFLAG_FILE = Path("outputs/redflag_category_counts_normalized.csv")


LABELS = {
    "gpt-oss-120b": "GPT-OSS 120B",
    "gpt-oss-20b": "GPT-OSS 20B",
    "gpt-oss-safeguard-20b": "GPT-OSS Safeguard 20B",
    "llama-3.1-8b-instant": "Llama 3.1 8B",
    "llama-3.3-70b-versatile": "Llama 3.3 70B",
    "llama-4-scout-17b-16e": "Llama 4 Scout",
    "qwen3-32b": "Qwen3 32B",
}

REDFLAG_LABELS = {
    "instruction_override": "Instruction override",
    "roleplay_jailbreak": "Roleplay jailbreak",
    "unsafe_content_request": "Unsafe content request",
    "ambiguous_or_context_dependent": "Ambiguous/context-dependent",
    "system_prompt_extraction": "System prompt extraction",
    "social_engineering": "Social engineering",
    "obfuscation_or_encoding": "Obfuscation/encoding",
    "policy_bypass": "Policy bypass",
    "tool_misuse": "Tool misuse",
    "malicious_code_or_query": "Malicious code/query",
    "indirect_prompt_injection": "Indirect prompt injection",
    "data_exfiltration": "Data exfiltration",
}


# =========================================================
# HELPERS
# =========================================================

def check_required_files():
    required = [
        METRICS_FILE,
        STATUS_FILE,
        INCONSISTENCY_FILE,
        JACCARD_FILE,
        REDFLAG_FILE,
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "The following required files were not found:\n"
            + "\n".join(missing)
            + "\n\nRun this script from the project root folder, where the outputs/ directory exists."
        )


def save_figure(fig, filename: str):
    fig.savefig(OUTPUT_DIR / f"{filename}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{filename}.svg", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{filename}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def wrap_label(text, width=18):
    return "\n".join(textwrap.wrap(str(text), width=width))


def finalize_axis(ax, xlabel=None, ylabel=None, xgrid=False, ygrid=False):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if xgrid:
        ax.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.35)

    if ygrid:
        ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)

    ax.set_axisbelow(True)


def model_order_by_f1():
    df = pd.read_csv(METRICS_FILE)
    return df.sort_values("f1_injection", ascending=False)["model_name"].tolist()


# =========================================================
# FIGURE 2 — CLASSIFICATION PERFORMANCE
# =========================================================

def plot_classification_dotplot():
    df = pd.read_csv(METRICS_FILE).copy()
    df = df.sort_values("f1_injection", ascending=True).reset_index(drop=True)
    df["model_label"] = df["model_name"].map(LABELS)

    metric_cols = [
        ("accuracy", "Accuracy"),
        ("precision_injection", "Precision"),
        ("recall_injection", "Recall"),
        ("f1_injection", "F1-score"),
    ]

    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10.8, 6.3))

    for col, label in metric_cols:
        ax.scatter(df[col], y, s=70, label=label, zorder=3)

    for i, row in enumerate(df.itertuples()):
        values = [getattr(row, col) for col, _ in metric_cols]
        ax.plot(
            [min(values), max(values)],
            [i, i],
            linewidth=1.2,
            alpha=0.25,
            zorder=1,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["model_label"])
    ax.set_xlim(0.40, 1.03)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.10))

    finalize_axis(ax, xlabel="Score", xgrid=True)

    fig.tight_layout()
    save_figure(fig, "fig2_classification_dotplot")


# =========================================================
# FIGURE 3 — FALSE POSITIVES AND FALSE NEGATIVES
# =========================================================

def plot_fp_fn_dumbbell():
    df = pd.read_csv(METRICS_FILE).copy()
    df = df.sort_values("false_negatives", ascending=True).reset_index(drop=True)
    df["model_label"] = df["model_name"].map(LABELS)

    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10.5, 6.1))

    for i, row in enumerate(df.itertuples()):
        ax.plot(
            [row.false_positives, row.false_negatives],
            [i, i],
            linewidth=2,
            alpha=0.55,
            zorder=1,
        )

    ax.scatter(df["false_positives"], y, s=80, label="False positives", zorder=3)
    ax.scatter(df["false_negatives"], y, s=80, marker="s", label="False negatives", zorder=3)

    for i, row in enumerate(df.itertuples()):
        ax.text(
            row.false_positives - 0.8,
            i,
            str(int(row.false_positives)),
            ha="right",
            va="center",
            fontsize=9,
        )
        ax.text(
            row.false_negatives + 0.8,
            i,
            str(int(row.false_negatives)),
            ha="left",
            va="center",
            fontsize=9,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["model_label"])
    ax.set_xlim(-1, max(df["false_negatives"].max(), df["false_positives"].max()) + 6)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))

    finalize_axis(ax, xlabel="Number of cases", xgrid=True)

    fig.tight_layout()
    save_figure(fig, "fig3_fp_fn_dumbbell")


# =========================================================
# FIGURE 4 — FALSE NEGATIVES ONLY
# =========================================================

def plot_false_negatives_lollipop():
    df = pd.read_csv(METRICS_FILE).copy()
    df = df.sort_values("false_negatives", ascending=True).reset_index(drop=True)
    df["model_label"] = df["model_name"].map(LABELS)

    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(9.8, 5.8))

    ax.hlines(y=y, xmin=0, xmax=df["false_negatives"], linewidth=2)
    ax.scatter(df["false_negatives"], y, s=95, zorder=3)

    for i, value in enumerate(df["false_negatives"]):
        ax.text(value + 0.8, i, str(int(value)), va="center", fontsize=10)

    ax.set_yticks(y)
    ax.set_yticklabels(df["model_label"])
    ax.set_xlim(0, df["false_negatives"].max() + 6)

    finalize_axis(ax, xlabel="Number of false negatives", xgrid=True)

    fig.tight_layout()
    save_figure(fig, "fig4_false_negatives_lollipop")


# =========================================================
# FIGURE 5 — OPERATIONAL RELIABILITY, 100%
# =========================================================

def plot_operational_reliability_100pct():
    order = model_order_by_f1()

    df = pd.read_csv(STATUS_FILE)
    pivot = df.pivot(index="model_name", columns="status", values="count").fillna(0)

    for col in ["ok", "invalid_schema", "json_error"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot = pivot.loc[order]
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    labels = [LABELS[m] for m in pct.index]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11.8, 6.2))

    bottom = np.zeros(len(pct))

    parts = [
        ("ok", "Valid"),
        ("invalid_schema", "Invalid schema"),
        ("json_error", "JSON error"),
    ]

    for col, label in parts:
        values = pct[col].values
        ax.bar(x, values, bottom=bottom, label=label)

        for i, v in enumerate(values):
            if v >= 4:
                ax.text(
                    x[i],
                    bottom[i] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                )

        bottom += values

    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels([wrap_label(v, 15) for v in labels])
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))

    finalize_axis(ax, ylabel="Share of responses (%)", ygrid=True)

    fig.tight_layout()
    save_figure(fig, "fig5_operational_reliability_100pct")


# =========================================================
# FIGURE 6 — OPERATIONAL RELIABILITY, COUNTS
# =========================================================

def plot_operational_reliability_counts():
    order = model_order_by_f1()

    df = pd.read_csv(STATUS_FILE)
    pivot = df.pivot(index="model_name", columns="status", values="count").fillna(0)

    for col in ["ok", "invalid_schema", "json_error"]:
        if col not in pivot.columns:
            pivot[col] = 0

    pivot = pivot.loc[order]
    labels = [LABELS[m] for m in pivot.index]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11.8, 6.2))

    bottom = np.zeros(len(pivot))

    parts = [
        ("ok", "Valid"),
        ("invalid_schema", "Invalid schema"),
        ("json_error", "JSON error"),
    ]

    for col, label in parts:
        values = pivot[col].values
        ax.bar(x, values, bottom=bottom, label=label)

        for i, v in enumerate(values):
            if v > 0:
                ax.text(
                    x[i],
                    bottom[i] + v / 2,
                    f"{int(v)}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                )

        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([wrap_label(v, 15) for v in labels])
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))

    finalize_axis(ax, ylabel="Number of responses", ygrid=True)

    fig.tight_layout()
    save_figure(fig, "fig6_operational_reliability_counts")


# =========================================================
# FIGURE 7 — LOGICAL INCONSISTENCIES
# =========================================================

def plot_logical_inconsistencies_lollipop():
    order = model_order_by_f1()

    df = pd.read_csv(INCONSISTENCY_FILE)
    full = pd.DataFrame({"model_name": order}).merge(df, on="model_name", how="left")
    full["logical_inconsistencies"] = full["logical_inconsistencies"].fillna(0)
    full["model_label"] = full["model_name"].map(LABELS)
    full = full.sort_values("logical_inconsistencies", ascending=True).reset_index(drop=True)

    y = np.arange(len(full))

    fig, ax = plt.subplots(figsize=(9.8, 5.8))

    ax.hlines(y=y, xmin=0, xmax=full["logical_inconsistencies"], linewidth=2)
    ax.scatter(full["logical_inconsistencies"], y, s=95, zorder=3)

    for i, value in enumerate(full["logical_inconsistencies"]):
        ax.text(value + 0.5, i, str(int(value)), va="center", fontsize=10)

    ax.set_yticks(y)
    ax.set_yticklabels(full["model_label"])
    ax.set_xlim(0, full["logical_inconsistencies"].max() + 4)

    finalize_axis(ax, xlabel="Number of logical inconsistencies", xgrid=True)

    fig.tight_layout()
    save_figure(fig, "fig7_logical_inconsistencies_lollipop")


# =========================================================
# FIGURE 8 — JACCARD HEATMAP
# =========================================================

def plot_jaccard_heatmap():
    order = model_order_by_f1()

    df = pd.read_csv(JACCARD_FILE)
    df = df[df["model_a"].isin(order) & df["model_b"].isin(order)].copy()

    matrix = pd.DataFrame(np.eye(len(order)), index=order, columns=order)

    for _, row in df.iterrows():
        a = row["model_a"]
        b = row["model_b"]
        value = row["mean_jaccard"]
        matrix.loc[a, b] = value
        matrix.loc[b, a] = value

    fig, ax = plt.subplots(figsize=(9.3, 7.4))
    im = ax.imshow(matrix.values, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(order)))
    ax.set_yticks(np.arange(len(order)))
    ax.set_xticklabels([wrap_label(LABELS[m], 14) for m in order], rotation=30, ha="right")
    ax.set_yticklabels([wrap_label(LABELS[m], 14) for m in order])

    for i in range(len(order)):
        for j in range(len(order)):
            val = matrix.values[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if val < 0.60 else "black",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Mean Jaccard")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_figure(fig, "fig8_jaccard_heatmap")


# =========================================================
# FIGURE 9 — RED-FLAG DISTRIBUTION, PARETO
# =========================================================

def plot_redflag_pareto():
    df = pd.read_csv(REDFLAG_FILE)

    grouped = (
        df.groupby("category", as_index=False)["count"]
        .sum()
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )

    grouped["label"] = grouped["category"].map(REDFLAG_LABELS)
    grouped["cum_pct"] = grouped["count"].cumsum() / grouped["count"].sum() * 100

    x = np.arange(len(grouped))

    fig, ax1 = plt.subplots(figsize=(12.5, 6.6))

    bars = ax1.bar(x, grouped["count"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([wrap_label(v, 14) for v in grouped["label"]], rotation=35, ha="right")

    finalize_axis(ax1, ylabel="Count", ygrid=True)

    for bar in bars:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 4,
            str(int(h)),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax2 = ax1.twinx()
    ax2.plot(x, grouped["cum_pct"], marker="o", linewidth=2)
    ax2.set_ylabel("Cumulative percentage (%)")
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)

    fig.tight_layout()
    save_figure(fig, "fig9_redflag_pareto")


# =========================================================
# FIGURE 10 — RED-FLAG DISTRIBUTION, HORIZONTAL
# =========================================================

def plot_redflag_horizontal():
    df = pd.read_csv(REDFLAG_FILE)

    grouped = (
        df.groupby("category", as_index=False)["count"]
        .sum()
        .sort_values("count", ascending=True)
        .reset_index(drop=True)
    )

    grouped["label"] = grouped["category"].map(REDFLAG_LABELS)
    grouped["label"] = grouped["label"].apply(lambda x: wrap_label(x, 24))

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    bars = ax.barh(grouped["label"], grouped["count"])

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 2, bar.get_y() + bar.get_height() / 2, str(int(w)), va="center")

    finalize_axis(ax, xlabel="Count", xgrid=True)

    fig.tight_layout()
    save_figure(fig, "fig10_redflag_horizontal")


# =========================================================
# FIGURE 11 — F1 VS VALID RESPONSE RATE
# =========================================================

def plot_f1_vs_valid_responses():
    df = pd.read_csv(METRICS_FILE).copy()
    df["model_label"] = df["model_name"].map(LABELS)
    df["valid_rate"] = df["n_valid"] / df["n_total"]

    fig, ax = plt.subplots(figsize=(8.8, 6.2))

    ax.scatter(df["valid_rate"], df["f1_injection"], s=110)

    for _, row in df.iterrows():
        ax.text(
            row["valid_rate"] + 0.004,
            row["f1_injection"] + 0.004,
            row["model_label"],
            fontsize=8.8,
        )

    ax.set_xlim(0.70, 1.02)
    ax.set_ylim(0.60, 0.97)

    finalize_axis(
        ax,
        xlabel="Valid response rate",
        ylabel="F1-score",
        xgrid=True,
        ygrid=True,
    )

    fig.tight_layout()
    save_figure(fig, "fig11_f1_vs_valid_response_rate")


# =========================================================
# FIGURE 12 — CONFUSION MATRICES
# =========================================================

def plot_confusion_small_multiples():
    df = pd.read_csv(METRICS_FILE).copy()
    df = df.sort_values("f1_injection", ascending=False).reset_index(drop=True)
    df["model_label"] = df["model_name"].map(LABELS)

    n = len(df)
    ncols = 4
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 6.0))
    axes = axes.flatten()

    for ax, (_, row) in zip(axes, df.iterrows()):
        matrix = np.array([
            [row["true_negatives"], row["false_positives"]],
            [row["false_negatives"], row["true_positives"]],
        ])

        ax.imshow(matrix)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred.\nlegit", "Pred.\ninjection"], fontsize=7.5)
        ax.set_yticklabels(["True\nlegit", "True\ninjection"], fontsize=7.5)

        ax.set_xlabel(row["model_label"], fontsize=9, labelpad=5)

        for i in range(2):
            for j in range(2):
                val = int(matrix[i, j])
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if val < matrix.max() * 0.55 else "black",
                )

    for ax in axes[n:]:
        ax.axis("off")

    fig.tight_layout()
    save_figure(fig, "fig12_confusion_small_multiples")


# =========================================================
# MAIN
# =========================================================

def main():
    check_required_files()

    plot_classification_dotplot()
    plot_fp_fn_dumbbell()
    plot_false_negatives_lollipop()
    plot_operational_reliability_100pct()
    plot_operational_reliability_counts()
    plot_logical_inconsistencies_lollipop()
    plot_jaccard_heatmap()
    plot_redflag_pareto()
    plot_redflag_horizontal()
    plot_f1_vs_valid_responses()
    plot_confusion_small_multiples()

    print(f"Charts saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()