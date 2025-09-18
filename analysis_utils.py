# analysis_utils.py

import os
import logging
import pandas as pd
import numpy as np
from scipy.stats import kendalltau, spearmanr
import seaborn as sns
import matplotlib.pyplot as plt
from tabulate import tabulate

__all__ = [
    "get_dataframe_from_ranks_dict",
    "result_logger",
    "table_logger",
    "top_k_agreement",
    "mean_rank_deltas",
    "rank_correlations",
    "generate_ablation_summary",
    "evaluate_topk_agreement",
    "evaluate_precision_recall",
    "evaluate_rank_correlations",
    "custom_formatter",
    "plot_rank_shift",
]

logger = logging.getLogger(__name__)


def truncate_and_align(text: str, max_width: int = 40) -> str:
    text = str(text)
    return text if len(text) <= max_width else text[: max_width - 3] + "..."


def get_dataframe_from_ranks_dict(
    ranks_dict: dict, sort_by: str = None
) -> pd.DataFrame:
    df = pd.DataFrame.from_dict(ranks_dict, orient="index")
    df.index.name = "Book Title"
    df.reset_index(inplace=True)
    if sort_by and sort_by in df.columns:
        df.sort_values(sort_by, inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


def result_logger(results: dict, by=None, max_width=40):
    df = get_dataframe_from_ranks_dict(results, by=by)
    df["Book Title"] = df["Book Title"].apply(
        lambda x: truncate_and_align(x, max_width)
    )
    logger.info(
        "\n"
        + "\033[95m"
        + tabulate(df, headers="keys", tablefmt="pretty", showindex=False)
    )


def table_logger(df: pd.DataFrame, by=None, max_width=40):
    if by and by in df.columns:
        df = df.sort_values(by).reset_index(drop=True)
    if "Book Title" in df.columns:
        df["Book Title"] = df["Book Title"].apply(
            lambda x: truncate_and_align(x, max_width)
        )
    logger.info(
        "\n"
        + "\033[94m"
        + tabulate(df, headers="keys", tablefmt="pretty", showindex=False)
    )


def top_k_agreement(
    df: pd.DataFrame, k: int = 3, reference: str = "Full System"
) -> pd.Series:
    ref_topk = set(df.sort_values(reference).head(k).index)
    agreement = {}
    for col in df.columns:
        if col == reference:
            continue
        col_topk = set(df.sort_values(col).head(k).index)
        agreement[col] = len(ref_topk & col_topk) / k
    return pd.Series(agreement).sort_values(ascending=False)


def mean_rank_deltas(df: pd.DataFrame, reference: str = "Full System") -> pd.DataFrame:
    shift = df.subtract(df[reference], axis=0)
    return shift.drop(columns=[reference]).agg(["mean", "std"]).T


def rank_correlations(df: pd.DataFrame, reference: str = "Full System") -> pd.DataFrame:
    ref = df[reference]
    results = []
    for col in df.columns:
        if col == reference:
            continue
        tau, _ = kendalltau(ref, df[col])
        rho, _ = spearmanr(ref, df[col])
        results.append(
            {"Scenario": col, "KendallTau": round(tau, 3), "Spearman": round(rho, 3)}
        )
    return pd.DataFrame(results).set_index("Scenario")


def generate_ablation_summary(df, reference="Full System", k=3):
    summary = pd.DataFrame()
    summary[["KendallTau", "Spearman"]] = rank_correlations(df, reference)
    summary[f"Top-{k} Agreement"] = top_k_agreement(df, k, reference)
    return summary.round(3)


def evaluate_topk_agreement(baseline_ranks, model_ranks, top_k=3):
    baseline_topk = set(baseline_ranks[:top_k])
    model_topk = set(model_ranks[:top_k])
    return len(baseline_topk & model_topk) / top_k


def evaluate_precision_recall(baseline_ranks, model_ranks, top_k=3):
    baseline_topk = set(baseline_ranks[:top_k])
    model_topk = set(model_ranks[:top_k])
    true_pos = len(baseline_topk & model_topk)
    precision = true_pos / len(model_topk) if model_topk else 0.0
    recall = true_pos / len(baseline_topk) if baseline_topk else 0.0
    return precision, recall


def evaluate_rank_correlations(baseline_ranks, model_ranks):
    n = len(baseline_ranks)
    baseline_pos = {book: i for i, book in enumerate(baseline_ranks)}
    model_pos = {book: i for i, book in enumerate(model_ranks)}
    baseline_scores = [baseline_pos[book] for book in baseline_ranks]
    model_scores = [model_pos[book] for book in baseline_ranks]
    ktau, _ = kendalltau(baseline_scores, model_scores)
    spear, _ = spearmanr(baseline_scores, model_scores)
    inversions, total_pairs = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            b_i, b_j = baseline_pos[baseline_ranks[i]], baseline_pos[baseline_ranks[j]]
            m_i, m_j = model_pos[baseline_ranks[i]], model_pos[baseline_ranks[j]]
            if (b_i - b_j) * (m_i - m_j) < 0:
                inversions += 1
    pir = inversions / total_pairs if total_pairs > 0 else 0.0
    return ktau, spear, pir


def custom_formatter(val):
    if val == 0:
        return "0"
    elif val > 0:
        return f"\u2193{abs(val)}"
    else:
        return f"\u2191{abs(val)}"


def plot_rank_shift(
    df: pd.DataFrame,
    reference: str = "Full System",
    figsize=(12, 8),
    cmap="coolwarm",
    save_path: str = None,
):
    ranking_cols = [col for col in df.columns if col != "Book Title"]
    df[ranking_cols] = df[ranking_cols].astype(int)
    df_indexed = df[ranking_cols].copy()
    df_indexed.index = df["Book Title"]
    delta = df_indexed.subtract(df_indexed[reference], axis=0).drop(columns=[reference])
    annotations = delta.applymap(custom_formatter).values
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=figsize)
    sns.set(style="whitegrid", font_scale=1.1)
    ax = sns.heatmap(
        delta,
        cmap=cmap,
        annot=annotations,
        fmt="",
        linewidths=0.5,
        linecolor="lightgray",
        cbar_kws={"label": "Rank Shift"},
        center=0,
    )
    ax.set_title(
        f"Rank Shift Compared to Reference: `{reference}`",
        fontsize=14,
        weight="bold",
        pad=20,
    )
    ax.set_xlabel("Scenario", fontsize=12)
    ax.set_ylabel("Book Title", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()

    if save_path:
        import os

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        logger.info(f"Saved plot to {save_path}")

    plt.show()
