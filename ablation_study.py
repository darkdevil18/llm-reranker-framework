import gc
import os
import random
import warnings
import argparse
from collections import defaultdict
import logging
import time
import pandas as pd
from tqdm import tqdm

from datasets import load_from_disk

from ablation_utils import *
from analysis_utils import *
from book_ranker import BookReRanker
from logger_utils import *

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description="Run ablation study")
parser.add_argument(
    "--logfile", type=str, default=None, help="Optional file to save logs"
)
args = parser.parse_args()
logfile_name = args.logfile

if logfile_name:
    logger = setup_logger(logfile=logfile_name)
else:
    logger = setup_logger()


ds = load_from_disk("./data/datasets/goodreads_english_only/")

user_requests = [
    "I prefer fantasy and science fiction with strong world-building.",
    "I like contemporary fiction focusing on relationships.",
    "I'm interested in exploring diverse genres beyond just fantasy.",
    "I enjoy historical fiction with strong female protagonists.",
    "I like books that blend mystery and thriller elements.",
    "I enjoy humorous novels that are light and easy to read.",
    "I prefer epic fantasy series with complex plots.",
    "I enjoy novels that explore philosophical themes.",
    "I like books that combine science fiction and romance.",
    "I enjoy stories that contain minimal violence.",
    # Additional content-focused preferences
    "I enjoy dark fantasy with morally complex characters.",
    "I like science fiction exploring futuristic technology and ethics.",
    "I prefer character-driven literary fiction.",
    "I enjoy historical fiction set during major world events.",
    "I like novels that explore psychological themes and human behavior.",
    "I prefer mystery novels with clever plot twists.",
    "I enjoy heartwarming stories about family and friendship.",
    "I like fiction that blends magical realism with everyday life.",
    "I'm interested in novels with strong environmental themes.",
    "I enjoy speculative fiction with dystopian settings.",
]

scenarios = {
    "Full System": (0.6, 0.3, 0.1),  # All components active
    "NLL Only": (1.0, 0.0, 0.0),  # Only NLL considered
    "Genre Only": (0.0, 1.0, 0.0),  # Only Genre Similarity
    "Rating Only": (0.0, 0.0, 1.0),  # Only Ratings
}

ranker = BookReRanker(model_name="gpt2")

######################################################################################
#          COMPARISON OF RANKINGS BASED ON DIFFERENT SCORING COMPONENTS              #
######################################################################################

user_request, sample_ds = sample_user_and_candidates(user_requests, ds, book_seed=10)

ranked_list = ranker.rerank(user_request, sample_ds)

logger.info(f"User Pref: {user_request}")
book_logger([book["title"] for book in sample_ds], "Unranked List of Books")
log_blank()
book_logger([book["title"] for book in ranked_list], "Ranked List of Books")

log_blank(2)
result = run_ablation_study(ranker, user_request, sample_ds, scenarios)
result_logger(
    dict(sorted(result.items(), key=lambda item: item[0])),
    by="Book Title",
    max_width=30,
)

# result_df = get_dataframe_from_ranks_dict(result)
# plot_rank_shift(result_df, figsize=(10, 6))

######################################################################################
#                    EFFECT OF DIFFERENT USER CONTEXT ON THE RANKING                 #
######################################################################################

user_request1, sample_ds = sample_user_and_candidates(user_requests, ds, pref_seed=20)
user_request2, _ = sample_user_and_candidates(user_requests, ds, pref_seed=42)

log_blank(2)
logger.info("=" * 80)
logger.info("\033[94mEffect of user context on ranking")
logger.info("=" * 80)
book_logger([book["title"] for book in sample_ds], "Books to rank")

log_blank(2)
result = compare_user_contexts(
    ranker, {"Context-1": user_request1, "Context-2": user_request2}, sample_ds
)

result_logger(result, by="Book Title", max_width=30)

######################################################################################
#              EFFECT OF DIFFERENT PARAPHRASED-CONTEX ON THE RANKING                 #
######################################################################################

log_blank(2)
logger.info("=" * 80)
logger.info("\033[94mEffect of paraphrased-contexts on ranking")
logger.info("=" * 80)

target_genres = ["fantasy", "science-fiction", "historical-fiction", "adventure"]
genre_based_book_sample = sample_books_by_genres(
    ds, target_genres, sample_size=10, seed=10
)

book_logger([book["title"] for book in genre_based_book_sample], "Books to rank")
log_blank()

paraphrased_user_prefs = [
    ("original", "I prefer fantasy and science fiction with strong world-building."),
    (
        "paraphrased-1",
        "I'm interested in immersive fantasy and sci-fi stories that build rich, detailed universes.",
    ),
    (
        "paraphrased-2",
        "I enjoy stories set in elaborately crafted fantasy and science fiction worlds.",
    ),
]

paraphrased_user_prefs = dict(paraphrased_user_prefs)

results = compare_user_contexts(ranker, paraphrased_user_prefs, genre_based_book_sample)
result_logger(results, by="original", max_width=30)

log_blank()
logger.info(f"\033[92m\u2192Ranking stability check with paraphrased contexts:")

book_sets_for_benchmark = sample_books_by_genres(
    ds, target_genres, num_sets=10, sample_size=10
)
results = defaultdict(lambda: defaultdict(list))

top_k = 3

logger.setLevel(logging.ERROR)

for book_set in tqdm(book_sets_for_benchmark, desc="Benchmarking stability"):
    baseline_ranked = ranker.rerank(
        paraphrased_user_prefs["original"], book_set, top_k=len(book_set)
    )
    baseline_titles = [b["title"] for b in baseline_ranked]

    for key, pref in paraphrased_user_prefs.items():
        if key == "original":
            continue

        ranked = ranker.rerank(pref, book_set, top_k=len(book_set))
        ranked_titles = [b["title"] for b in ranked]

        agreement = evaluate_topk_agreement(baseline_titles, ranked_titles, top_k=top_k)
        precision, recall = evaluate_precision_recall(
            baseline_titles, ranked_titles, top_k=top_k
        )
        ktau, spear, pir = evaluate_rank_correlations(baseline_titles, ranked_titles)

        results[key][f"top-{top_k} agreement"].append(agreement)
        results[key]["precision"].append(precision)
        results[key]["recall"].append(recall)
        results[key]["kendall_tau"].append(ktau)
        results[key]["spearman"].append(spear)
        results[key]["pir"].append(pir)
logger.setLevel(logging.INFO)

avg_results = {
    key: {
        metric: sum(vals) / len(vals) if vals else 0.0
        for metric, vals in metrics.items()
    }
    for key, metrics in results.items()
}

avg_results_df = pd.DataFrame(avg_results).round(2)
avg_results_df.index.name = "metrics"

table_logger(avg_results_df, showindex=True)


del ranker
gc.collect()

# ######################################################################################
# #                     EFFECT OF DIFFERENT LLMs ON THE RANKING                        #
# ######################################################################################

llm_models = ["gpt2", "openai-community/gpt2-xl", "meta-llama/Llama-3.2-1B"]

user_request, sample_ds = sample_user_and_candidates(user_requests, ds, book_seed=20)

log_blank(2)
logger.info("=" * 80)
logger.info("\033[94mEffect of LLMs on ranking")
logger.info("=" * 80)
book_logger([book["title"] for book in sample_ds], "Books to rank")
log_blank()

result = compare_llm_models(
    model_names=llm_models, user_pref=user_request, book_batch=sample_ds
)

result_logger(result, by="Book Title", max_width=30)
