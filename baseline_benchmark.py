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

warnings.filterwarnings('ignore')

from datasets import load_from_disk

from ablation_utils import *
from analysis_utils import *
from book_ranker import BookReRanker
from logger_utils import *
from baseline_rank_utils import *


parser = argparse.ArgumentParser(description="Run Benchmarikings")
parser.add_argument(
    "--logfile",
    type=str,
    default=None,
    help="Optional file to save logs"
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

model_names = [
    'gpt2',
    # 'openai-community/gpt2-xl',
    # 'meta-llama/Llama-3.2-1B'
]

target_genres = ['fantasy', 'science-fiction', 'historical-fiction', 'adventure']
genre_based_book_sample = sample_books_by_genres(ds, target_genres, sample_size=10, seed=10)


candidate_sets_with_prefs = []
num_sets = 300
sample_size = 10

for _ in range(num_sets):
    user_pref, candidate_books = sample_user_and_candidates(
        user_requests, ds,
        sample_size=sample_size,
        pref_seed=random.randint(0, 1_000_000),
        book_seed=random.randint(0, 1_000_000)
    )
    candidate_sets_with_prefs.append({'books': candidate_books, 'user_pref': user_pref})

results = defaultdict(lambda: defaultdict(list))

logger.info("=" * 80)
logger.info("\033[94mBenchmarking changes in ranking of the candidates:")
logger.info("=" * 80)
log_blank(2)

for model_name in model_names:
    # print(f"\n=== Evaluating model: {model_name} ===")

    system_outputs = []
    logger.setLevel(logging.ERROR)
    ranker = BookReRanker(model_name=model_name)
    logger.setLevel(logging.INFO)
    for item in tqdm(candidate_sets_with_prefs):
        candidate_books = item['books']
        user_pref = item['user_pref']
        logger.setLevel(logging.ERROR)
        my_titles = [b['title'] for b in ranker.rerank(user_pref, candidate_books, top_k=len(candidate_books))]
        logger.setLevel(logging.INFO)
        system_outputs.append(my_titles)
    del ranker
    gc.collect()

    pipe = load_reranker(model_name=model_name)
    for sys_titles, item in tqdm(zip(system_outputs, candidate_sets_with_prefs)):
        candidate_books = item['books']
        baseline_titles = zero_shot_baseline_rerank(candidate_books, pipe, model_name)

        agreement3 = evaluate_topk_agreement(baseline_titles, sys_titles, top_k=3)
        precision3, recall3 = evaluate_precision_recall(baseline_titles, sys_titles, top_k=3)
        agreement5 = evaluate_topk_agreement(baseline_titles, sys_titles, top_k=5)
        precision5, recall5 = evaluate_precision_recall(baseline_titles, sys_titles, top_k=5)
        ktau, spear, pir = evaluate_rank_correlations(baseline_titles, sys_titles)

        results[model_name]['agreement3'].append(agreement3)
        results[model_name]['precision3'].append(precision3)
        results[model_name]['recall3'].append(recall3)
        results[model_name]['agreement5'].append(agreement5)
        results[model_name]['precision5'].append(precision5)
        results[model_name]['recall5'].append(recall5)
        results[model_name]['kendall_tau'].append(ktau)
        results[model_name]['spearman'].append(spear)
        results[model_name]['pir'].append(pir)

    del pipe

avg_results = {
    model: {metric: sum(vals)/len(vals) for metric, vals in metrics.items()}
    for model, metrics in results.items()
}

table_logger(pd.DataFrame(avg_results).round(2), showindex=True)

