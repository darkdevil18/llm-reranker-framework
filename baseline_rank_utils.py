import os
import re
import random
import torch
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, logging

logging.set_verbosity_error()


__all__ = [
    "load_reranker",
    "zero_shot_baseline_rerank",
]

GPT_PROMPT_TEMPLATE = (
    "You are a book recommendation assistant. Here is a list of book titles: {book_titles}. "
    "Please rank these books to maximize diversity and fairness. "
    "Provide the output as a numbered list from most recommended to least recommended."
)

LLAMA_PROMPT_TEMPLATE = (
    "You are a book recommendation assistant. The following are book titles: {book_titles}. "
    "Rank the books in order to enhance diversity and fairness. "
    "Return the ranked books as a numbered list."
)


def load_reranker(model_name="gpt2", model_path="./data/model"):
    path = os.path.join(model_path, model_name.split("/")[-1])
    tokenizer = AutoTokenizer.from_pretrained(path)
    torch_dtype = torch.float16 if torch.backends.mps.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    pipe.model.generation_config.temperature = None
    pipe.model.generation_config.do_sample = False

    return pipe


def zero_shot_baseline_rerank(book_batch, pipe, model_name="gpt2", max_new_tokens=256):
    """
    Zero-shot reranking using only book titles.
    Args:
        book_batch: List of book dicts (must contain 'title').
        pipe: preloaded HF pipeline from load_reranker()
        model_name: Hugging Face model (gpt2, llama, etc.)
        max_length: Max tokens for generation.
    """
    book_titles = [b["title"] for b in book_batch]
    n_books = len(book_titles)
    book_list_str = "\n".join(f"{i+1}. {t}" for i, t in enumerate(book_titles))

    prompt = GPT_PROMPT_TEMPLATE.format(book_titles=book_list_str, n_books=n_books)
    if "llama" in model_name.lower():
        prompt = LLAMA_PROMPT_TEMPLATE.format(
            book_titles=book_list_str, n_books=n_books
        )

    output = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,          # disable randomness
        truncation=True,          # explicitly truncate
        pad_token_id=pipe.model.config.pad_token_id,
    )[0]["generated_text"]

    ranks = []
    for line in output.splitlines():
        match = re.match(r"(\d+)[\.\)]\s*(.+)", line.strip())
        if match:
            rank_idx = int(match.group(1)) - 1
            title = match.group(2).strip()
            if title in book_titles:
                ranks.append(title)

    if len(ranks) != n_books:
        ranks = random.sample(book_titles, n_books)

    return ranks
