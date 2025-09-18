import os
import re
from datasets import load_dataset
import pickle

EXCLUDE_GENRES_EXACT = {
    "to-read",
    "currently-reading",
    "my-library",
    "books-i-own",
    "library-book",
    "ebook",
    "audiobook",
    "audio-book",
    "paperback",
    "hardback",
    "wish-list",
    "unfinished",
    "have",
    "my-books",
    "home",
    "books",
    "favorites",
    "default",
    "ficton",
    "bookclub",
    "book-club",
    "tbi-book-club",
    "book-group",
    "listened",
    "audio",
    "audio-books",
    "library",
    "gave-up",
}

EXCLUDE_STARTS_WITH = {"read-", "read-in-", "own"}

GENRE_NORMALIZATION = {
    "general": "fiction",
    "novel": "fiction",
    "novels": "fiction",
    "general-fiction": "fiction",
    "adult-fiction": "fiction",
    "historical": "historical-fiction",
    "history": "historical-fiction",
    "nonfiction": "non-fiction",
    "ya": "young-adult",
    "sci-fi": "science-fiction",
}

APPROVED_GENRES = {
    "fiction",
    "romance",
    "fantasy",
    "mystery",
    "historical-fiction",
    "young-adult",
    "literature",
    "adventure",
    "thriller",
    "science-fiction",
    "suspense",
    "paranormal",
    "crime",
    "drama",
    "humor",
    "contemporary",
    "contemporary-fiction",
    "contemporary-romance",
    "classics",
    "non-fiction",
    "adult",
}


def clean_genres_list(genres_list):
    cleaned = []
    for g in genres_list:
        g = g.strip().lower()

        if g in EXCLUDE_GENRES_EXACT:
            continue

        if any(g.startswith(prefix) for prefix in EXCLUDE_STARTS_WITH):
            continue

        unified = GENRE_NORMALIZATION.get(g, g)

        if unified in APPROVED_GENRES and unified not in cleaned:
            cleaned.append(unified)

    return ", ".join(cleaned) if cleaned else "unknown"


def prepare_goodreads(sample):
    authors = (
        ", ".join(sample["author_names"])
        if sample["author_names"]
        else "unknown author"
    )
    genres = clean_genres_list(sample["genres"])
    genres = genres if genres else "general"
    desc = sample["description"] if sample["description"] else "no description"

    try:
        average_rating = float(sample["average_rating"])
    except:
        average_rating = 3.0

    ratings_count = (
        int(sample["ratings_count"]) if sample["ratings_count"].isnumeric() else 0
    )

    return {
        "author_names": authors,
        "genres": genres,
        "description": desc,
        "ratings_count": ratings_count,
        "average_rating": average_rating,
    }


def is_english(text):
    pattern = r"^[\u0000-\u024F\s.,!?\'\";:\-\(\)\[\]0-9]+$"
    return bool(re.fullmatch(pattern, text))


cols_to_remove = [
    "book_id",
    "isbn13",
    "isbn",
    "author_ids",
    "text_reviews_count",
    "publication_month",
    "publication_day",
    "publisher",
    "language_code",
    "num_pages",
    "format",
    "work_id",
    "original_title",
    "original_publication_year",
    "original_language_id",
]


if __name__ == "__main__":
    ds = load_dataset("liyucheng/goodreads", "books", split="train")
    ds = ds.map(
        prepare_goodreads, remove_columns=cols_to_remove, num_proc=os.cpu_count()
    )
    ds = ds.filter(lambda ex: is_english(ex["title"]))

    ds.save_to_disk("./data/datasets/goodreads_english_only", num_shards=10)

    title_to_details = {ex["title"]: ex for ex in ds}

    save_path = "./data/mappings"
    os.makedirs(save_path, exist_ok=True)

    with open(f"{save_path}/title_to_details.pkl", "wb") as f:
        pickle.dump(title_to_details, f)

    print(f"Mappings saved successfully to {save_path}!")
