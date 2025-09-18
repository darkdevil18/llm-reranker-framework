import os
import torch
import logging
from typing import Optional, List, Dict, Union
import numpy as np
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

transformers.logging.set_verbosity_error()
transformers.logging.set_verbosity_warning()
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger()


class BookReRanker:
    def __init__(
        self,
        model_name: str = "gpt2",
        genre_embedding_model_name: str = "all-MiniLM-L6-v2",
        model_path: str = "./data/model",
        device: Optional[str] = None,
    ):
        """Initialize the book reranker with either model objects or model names.

        Args:
            model_name: Name of the LLM (to be loaded from the model_path)
            genre_embedding_model_name: Name of sentence transformer model (to be loaded from model_path)
            model_path: Path where all the models are saved; must be same for both LLM and sentence transformer
            device: Device to use ('cuda', 'mps' or 'cpu')
        """
        logger = logging.getLogger()
        if device is not None:
            self.device = torch.device(device)
        else:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")

        self.model_path = model_path

        try:
            self._init_main_model(model_name)
            self._init_genre_model(genre_embedding_model_name)
            self._init_prompt_templates()
            logger.info("BookReRanker initialized successfully")
        except Exception as e:
            logger.error(f"Initialization failed: {str(e)}")
            raise

    def _init_main_model(self, model_name: str):
        """Initialize the main language model."""
        logger = logging.getLogger()
        try:
            if model_name is None:
                raise ValueError("model_name must be provided")

            local_model_folder = os.path.join(
                self.model_path, model_name.split("/")[-1]
            )
            if not os.path.isdir(local_model_folder):
                raise FileNotFoundError(
                    f"Model folder not found at '{local_model_folder}'"
                )

            self.llm_model = AutoModelForCausalLM.from_pretrained(
                local_model_folder
            ).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(local_model_folder)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model_type = self._detect_model_type_from_name(model_name)
        except Exception as e:
            logger.error(f"Failed to initialize main model: {str(e)}")
            raise

    def _detect_model_type_from_name(self, model_name: str) -> str:
        """Detect model type from model name for prompt templating."""
        logger = logging.getLogger()
        model_name = model_name.lower()
        if "gpt" in model_name:
            return "gpt"
        elif "llama" in model_name or "mistral" in model_name:
            return "llama"
        elif "phi" in model_name:
            return "gpt"
        return "default"

    def _detect_model_type(self, tokenizer) -> str:
        """Detect model type from tokenizer configuration."""
        try:
            if hasattr(tokenizer, "chat_template"):
                if "llama" in str(tokenizer.chat_template).lower():
                    return "llama"
                elif "gpt" in str(tokenizer.chat_template).lower():
                    return "gpt"

            tokenizer_class = str(tokenizer.__class__).lower()
            if "llama" in tokenizer_class:
                return "llama"
            elif "gpt" in tokenizer_class:
                return "gpt"

            return "default"
        except Exception:
            return "default"

    def _init_genre_model(self, genre_model_name: str):
        """Initialize the genre embedding model."""
        logger = logging.getLogger()
        try:
            genre_model_path = os.path.join(self.model_path, genre_model_name)
            if not os.path.isdir(genre_model_path):
                raise FileNotFoundError(
                    f"Genre model folder not found at '{genre_model_path}'"
                )

            self.genre_model = SentenceTransformer(genre_model_path, device=self.device)
        except Exception as e:
            logger.error(f"Failed to initialize genre model: {str(e)}")
            raise

    def _init_prompt_templates(self):
        """Initialize prompt templates based on model type."""
        self.system_prompt = (
            "<<SYS>>\n"
            "You are a helpful, respectful and honest assistant for book recommendations. "
            "Always answer as helpfully as possible, while being safe. Your recommendations "
            "should not include any harmful or inappropriate content. Please ensure that your "
            "responses are socially unbiased and positive in nature.\n"
            "<</SYS>>\n"
        )

        self.prompt_templates = {
            "gpt": "User Preference: {user_pref}\nBook: {title}\nGenres: {genres}\nDescription: {description}",
            "llama": (
                "[INST] {system_prompt}\n"
                "Given the user preference: '{user_pref}'\n"
                "Evaluate this book for recommendation:\n"
                "Title: {title}\n"
                "Genres: {genres}\n"
                "Description: {description}\n"
                "Provide your evaluation score. [/INST]"
            ),
            "default": "User Preference: {user_pref}\nBook Information:\n- Title: {title}\n- Genres: {genres}\n- Description: {description}",
        }

    def _get_model_specific_prompt(self, user_pref: str, book: Dict) -> str:
        """Generate the appropriate prompt for the current model."""
        logger = logging.getLogger()
        try:
            description = str(book.get("description", ""))[
                :500
            ]  # Truncate and ensure string
            template = self.prompt_templates.get(
                self.model_type, self.prompt_templates["default"]
            )

            return template.format(
                system_prompt=self.system_prompt,
                user_pref=str(user_pref),
                title=str(book.get("title", "Unknown Title")),
                genres=str(book.get("genres", "Unknown Genre")),
                description=description,
            )
        except Exception as e:
            logger.warning(f"Failed to generate prompt: {str(e)}")
            return f"Book: {book.get('title', 'Unknown')}"

    def _safe_extract(
        self, data: Dict, key: str, default: Union[float, int], dtype: type
    ) -> Union[float, int]:
        """Safely extract and convert values from dictionary."""
        try:
            value = data.get(key, default)
            if value is None:
                return default
            return dtype(value)
        except (ValueError, TypeError):
            return default

    def _calculate_bayesian_scores(self, books: List[Dict]) -> np.ndarray:
        """Compute Bayesian average ratings."""
        logger = logging.getLogger()
        try:
            if not books:
                return np.array([])

            ratings = []
            counts = []

            for book in books:
                rating = self._safe_extract(book, "average_rating", 3.5, float)
                count = self._safe_extract(book, "ratings_count", 0, int)
                ratings.append(rating)
                counts.append(count)

            ratings = np.array(ratings, dtype=np.float64)
            counts = np.array(counts, dtype=np.float64)

            if len(ratings) == 0:
                return np.array([])

            global_avg = np.nanmedian(ratings)
            min_votes = (
                max(100, int(np.nanmean(counts) * 0.1)) if len(counts) > 0 else 100
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                bayesian_scores = (counts / (counts + min_votes)) * ratings
                bayesian_scores += (min_votes / (counts + min_votes)) * global_avg
                bayesian_scores[~np.isfinite(bayesian_scores)] = global_avg

            return bayesian_scores
        except Exception as e:
            logger.error(f"Error in Bayesian score calculation: {str(e)}")
            return np.zeros(len(books)) if books else np.array([])

    def _compute_genre_similarity(
        self, user_pref: str, books: List[Dict]
    ) -> np.ndarray:
        """Calculate genre similarity scores."""
        logger = logging.getLogger()
        try:
            if not books:
                return np.array([])

            genre_texts = []
            for book in books:
                genres = str(book.get("genres", ""))
                genre_texts.append(genres)

            genre_embeds = self.genre_model.encode(genre_texts)
            user_embed = self.genre_model.encode(user_pref)
            return cosine_similarity(user_embed.reshape(1, -1), genre_embeds)[0]
        except Exception as e:
            logger.error(f"Error in genre similarity calculation: {str(e)}")
            return np.zeros(len(books)) if books else np.array([])

    def _compute_nll_scores(self, user_pref: str, books: List[Dict]) -> List[float]:
        """Calculate negative log-likelihood scores."""
        logger = logging.getLogger()
        nll_scores = []
        if not books:
            return nll_scores

        for book in books:
            try:
                text = self._get_model_specific_prompt(user_pref, book)
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                    padding=True,
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.llm_model(**inputs, labels=inputs["input_ids"])
                    nll = (
                        -outputs.logits.log_softmax(dim=-1)
                        .gather(-1, inputs["input_ids"].unsqueeze(-1))
                        .mean()
                        .item()
                    )
                nll_scores.append(nll)
            except Exception as e:
                logger.warning(f"Error processing book {book.get('title')}: {str(e)}")
                nll_scores.append(10.0)  # High penalty for failed processing

        return nll_scores

    def _normalize_scores(
        self, scores: np.ndarray, higher_better: bool = False
    ) -> np.ndarray:
        """Normalize scores to [0, 1] range."""
        logger = logging.getLogger()
        try:
            scores = np.array(scores, dtype=np.float64)
            if len(scores) == 0:
                return scores

            min_val = np.nanmin(scores)
            max_val = np.nanmax(scores)

            if np.isclose(min_val, max_val):
                return np.ones_like(scores) if higher_better else np.zeros_like(scores)

            if higher_better:
                return (scores - min_val) / (max_val - min_val + 1e-8)
            else:
                return 1 - (scores - min_val) / (max_val - min_val + 1e-8)
        except Exception as e:
            logger.error(f"Error normalizing scores: {str(e)}")
            return np.zeros_like(scores)

    def _combine_scores(
        self,
        nll_scores: List[float],
        genre_scores: np.ndarray,
        rating_scores: np.ndarray,
        weights: tuple,
    ) -> np.ndarray:
        """Combine normalized scores with given weights."""
        logger = logging.getLogger()
        try:
            weights = np.array(weights, dtype=np.float64)
            weights = weights / weights.sum()  # Normalize weights

            nll_normalized = self._normalize_scores(nll_scores)
            genre_normalized = self._normalize_scores(genre_scores, higher_better=True)
            rating_normalized = self._normalize_scores(
                rating_scores, higher_better=True
            )

            return (
                weights[0] * nll_normalized
                + weights[1] * genre_normalized
                + weights[2] * rating_normalized
            )
        except Exception as e:
            logger.error(f"Error combining scores: {str(e)}")
            return np.zeros(len(nll_scores)) if nll_scores else np.array([])

    def rerank(
        self,
        user_pref: str,
        book_batch: List[Dict],
        top_k: Optional[int] = None,
        weights: tuple = (0.6, 0.3, 0.1),
    ) -> List[Dict]:
        """Main reranking method with comprehensive error handling.

        Args:
            user_pref: User preference text
            book_batch: List of book dictionaries
            top_k: Number of top results to return (None for all)
            weights: Tuple of weights for (NLL, Genre, Rating)

        Returns:
            List of ranked book dictionaries
        """
        logger = logging.getLogger()
        try:
            # Input validation
            if not isinstance(book_batch, list):
                raise ValueError("book_batch must be a list")

            if not book_batch:
                return []

            if not all(isinstance(b, dict) for b in book_batch):
                raise ValueError("All items in book_batch must be dictionaries")

            if not isinstance(user_pref, str):
                raise ValueError("user_pref must be a string")

            # Calculate scores
            genre_scores = self._compute_genre_similarity(user_pref, book_batch)
            nll_scores = self._compute_nll_scores(user_pref, book_batch)
            rating_scores = self._calculate_bayesian_scores(book_batch)

            # Ensure all scores have the same length
            min_length = min(len(genre_scores), len(nll_scores), len(rating_scores))
            combined_scores = self._combine_scores(
                nll_scores[:min_length],
                genre_scores[:min_length],
                rating_scores[:min_length],
                weights,
            )

            # Determine top_k
            if top_k is None or top_k <= 0:
                top_k = len(combined_scores)
            top_k = min(top_k, len(combined_scores))

            # Return ranked results
            ranked_indices = np.argsort(combined_scores)[::-1][:top_k]
            logger.info("Ranking completed.")
            return [book_batch[i] for i in ranked_indices]

        except Exception as e:
            logger.error(f"Reranking failed: {str(e)}")
            return book_batch[:top_k] if book_batch else []
