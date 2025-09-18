import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import gc


def model_downloader(model_name, save_path):
    model = AutoModelForCausalLM.from_pretrained(model_name, force_download=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, force_download=True)

    model.save_pretrained(save_path)
    print(f"Model saved to {save_path}")

    tokenizer.save_pretrained(save_path)
    print(f"Tokenizer saved to {save_path}")

    del model, tokenizer
    gc.collect()


if __name__ == "__main__":

    models = [
        ("gpt2", "./data/model/gpt2"),
        ("openai-community/gpt2-xl", "./data/model/gpt2-xl"),
        ("meta-llama/Llama-3.2-1B", "./data/model/llama-3.2-1B"),
    ]

    for model_name, save_path in models:
        os.makedirs(save_path, exist_ok=True)
        model_downloader(model_name, save_path)
