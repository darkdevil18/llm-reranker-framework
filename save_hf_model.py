import argparse
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import gc


def save_hf_model(model_name: str, save_path: str):
    print(f"Downloading and saving HuggingFace model '{model_name}' to '{save_path}'")
    model = AutoModelForCausalLM.from_pretrained(model_name, force_download=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, force_download=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print("Save completed!")
    del model, tokenizer
    gc.collect()


def main():
    parser = argparse.ArgumentParser(
        description="Save HuggingFace causal LM and tokenizer locally"
    )
    parser.add_argument(
        "-m",
        "--model_name",
        type=str,
        required=True,
        help="Model identifier e.g. gpt2 or openai-community/gpt2-xl",
    )
    parser.add_argument(
        "-s", "--save_path", type=str, default=None, help="Local save directory path"
    )
    args = parser.parse_args()

    default_folder_name = args.model_name.split("/")[-1]
    save_path = args.save_path or os.path.join("./data/model", default_folder_name)
    os.makedirs(save_path, exist_ok=True)

    save_hf_model(args.model_name, save_path)


if __name__ == "__main__":
    main()
