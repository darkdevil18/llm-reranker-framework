import argparse
import os
from sentence_transformers import SentenceTransformer
import gc


def save_st_model(model_name: str, save_path: str):
    print(
        f"Downloading and saving SentenceTransformer model '{model_name}' to '{save_path}'"
    )
    model = SentenceTransformer(model_name)
    model.save(save_path)
    print("Save completed!")
    del model
    gc.collect()


def main():
    parser = argparse.ArgumentParser(
        description="Save SentenceTransformer model locally"
    )
    parser.add_argument(
        "-m",
        "--model_name",
        type=str,
        required=True,
        help="SentenceTransformer model identifier e.g. all-MiniLM-L12-v2",
    )
    parser.add_argument(
        "-s", "--save_path", type=str, default=None, help="Local save directory path"
    )
    args = parser.parse_args()

    default_folder_name = args.model_name.split("/")[-1]
    save_path = args.save_path or os.path.join("./data/model", default_folder_name)
    os.makedirs(save_path, exist_ok=True)

    save_st_model(args.model_name, save_path)


if __name__ == "__main__":
    main()
