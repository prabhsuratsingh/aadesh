"""Publish the merged model (and optional GGUF) to Hugging Face and Kaggle.

The model card (MODEL_CARD.md) is copied into the upload as README.md.
Run on the GPU box after scripts/merge_adapter.py (see docs/RELEASE.md).

    pip install huggingface_hub kagglehub

    # Hugging Face: needs HF_TOKEN with write access (huggingface.co/settings/tokens)
    python scripts/upload_release.py hf --model-dir checkpoints/v2/merged \
        --repo YOUR_HF_USER/aadesh-qwen3.5-4b [--gguf checkpoints/v2/aadesh-q4_k_m.gguf] [--private]

    # Kaggle: needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY
    python scripts/upload_release.py kaggle --model-dir checkpoints/v2/merged \
        --handle YOUR_KAGGLE_USER/aadesh/transformers/qwen3.5-4b

NOTE: written against huggingface_hub (create_repo, upload_folder, upload_file)
and kagglehub (model_upload); not run against the live services from here.
"""

import argparse
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CARD = os.path.join(ROOT, "MODEL_CARD.md")


def stage(model_dir: str, repo_label: str) -> str:
    """Copy the model card into the folder as README.md, filling in the repo id."""
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        sys.exit(f"{model_dir} has no config.json; run scripts/merge_adapter.py first")
    card = open(CARD, encoding="utf-8").read()
    if repo_label:
        card = card.replace("YOUR_HF_USER/aadesh-qwen3.5-4b", repo_label)
    with open(os.path.join(model_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    for name in ("LICENSE",):
        src = os.path.join(ROOT, name)
        if os.path.exists(src):
            shutil.copy(src, model_dir)
    return model_dir


def cmd_hf(a):
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        sys.exit("export HF_TOKEN=... (a write token from huggingface.co/settings/tokens)")
    api = HfApi()
    stage(a.model_dir, a.repo)
    api.create_repo(a.repo, private=a.private, exist_ok=True, repo_type="model")
    api.upload_folder(folder_path=a.model_dir, repo_id=a.repo, repo_type="model",
                      commit_message="Aadesh-4B release", ignore_patterns=["*.tgz", "*.zst", "*_unpacked/*"])
    if a.gguf:
        api.upload_file(path_or_fileobj=a.gguf, path_in_repo=os.path.basename(a.gguf), repo_id=a.repo)
    print(f"done: https://huggingface.co/{a.repo}")


def cmd_kaggle(a):
    import kagglehub
    stage(a.model_dir, a.hf_repo or "")
    kagglehub.model_upload(a.handle, a.model_dir, license_name="Apache 2.0",
                           version_notes=a.notes)
    owner, model = a.handle.split("/")[:2]
    print(f"done: https://www.kaggle.com/models/{owner}/{model}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("hf")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--repo", required=True, help="user/name on Hugging Face")
    s.add_argument("--gguf", help="optional GGUF file to add")
    s.add_argument("--private", action="store_true")
    s.set_defaults(func=cmd_hf)
    s = sub.add_parser("kaggle")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--handle", required=True, help="owner/model/framework/variation, e.g. me/aadesh/transformers/qwen3.5-4b")
    s.add_argument("--hf-repo", help="Hugging Face repo id, to fill links in the card")
    s.add_argument("--notes", default="Aadesh-4B v2: SFT with AutoScientist on 16,362 simulator-checked rows")
    s.set_defaults(func=cmd_kaggle)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
