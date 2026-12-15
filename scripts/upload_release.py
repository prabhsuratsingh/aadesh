"""Publish the merged model (and optional GGUF) to Hugging Face and Kaggle.

The model card (MODEL_CARD.md) is copied into the upload as README.md.
Run on the GPU box after scripts/merge_adapter.py (see docs/RELEASE.md).

    pip install huggingface_hub kagglehub

    # Before a new version: tag what is on main now, so it stays downloadable
    python scripts/upload_release.py hf-tag --repo YOUR_HF_USER/aadesh-qwen3.5-4b --tag v4

    # Hugging Face: needs HF_TOKEN with write access (huggingface.co/settings/tokens)
    python scripts/upload_release.py hf --model-dir checkpoints/v2/merged \
        --repo YOUR_HF_USER/aadesh-qwen3.5-4b [--gguf checkpoints/v2/aadesh-q4_k_m.gguf] [--private]

    # Kaggle: needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY
    python scripts/upload_release.py kaggle --model-dir checkpoints/v2/merged \
        --handle YOUR_KAGGLE_USER/aadesh/transformers/qwen3.5-4b

    # Kaggle page text (model_upload only sends files): needs `pip install kaggle`
    python scripts/upload_release.py kaggle-docs --public \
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
                      commit_message=f"Aadesh-4B {a.version} release", ignore_patterns=["*.tgz", "*.zst", "*_unpacked/*"])
    if a.gguf:
        api.upload_file(path_or_fileobj=a.gguf, path_in_repo=os.path.basename(a.gguf), repo_id=a.repo)
    else:
        stale = [f for f in api.list_repo_files(a.repo) if f.endswith(".gguf")]
        for f in stale:  # an old version's GGUF must not sit next to new weights
            api.delete_file(f, repo_id=a.repo, commit_message=f"remove {f} (built from an older version)")
            print(f"removed stale {f} (it stays available under the older tag)")
    print(f"done: https://huggingface.co/{a.repo}")


def cmd_hf_tag(a):
    """Tag what is on main now (e.g. v4) before a new version overwrites it."""
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        sys.exit("export HF_TOKEN=... (a write token from huggingface.co/settings/tokens)")
    api = HfApi()
    tags = [t.name for t in api.list_repo_refs(a.repo).tags]
    if a.tag in tags:
        sys.exit(f"tag {a.tag} already exists on {a.repo}: {tags}")
    api.create_tag(a.repo, tag=a.tag, revision="main", tag_message=a.message or f"{a.tag} release")
    print(f"tagged current main of {a.repo} as {a.tag}; tags now: {tags + [a.tag]}")


def cmd_kaggle(a):
    import kagglehub
    stage(a.model_dir, a.hf_repo or "")
    kagglehub.model_upload(a.handle, a.model_dir, license_name="Apache 2.0",
                           version_notes=a.notes)
    owner, model = a.handle.split("/")[:2]
    print(f"done: https://www.kaggle.com/models/{owner}/{model}")


def _card_body() -> str:
    """Model card without the Hugging Face YAML header (Kaggle shows it as text)."""
    card = open(CARD, encoding="utf-8").read()
    if card.startswith("---"):
        card = card.split("---", 2)[2]
    return card.strip() + "\n"


def _section(body: str, heading: str) -> str:
    """Text of one '## heading' section, including its subsections."""
    lines, out, on = body.splitlines(), [], False
    for line in lines:
        if line.startswith("## "):
            if on:
                break
            on = line[3:].strip().lower() == heading.lower()
            continue
        if on:
            out.append(line)
    return "\n".join(out).strip() + "\n"


def _kaggle(*args):
    import subprocess
    print("+ kaggle " + " ".join(args))
    subprocess.run(["kaggle", *args], check=True)


def cmd_kaggle_docs(a):
    """Fill in the Kaggle model page (overview) and the variation page (usage).

    kagglehub.model_upload only uploads files; the page text lives in Kaggle's
    metadata, which the kaggle CLI edits with a get -> edit json -> update cycle.
    """
    import json
    import tempfile
    owner, model, framework, variation = a.handle.split("/")
    body = _card_body()

    with tempfile.TemporaryDirectory() as d:
        _kaggle("models", "get", f"{owner}/{model}", "-p", d)
        path = os.path.join(d, "model-metadata.json")
        meta = json.load(open(path, encoding="utf-8"))
        meta["title"] = a.title
        meta["subtitle"] = a.subtitle
        meta["description"] = body
        if a.public:
            meta["isPrivate"] = False
        json.dump(meta, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        _kaggle("models", "update", "-p", d)

    with tempfile.TemporaryDirectory() as d:
        _kaggle("models", "instances", "get", f"{owner}/{model}/{framework}/{variation}", "-p", d)
        path = os.path.join(d, "model-instance-metadata.json")
        meta = json.load(open(path, encoding="utf-8"))
        meta["overview"] = (
            f"Merged bf16 weights of Aadesh-4B {a.version} (Qwen3.5-4B + AutoScientist LoRA). "
            "Load with transformers or vLLM; turn thinking off (enable_thinking=False)."
        )
        meta["usage"] = _section(body, "How to use")
        json.dump(meta, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        _kaggle("models", "instances", "update", "-p", d)
    print(f"done: https://www.kaggle.com/models/{owner}/{model}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("hf")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--repo", required=True, help="user/name on Hugging Face")
    s.add_argument("--gguf", help="optional GGUF file to add")
    s.add_argument("--private", action="store_true")
    s.add_argument("--version", default="v5")
    s.set_defaults(func=cmd_hf)
    s = sub.add_parser("kaggle")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--handle", required=True, help="owner/model/framework/variation, e.g. me/aadesh/transformers/qwen3.5-4b")
    s.add_argument("--hf-repo", help="Hugging Face repo id, to fill links in the card")
    s.add_argument("--notes", default="Aadesh-4B v5: planner + world model (imagine before acting); "
                   "SFT with AutoScientist on 31,743 simulator-checked rows")
    s.set_defaults(func=cmd_kaggle)
    s = sub.add_parser("kaggle-docs", help="fill in the Kaggle model page text from MODEL_CARD.md")
    s.add_argument("--handle", required=True, help="owner/model/framework/variation")
    s.add_argument("--title", default="Aadesh-4B")
    s.add_argument("--subtitle", default="Multilingual, safety-aware robot command model that imagines before it acts")
    s.add_argument("--public", action="store_true", help="also make the model public")
    s.add_argument("--version", default="v5")
    s.set_defaults(func=cmd_kaggle_docs)
    s = sub.add_parser("hf-tag", help="tag the current main (e.g. v4) before uploading a new version")
    s.add_argument("--repo", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--message")
    s.set_defaults(func=cmd_hf_tag)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
