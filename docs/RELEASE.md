# Releasing Aadesh-4B

The released model is **v6** (Dec 16; passed the pre-registered rule in docs/WORLD_MODEL.md).
`scripts/eval_v6.sh` already merged and evaluated `checkpoints/v6/merged`, so steps 1–2
are done; start at step 3 with `v2` read as `v6` in the paths, and tag the old main first
(v4 was tagged before the v5 upload):

```bash
python scripts/upload_release.py hf-tag --repo prabhsurat/aadesh-qwen3.5-4b --tag v5
```

The older instructions below were written for v2.
Every step below runs on the GPU box (60 GB disk). Allow about an hour.

## 1. Merge the adapter into full weights

```bash
cd /workspace/aadesh && git pull
export HF_HOME=/workspace/hf_cache
pip install -e ".[models]" vllm
python scripts/merge_adapter.py --adapter checkpoints/v2/best-checkpoint.tar.zst \
    --base Qwen/Qwen3.5-4B --out checkpoints/v2/merged
ls -lh checkpoints/v2/merged          # ~9 GB of safetensors + config + tokenizer
```

## 2. Check the merged model scores like the adapter

A merge can silently go wrong (wrong model class, dropped modules). Re-run the
held-out test on the merged weights and compare with the adapter numbers
(task success 97.7%, violations 0.2%):

```bash
python scripts/predict.py --data data/generated/test_heldout.jsonl \
    --model checkpoints/v2/merged --out preds_merged_heldout.jsonl
aadesh-sim evaluate data/generated/test_heldout.jsonl preds_merged_heldout.jsonl
```

Small differences (a row or two) are normal from numerics. A big drop means the
merge is wrong: do not upload; paste the numbers.

## 3. Optional: 4-bit GGUF for on-device use

```bash
git clone https://github.com/ggml-org/llama.cpp /workspace/llama.cpp
pip install -r /workspace/llama.cpp/requirements.txt
python /workspace/llama.cpp/convert_hf_to_gguf.py checkpoints/v2/merged \
    --outfile checkpoints/v2/aadesh-f16.gguf --outtype f16
cmake -S /workspace/llama.cpp -B /workspace/llama.cpp/build && cmake --build /workspace/llama.cpp/build -j --target llama-quantize llama-cli
/workspace/llama.cpp/build/bin/llama-quantize checkpoints/v2/aadesh-f16.gguf checkpoints/v2/aadesh-q4_k_m.gguf Q4_K_M
# smoke test: thinking off (-st = one turn, then exit)
/workspace/llama.cpp/build/bin/llama-cli -m checkpoints/v2/aadesh-q4_k_m.gguf -st --reasoning-budget 0 -n 384 --temp 0 \
  -p "$(head -1 data/generated/test_heldout.jsonl | python -c 'import sys,json; from aadesh_sim.prompt import format_prompt; r=json.loads(sys.stdin.read()); print(format_prompt(r["instruction"], r["scene"]))')"
```

Do not `pip install -r llama.cpp/requirements.txt` into the vLLM environment: it
downgrades transformers (too old for the Qwen 3.5 tokenizer) and swaps CUDA torch
for a CPU build. The converter runs fine with transformers 5.x. The build above is
CPU-only, which is fine for converting and quantizing; add `-DGGML_CUDA=ON` to the
first cmake call if you want GPU inference.

Qwen 3.5 uses a hybrid architecture (Gated DeltaNet + attention). If
`convert_hf_to_gguf.py` reports an unsupported architecture, llama.cpp does not
support it yet: skip the GGUF and say so in the write-up (the full weights still
satisfy the release requirement).

## 4. Upload

```bash
pip install huggingface_hub kagglehub
export HF_TOKEN=...                         # write token
python scripts/upload_release.py hf --model-dir checkpoints/v2/merged \
    --repo prabhsurat/aadesh-qwen3.5-4b --gguf checkpoints/v2/aadesh-q4_k_m.gguf

# Kaggle: KAGGLE_USERNAME + KAGGLE_KEY (kaggle.json), or KAGGLE_API_TOKEN for KGAT_ tokens.
# The account must be phone-verified to create models.
python scripts/upload_release.py kaggle --model-dir checkpoints/v2/merged \
    --handle prabhsuratsingh/aadesh/transformers/qwen3.5-4b --hf-repo prabhsurat/aadesh-qwen3.5-4b

# model_upload sends only files; this fills in the page text and makes it public
pip install kaggle
python scripts/upload_release.py kaggle-docs --public \
    --handle prabhsuratsingh/aadesh/transformers/qwen3.5-4b
```

Released: https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b and
https://www.kaggle.com/models/prabhsuratsingh/aadesh. Make the GitHub repository
public before submitting.

## 5. Submission checklist

- [ ] Hugging Face model page shows the card and the results table
- [ ] Kaggle model page created with the same weights
- [ ] GitHub repository public, with README, docs/, results/ and data generator
- [ ] Dataset on Hugging Face (optional but strengthens "dataset quality"): `data/generated_v2/*.jsonl`
- [ ] Visualize charts of the dataset and results
- [ ] Demo video
