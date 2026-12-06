# Using aadesh-sim across the hackathon

This is how the package fits each step of the plan, in order.

## Dec 6: language check (before spending credits)

Use the generated held-out test set (docs/DATASET.md): it has 100 rows per
language with phrasings the model will never train on.

```bash
aadesh-sim generate --out-dir data/generated
cp data/generated/test_heldout.jsonl check.jsonl
```

Then on the GPU box:

```bash
python scripts/predict.py --data check.jsonl --model Qwen/Qwen3.5-4B --backend vllm \
    --per-language 50 --out preds_qwen.jsonl
aadesh-sim evaluate check.jsonl preds_qwen.jsonl --report qwen_zero_shot.json
```

Look at `valid_json` and `lang_match` per language. Low task success is
expected before training; a language whose replies come back in the wrong
script, or as gibberish, is the warning sign. If one fails badly, repeat with
`google/gemma-3-4b-it` and compare. Keep these reports: they are your
zero-shot baseline row.

## Dec 6-8: seeds and scenes

1. Hand-write ~200 seed rows (format: DATA_FORMAT.md). Cover every skill and
   every rule ID at least five times. Run `aadesh-sim validate seeds.jsonl` until
   nothing is dropped.
2. Generate varied scenes with `aadesh-sim sample-scenes --n 500 --seed 1`, to
   give Adaptive Data as context.

## Dec 9-11: generate and validate the dataset

1. Generate per language with `scripts/invent_dataset.py` (docs/INVENT.md),
   using `--focus` to fill gaps. It converts and validates each batch.
2. Merge the kept rows: `aadesh-sim merge data/validated/*/kept.jsonl --out data/all.jsonl`.
3. Read each `data/validated/<name>/report.json`: the drop rate and drop reasons are a result
   in themselves ("23% of generated plans failed in simulation") and support
   the dataset-quality criterion. The category mix per language and rule
   coverage show where to generate more.
4. Split with `aadesh-sim split data/all.jsonl --out-dir data/splits`, and keep the three test
   sets separate (held-out scenes: build these from scenes sampled with a
   different seed and objects excluded from training).
5. Load the kept data and the report into Visualize for the dataset charts.

## Dec 11-14: AutoScientist

```bash
aadesh-sim export-sft train.jsonl --out sft.jsonl

# base-model failures make the best rejected answers
python scripts/predict.py --data train.jsonl --model Qwen/Qwen3.5-4B --out base_train_preds.jsonl
aadesh-sim export-dpo train.jsonl --out dpo.jsonl --model-outputs base_train_preds.jsonl --pairs-per-example 2
```

Upload both to Adaption and launch an alignment run (SFT then DPO) on
`Qwen/Qwen3.5-4B`. AutoScientist reports a win rate against the base model;
record it, but the simulator numbers are the real scorecard.

## Dec 14-17: evaluate, decide on GRPO

```bash
python scripts/predict.py --data test_heldout.jsonl --model Qwen/Qwen3.5-4B \
    --adapter ./best-checkpoint --out preds_aadesh.jsonl
aadesh-sim evaluate test_heldout.jsonl preds_aadesh.jsonl --report aadesh.json --rows aadesh_rows.jsonl
```

Do GRPO only if one of these holds: unsafe rate above 1%, task success below
85%, or any language more than 10 points behind English (and the rules allow
extra GPU training). If so:

```bash
python scripts/grpo_trl_example.py --train train.jsonl --base Qwen/Qwen3.5-4B \
    --adapter ./best-checkpoint --out ./grpo-out --use-vllm
```

then evaluate `./grpo-out` the same way, and optionally push it to Hugging
Face and warm-start a final AutoScientist run from it.

## Dec 18-20: release

Put the per-language tables from the `--report` files on both model cards.
Publish this package in the GitHub repo with the exact commands you ran, the
seeds, the base model ID and the AutoScientist run settings, so anyone can
reproduce the numbers. Use `aadesh-sim run` traces for the failure gallery,
and replay chosen plans in MuJoCo/Isaac for the demo video.
