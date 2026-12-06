"""Optional Stage 2: GRPO with the simulator as the reward, using TRL.

Only run this if Stage 1 (AutoScientist) leaves a clear gap and the hackathon
rules allow extra training on your own GPUs. See docs/TRAINING_INTEGRATION.md.

    pip install -e .[models] trl peft
    python scripts/grpo_trl_example.py --train validated/kept.jsonl \
        --base Qwen/Qwen3.5-4B --adapter ./best-checkpoint --out ./grpo-out

How the reward reaches TRL: every dataset row carries the full example as a
JSON string (``example_json``). TRL passes extra dataset columns to reward
functions as keyword arguments, so the reward function can rebuild the example
and call ``aadesh_sim.compute_reward`` on each completion.

NOTE: this is a starting point that has not been run on a GPU yet. Check the
GRPOConfig argument names against your installed TRL version, and confirm TRL
supports Qwen 3.5's hybrid (Gated DeltaNet) architecture. For a later
AutoScientist warm start, the LoRA adapter must be trained on the *full*
vision-language model, not a text-only load (see Adaption's warm-start docs).
"""

import argparse
import json

from aadesh_sim import compute_reward
from aadesh_sim.prompt import format_messages


def load_dataset_rows(path):
    from datasets import Dataset
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            ex.pop("_warnings", None)
            rows.append({
                "prompt": format_messages(ex["scene"], ex["instruction"]),
                "example_json": json.dumps(ex, ensure_ascii=False),
            })
    return Dataset.from_list(rows)


def simulator_reward(prompts, completions, example_json, **kwargs):
    """TRL reward function: one float per completion."""
    rewards = []
    for comp, ex_json in zip(completions, example_json):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(compute_reward(json.loads(ex_json), text))
    return rewards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", help="Stage 1 LoRA adapter to start from")
    ap.add_argument("--out", default="grpo-out")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty to the starting model")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--use-vllm", action="store_true")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
    peft_config = None
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                                 target_modules="all-linear")

    config = GRPOConfig(
        output_dir=a.out,
        learning_rate=a.lr,
        num_generations=a.generations,
        beta=a.beta,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.generations,
        gradient_accumulation_steps=4,
        max_completion_length=384,
        temperature=1.0,
        logging_steps=10,
        save_steps=200,
        bf16=True,
        use_vllm=a.use_vllm,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=[simulator_reward],
        args=config,
        train_dataset=load_dataset_rows(a.train),
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(a.out)
    print(f"saved to {a.out}. Evaluate with scripts/predict.py --adapter {a.out}, then aadesh-sim evaluate.")


if __name__ == "__main__":
    main()
