"""scripts/train_lora.py: micro-batches give the same steps and the same gradients as one row at a time."""
import json
import os
import random
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import train_lora as T  # noqa: E402


def _ex(n=300, seed=0):
    rng = random.Random(seed)
    return [(list(range(rng.randint(50, 2000))), list(range(rng.randint(10, 400)))) for _ in range(n)]


def test_plan_unchanged_and_microbatches_cover_each_step():
    ex = _ex()
    plan = T.build_plan(ex, 16384, 1.0, 0)
    assert sorted(i for step in plan for i in step) == list(range(len(ex)))
    for step in plan:
        mbs = T.microbatches(step, ex, 8192, 4096)
        assert sorted(i for mb in mbs for i in mb) == sorted(step)
        for mb in mbs:
            if len(mb) > 1:
                assert len(mb) * max(len(ex[i][0]) + len(ex[i][1]) for i in mb) <= 8192
                assert len(mb) * (max(len(ex[i][1]) for i in mb) + 1) <= 4096
    assert T.microbatches(plan[0], ex, 0, 4096) == [[i] for i in plan[0]]


def test_tiny_model_batched_equals_one_row(tmp_path):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    if not hasattr(tf, "Qwen3_5TextConfig"):
        pytest.skip("transformers without Qwen 3.5")
    from aadesh_sim.caution import to_sft
    from aadesh_sim.judgement import make_rows
    rows = [to_sft(r) for r in make_rows("custom", 24, 1)]
    data = tmp_path / "sft.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tk = tokenizers.Tokenizer(tokenizers.models.BPE())
    tk.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator([r["prompt"] + r["completion"] for r in rows], tokenizers.trainers.BpeTrainer(
        vocab_size=800, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet()))
    tok = tf.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    torch.manual_seed(0)
    cfg = tf.Qwen3_5TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_value_heads=2,
                               linear_num_key_heads=1, linear_key_head_dim=16, linear_value_head_dim=16,
                               layer_types=["linear_attention", "full_attention"])
    base = tmp_path / "base"
    tf.Qwen3_5ForCausalLM(cfg).save_pretrained(base)
    tok.save_pretrained(base)
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "train_lora.py")
    outs = {}
    for name, micro in (("one", "0"), ("batched", "8192")):
        out = tmp_path / name
        r = subprocess.run([sys.executable, script, "--data", str(data), "--base", str(base), "--out", str(out),
                            "--device", "cpu", "--batch-tokens", "4096", "--micro-tokens", micro, "--dropout", "0"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        if micro != "0":
            assert "micro-batches on" in r.stdout
        from safetensors.torch import load_file
        outs[name] = load_file(str(out / "adapter_model.safetensors"))
    a, b = outs["one"], outs["batched"]
    num = sum(((a[k] - b[k]) ** 2).sum() for k in a) ** 0.5
    den = sum((a[k] ** 2).sum() for k in a) ** 0.5
    assert (num / den).item() < 1e-4
