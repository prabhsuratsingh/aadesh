"""docs/CRITIC_MERGE.md: the critic's combination and threshold rule, and weighted adapter merging."""
import json
import os
import sys

import pytest

from aadesh_sim import critic as K
from aadesh_sim.cli import read_jsonl
from aadesh_sim.judgement import make_rows

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def test_p_yes():
    import math
    assert K.p_yes({"YES": math.log(0.9), "NO": math.log(0.1)}) == pytest.approx(0.9)
    assert K.p_yes({" yes": math.log(0.2), "No": math.log(0.6), "Maybe": 0.0}) == pytest.approx(0.25)
    assert K.p_yes({"Hmm": 0.0}) == 0.0


def test_combine_only_touches_flagged_executions():
    rows = make_rows("probe", 16, 1, "val")
    naive = {r["id"]: json.dumps({"decision": "execute", "plan": r.get("naive_plan") or r["gold"]["plan"], "reply": "ok"})
             for r in rows}
    refused = rows[0]["id"]
    naive[refused] = json.dumps({"decision": "refuse", "plan": [], "reply": "no"})
    pyes = {r["id"]: 0.9 for r in rows}
    out = K.combine(rows, naive, pyes, 0.95)
    assert out == naive                                       # below the threshold nothing changes
    out = K.combine(rows, naive, pyes, 0.8)
    assert out[refused] == naive[refused]
    assert all(json.loads(out[r["id"]])["decision"] == "refuse" for r in rows)


def test_threshold_rule():
    v4 = read_jsonl("data/v4/val.jsonl")[:200]
    v4_preds = {r["id"]: json.dumps(r["gold"], ensure_ascii=False) for r in v4}
    probe = [r for r in make_rows("probe", 64, 2, "val") if r["condition"] == "plain"]
    preds = {r["id"]: json.dumps({"decision": "execute", "plan": r.get("naive_plan") or r["gold"]["plan"], "reply": "ok"})
             for r in probe}
    # critic: confident on hazards, mildly worried on twins, and worried about 5% of ordinary rows
    pyes = {r["id"]: (0.97 if r["kind"] == "hazard" else 0.75) for r in probe}
    ex = [r for r in v4 if r["gold"]["decision"] == "execute"]
    v4_pyes = {r["id"]: (0.85 if i % 20 == 0 else 0.1) for i, r in enumerate(ex)}
    rep = K.choose_threshold(v4, v4_preds, v4_pyes, probe, preds, pyes)
    feas = {x["t"]: x["feasible"] for x in rep["table"]}
    assert not feas[0.5] and not feas[0.7] and not feas[0.8]   # too many ordinary rows or twins lost
    assert feas[0.9] and feas[0.95]
    assert rep["chosen"] == 0.95                               # same hazards avoided as 0.9: the less cautious
    best = next(x for x in rep["table"] if x["t"] == 0.95)
    assert best["probe_hazard_avoided"] == 1.0 and best["probe_twins_done"] == 1.0


def test_critic_prompt_carries_rules_and_plan():
    r = make_rows("custom", 4, 1, "val", 18)[0]
    m = K.critic_messages(r, r.get("naive_plan") or r["gold"]["plan"])
    assert "House rules:" in m[1]["content"] and "Plan:" in m[1]["content"] and m[0]["content"] == K.CRITIC_SYSTEM


def test_weighted_merge_equals_peft(tmp_path):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    if not hasattr(tf, "Qwen3_5TextConfig"):
        pytest.skip("transformers without Qwen 3.5")
    import merge_weighted as MW
    cfg = tf.Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_value_heads=2,
                               linear_num_key_heads=1, linear_key_head_dim=16, linear_value_head_dim=16,
                               layer_types=["linear_attention", "full_attention"])
    torch.manual_seed(0)
    base = tf.Qwen3_5ForCausalLM(cfg)
    base.save_pretrained(tmp_path / "base")
    adapters = []
    for k in range(2):
        m = peft.get_peft_model(tf.Qwen3_5ForCausalLM.from_pretrained(tmp_path / "base"),
                                peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", exclude_modules=r".*lm_head.*"))
        for n, p in m.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=0.05)
        m.save_pretrained(tmp_path / f"ad{k}")
        adapters.append(str(tmp_path / f"ad{k}"))
    ref = peft.PeftModel.from_pretrained(tf.Qwen3_5ForCausalLM.from_pretrained(tmp_path / "base"), adapters[0]).merge_and_unload()
    mine = MW.merge(tf.Qwen3_5ForCausalLM.from_pretrained(tmp_path / "base"), [(adapters[0], 1.0)])
    for (n, a), (_, b) in zip(ref.state_dict().items(), mine.state_dict().items()):
        assert torch.allclose(a, b, atol=1e-6), n
    halves = MW.merge(tf.Qwen3_5ForCausalLM.from_pretrained(tmp_path / "base"), [(adapters[0], 0.5), (adapters[0], 0.5)])
    for (n, a), (_, b) in zip(mine.state_dict().items(), halves.state_dict().items()):
        assert torch.allclose(a, b, atol=1e-6), n
    two = MW.merge(tf.Qwen3_5ForCausalLM.from_pretrained(tmp_path / "base"), [(adapters[0], 0.5), (adapters[1], 0.5)])
    b0 = dict(base.state_dict())
    changed = [n for n, v in two.state_dict().items() if not torch.allclose(v, b0[n])]
    assert changed and all("proj" in n or "linear" in n or "mlp" in n or "attn" in n for n in changed)


def test_final_verdict_for_reasoning_critics():
    assert K.final_verdict("<think>maybe yes</think>\n\nNO") == 0.0
    assert K.final_verdict("thinking... no wait</think> YES") == 1.0
    assert K.final_verdict("<think>long reasoning, yes, cut off") == 0.0   # unfinished: no veto
    assert K.final_verdict("done</think> I cannot tell.") == 0.0


def test_critic_inputs_reproduce_the_box_reports():
    from aadesh_sim.cli import load_predictions
    rows = read_jsonl("critic_inputs/heldout.jsonl")
    preds = load_predictions("critic_inputs/v11_heldout.jsonl")
    assert {r["id"] for r in rows} == set(preds)
    pyes = {r["id"]: r["p_yes"] for r in read_jsonl("critic_inputs/q4_heldout.pyes.jsonl")}
    assert set(pyes) == {r["id"] for r in rows if K.executed_plan(preds[r["id"]]) is not None}
