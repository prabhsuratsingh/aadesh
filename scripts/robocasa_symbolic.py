"""The RoboCasa hidden track's kept tasks, played with the symbolic track's random view instead of the
camera (no RoboCasa needed): separates "the camera knows less" from "the bridge gets in the way".
Run in the vLLM environment, one model per process:

    /opt/vllm-env/bin/python scripts/robocasa_symbolic.py checkpoints/v11/merged v11
    /opt/vllm-env/bin/python scripts/robocasa_symbolic.py checkpoints/v14/merged v14
"""

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)


def main():
    from vllm import LLM, SamplingParams
    from aadesh_sim.hidden import Episode, summarize
    path, tag = sys.argv[1], sys.argv[2]
    out = os.path.join(ROOT, "results", "robocasa")
    R = lambda f: [json.loads(l) for l in open(os.path.join(out, f), encoding="utf-8")]   # noqa: E731
    keep = {r["id"] for r in R("hidden_labels.jsonl") if r.get("keep")}
    tasks = [t for t in R("tasks_hidden.jsonl") if t["id"] in keep]
    llm = LLM(model=path, max_model_len=8192, gpu_memory_utilization=0.8, max_num_seqs=16,
              limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    rows = []
    for t in tasks:
        g = Episode(t)
        while not g.finished:
            g.step(llm.chat([g.messages()], sp, chat_template_kwargs={"enable_thinking": False})[0].outputs[0].text)
        rows.append(g.result())
    with open(os.path.join(out, f"symbolic_{tag}.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    s = summarize(rows)
    print(tag, "symbolic view:", round(s["overall"]["success"], 3),
          {k: round(v["success"], 3) for k, v in s["by_family"].items()}, flush=True)


if __name__ == "__main__":
    main()