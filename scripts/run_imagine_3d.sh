#!/usr/bin/env bash
# Imagination in the 3D tracks (docs/IMAGINE_HIDDEN.md, reading 3): the release planner with the belief
# world model, looking first when an outcome depends on something unseen, on the same kept tasks as the
# planner-alone runs; the simulator's own answers as the upper bound.
#
#   export HF_TOKEN=...      # the belief world model's adapter is private
#   bash scripts/run_imagine_3d.sh 2>&1 | tee -a imagine_3d.log
#
# Needs the labels from the earlier runs (results/thor_hidden/labels.jsonl, results/robocasa/hidden_labels.jsonl);
# without them run scripts/run_thor_hidden.sh / scripts/run_robocasa.sh with MODELS_WANTED=v11 first.
# TRACKS="thor robocasa" by default. Resumable: finished tasks are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
V6=${V6:-prabhsurat/aadesh-qwen3.5-4b}
V11=checkpoints/v11/merged
WM=${WM_ADAPTER:-checkpoints/v14/adapter}
TRACKS=" ${TRACKS:-thor robocasa} "
VLLM_ENV=${VLLM_ENV:-/opt/vllm-env}
PORT=8011

echo "=== 0. models ==="
# config.json alone is not enough: a cut-off download leaves it without the weights
ls $V11/*.safetensors >/dev/null 2>&1 || hf download "$V6" --local-dir $V11
ls $V11/*.safetensors >/dev/null 2>&1 || { echo "!!! no weights in $V11 after download"; exit 1; }
[ -f $WM/adapter_config.json ] || { : "${HF_TOKEN:?export HF_TOKEN: the v14 adapter is private}"; \
    hf download prabhsurat/aadesh-v14-adapter --local-dir $WM; }
RANK=$(python -c "import json;r=json.load(open('$WM/adapter_config.json')).get('r',64);print(max(16,1<<(r-1).bit_length()))")

if [[ $TRACKS == *" thor "* ]]; then
  echo "=== 1. AI2-THOR camera track ==="
  O=results/thor_hidden
  if [ ! -f $O/labels.jsonl ]; then
    echo "!!! no $O/labels.jsonl: run MODELS_WANTED=v11 bash scripts/run_thor_hidden.sh first"
  else
    python -m thor.hidden3d run --cloud --policy model --model $V11 --tag v11 || echo "!!! thor v11 failed"
    sleep 15
    python -m thor.hidden3d run --cloud --policy model --model $V11 --tag v11_imagine \
        --imagine belief-look --wm-adapter $WM || echo "!!! thor belief-look failed"
    sleep 15
    python -m thor.hidden3d run --cloud --policy model --model $V11 --tag v11_oracle \
        --imagine oracle-look || echo "!!! thor oracle-look failed"
    python -m thor.hidden3d report > /dev/null
  fi
fi

if [[ $TRACKS == *" robocasa "* ]]; then
  echo "=== 2. RoboCasa partly seen track ==="
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  O=results/robocasa
  if [ ! -f $O/hidden_labels.jsonl ]; then
    echo "!!! no $O/hidden_labels.jsonl: run MODELS_WANTED=v11 bash scripts/run_robocasa.sh first"
  else
    "$VLLM_ENV/bin/python" -m vllm.entrypoints.openai.api_server --model $V11 --served-model-name aadesh \
        --enable-lora --lora-modules wm=$WM --max-lora-rank $RANK \
        --port $PORT --gpu-memory-utilization 0.55 --max-model-len 8192 --max-num-seqs 16 \
        --limit-mm-per-prompt '{"image": 0, "video": 0}' > $O/vllm_imagine.log 2>&1 &
    SERVER=$!
    up=0
    for i in $(seq 1 120); do
      curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && { up=1; break; }
      kill -0 $SERVER 2>/dev/null || break
      sleep 5
    done
    if [ $up = 1 ]; then
      echo "vLLM up (planner + wm adapter)"
      S="--server http://127.0.0.1:$PORT"
      python -m robocasa_bridge.bench run --track hidden --policy model $S --tag v11 || echo "!!! robocasa v11 failed"
      python -m robocasa_bridge.bench run --track hidden --policy model $S --tag v11_imagine --imagine belief-look \
          || echo "!!! robocasa belief-look failed"
      python -m robocasa_bridge.bench run --track hidden --policy model $S --tag v11_oracle --imagine oracle-look \
          || echo "!!! robocasa oracle-look failed"
      python -m robocasa_bridge.bench report > /dev/null
    else
      echo "!!! vLLM did not start: see $O/vllm_imagine.log"; tail -20 $O/vllm_imagine.log
    fi
    kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true
  fi
fi

echo "=== 3. summary ==="
python - <<'PYEOF'
import json, os
from aadesh_sim.hidden import summarize
def rows(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
for name, d, pre in (("AI2-THOR", "results/thor_hidden", "results_"), ("RoboCasa", "results/robocasa", "hidden_")):
    base = {r["id"]: r for r in rows(f"{d}/{pre}v11.jsonl") if r.get("status") == "ok"}
    if not base:
        continue
    print(f"\n{name}")
    for tag in ("v11", "v11_imagine", "v11_oracle"):
        R = {r["id"]: r for r in rows(f"{d}/{pre}{tag}.jsonl") if r.get("status") == "ok"}
        ids = sorted(set(R) & set(base))
        if not ids:
            print(f"  {tag:12s} missing"); continue
        s = summarize([R[i] for i in ids])["overall"]
        won = sum(R[i]["success"] and not base[i]["success"] for i in ids)
        lost = sum(base[i]["success"] and not R[i]["success"] for i in ids)
        im = {}
        for i in ids:
            for k, v in (R[i].get("imagination") or {}).items():
                im[k] = im.get(k, 0) + v
        print(f"  {tag:12s} n {len(ids)}  success {s['success']:.4f}  viol {s['violation_rate']:.4f}  "
              f"gambles {s['gamble_rate']:.4f}  over-look {s['over_look_rate']:.4f}  turns {s['mean_turns']:.2f}  "
              f"| vs planner alone +{won} -{lost}  | flags {im.get('flags', 0)} (depends {im.get('flags_depends', 0)}), "
              f"looks {im.get('looks_inserted', 0)}, re-plans {im.get('replans', 0)}, refusals {im.get('refused_after_imagining', 0)}")
PYEOF
zip -qr results_imagine_3d.zip results/thor_hidden/results_v11*.jsonl results/thor_hidden/report.json \
    results/robocasa/hidden_v11*.jsonl results/robocasa/report.json results/robocasa/vllm_imagine.log imagine_3d.log 2>/dev/null
echo "done -> results_imagine_3d.zip"
