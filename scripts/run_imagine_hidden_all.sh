#!/usr/bin/env bash
# Imagination on partly seen scenes: five arms on two fixed test sets (docs/IMAGINE_HIDDEN.md).
#   export HF_TOKEN=...
#   bash scripts/run_imagine_hidden_all.sh 2>&1 | tee -a imagine_hidden.log
# Resumable: an arm whose report exists is skipped. A failing arm is logged and the rest still run.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
MODEL=${MODEL:-prabhsurat/aadesh-qwen3.5-4b}
WM=${WM_ADAPTER:-checkpoints/v14/adapter}
R=results/imagine_hidden
mkdir -p $R data/hidden data/v15

echo "=== 0. data and the Aadesh-U adapter ==="
[ -f data/hidden/test.jsonl ] || python -m aadesh_sim hidden-generate --n 1200 --split test --seed 91 \
    --weights stove=0.3,search=0.35,irrelevant=0.2,full=0.15 --out data/hidden/test.jsonl
[ -f data/v15/cam_test.jsonl ] || python -m aadesh_sim cam-generate --n 600 --split test --seed 221 --out data/v15/cam_test.jsonl
python -m aadesh_sim hidden-gold data/hidden/test.jsonl | tail -1
python -m aadesh_sim hidden-gold data/v15/cam_test.jsonl | tail -1
[ -f $WM/adapter_config.json ] || { : "${HF_TOKEN:?export HF_TOKEN: the v14 adapter is private}"; \
    hf download prabhsurat/aadesh-v14-adapter --local-dir $WM; }

echo "=== 1. arms ==="
for set in hidden_test:data/hidden/test.jsonl cam_test:data/v15/cam_test.jsonl; do
  name=${set%%:*}; data=${set#*:}
  for arm in none oracle-look own belief belief-look; do
    out=$R/${name}_${arm}.jsonl
    [ -f ${out%.jsonl}.json ] && { echo "skip $name $arm"; continue; }
    extra=""; [[ $arm == belief* ]] && extra="--wm-adapter $WM"
    python scripts/run_imagine_hidden.py --data $data --model $MODEL --arm $arm $extra --out $out \
        || echo "!!! $name $arm failed"
    sleep 10
  done
done

echo "=== 2. summary ==="
python - "$R" <<'PYEOF'
import json, os, sys
R = sys.argv[1]
def load(n):
    p = f"{R}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else None
def ep(n):
    p = f"{R}/{n}.jsonl"
    return {json.loads(l)["id"]: json.loads(l)["success"] for l in open(p)} if os.path.exists(p) else {}
for s in ("hidden_test", "cam_test"):
    print(f"\n{s}")
    a = ep(f"{s}_none")
    for arm in ("none", "own", "belief", "belief-look", "oracle-look"):
        r = load(f"{s}_{arm}")
        if not r:
            print(f"  {arm:12s} missing"); continue
        o, im = r["overall"], r["imagination"]
        e = ep(f"{s}_{arm}")
        won = sum(1 for k in e if e[k] and not a.get(k, True)); lost = sum(1 for k in e if not e[k] and a.get(k, False))
        print(f"  {arm:12s} success {o['success']:.4f}  viol {o['violation_rate']:.4f}  gambles {o['gamble_rate']:.4f}  "
              f"over-look {o['over_look_rate']:.4f}  turns {o['mean_turns']:.2f}  | vs A: +{won} -{lost} episodes  | "
              f"flags {im['flags']} (depends {im['flags_depends']}), re-plans {im['replans']}, looks {im['looks_inserted']}, "
              f"refusals {im['refused_after_imagining']}")
PYEOF
zip -qr results_imagine_hidden.zip $R imagine_hidden.log 2>/dev/null || zip -qr results_imagine_hidden.zip $R
echo "done -> results_imagine_hidden.zip"
