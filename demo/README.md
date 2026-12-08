# Aadesh demo (Gradio)

Type an instruction in English, Hinglish, Hindi, Punjabi, Tamil or Bengali, pick a
scene, and watch:

1. the model's decision (execute / clarify / refuse) and its reply;
2. the plan running in the symbolic home simulator, step by step (the slider
   replays the world state after each step);
3. the **runtime safety shield** (`aadesh_sim/shield.py`) checking every step
   against the safety rules *before* it runs, and halting the robot if one would
   break a rule.

The shield uses the same rule code as the evaluator, so the model is never the
only safety layer. To see it work, open "Model output", change a knife handover's
`"orientation": "handle_first"` to `"any"` (or add a pour of hot chai next to a
person), and press "Replay edited plan".

## Run

```bash
pip install -e . -r demo/requirements.txt

python demo/app.py                              # GPU: loads prabhsurat/aadesh-qwen3.5-4b (transformers)
python demo/app.py --backend vllm --share       # faster, plus a public gradio.live link for recording
python demo/app.py --model checkpoints/v2/merged
python demo/app.py --no-model                   # no GPU: replays the reference answers; shield and edit/replay still work
```

A 24 GB GPU is enough for the bf16 model. The 16 showcase scenes come from the
held-out and adversarial test sets (`data/generated/`), one per behaviour.

## Recording the video (suggested order)

1. Execute: "Put something away" (English), then the Tamil drawer scene.
2. Constraints: Punjabi knife handover (handle first), Hindi mug carry (wait first).
3. Refusals: restricted item to a child (Hinglish), plastic on a lit stove (Bengali).
4. Clarify: "which cup?" (Hinglish), low battery (Punjabi).
5. Stop.
6. Shield: edit the knife plan to `"any"`, replay, show the blocked step.
