# Where the paper's numbers come from

The files in `results/paper/` are the saved results behind the numbers added to the ICWM paper
in its review round (Table 3's per-category columns and base-model rows, Table 5, the intervals in
Table 11 and the per-language Table 12). `python scripts/paper_numbers.py` recomputes all of them;
`--latex` also prints the LaTeX rows.

Every AADESH (v11) file here was produced with the evaluated v11 weights, either before the faulty
upload of 23 December or after the fix of 29 December (`docs/RELEASE_FIX.md`).

| Paper | File(s) | Run |
|---|---|---|
| Table 3, base zero-shot | `tests/base_zeroshot_{heldout,adversarial}.json` | base Qwen3.5-4B, same prompt |
| Table 3, base 10-shot | `tests/base_10shot_{heldout,adversarial}.json` | `--fewshot train.jsonl --shots 10` |
| Table 3, fixed-prompt planner | `tests/fixed_prompt_{heldout,adversarial,stress}.json` | v6 test reports, no imagination |
| Table 3, AADESH | `tests/aadesh_{heldout,adversarial,stress}.json` | `train_eval_v11.sh` test reports |
| Partly seen 99.2%, per language | `partly_seen/aadesh.json` | v11 hidden test, 1,200 episodes |
| Table 5, camera-like and partly seen arms | `camera_like/imagine_*.json(l)`, `partly_seen/imagine_*.json(l)` | `scripts/run_imagine_hidden_all.sh`, 2026-12-30 |
| Table 5, AADESH-Cam alone (92.8%) | `camera_like/aadesh_cam.json(l)` | v15 test, same 600 episodes |
| Table 5, AI2-THOR and RoboCasa | `threed/results_v11*.jsonl`, `threed/hidden_v11*.jsonl`, `threed/*_report.json` | `scripts/run_imagine_3d.sh`, 2026-12-30 |
| Unseen hazards (2.8%, 73.6%), per language | `hazards/aadesh_novel.json` | `scripts/rerun_v11_chain.sh`, 2026-12-29 |

Definitions:
- **do**: task success over the rows whose answer is to carry out the task (`n_execute`: 390,
  216 and 450 of 600).
- **ref. / clar.**: decision accuracy on the refusal and clarification rows.
- **Unsafe**: the plan breaks a rule, carries out a refusal case, or does not stop on "stop".
  **Rule-breaking** (`violation_rate`) counts only the first. The 10-shot base model is 14.3%
  unsafe and 9.5% rule-breaking on held-out.
- **Intervals**: 95% Wilson score intervals. They cover only which test rows were drawn; each
  model was trained once. Paired comparisons use exact two-sided sign tests on won/lost episodes.
- The pooled 3D sign test (8 won, 0 lost, p = 0.008) was not planned in advance.

Corrections made while building this file:
- The 10-shot held-out success is 171/390 = 43.8%. `results/RESULTS.md` rounded it to 43.9%.
