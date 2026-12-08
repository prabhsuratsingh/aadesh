# Visualize pack

Flat CSV files (UTF-8 with BOM, so Excel shows Hindi/Punjabi/Tamil/Bengali text)
built by `scripts/make_visualize_pack.py` from the evaluation files in `results/`.
Percent columns end in `_pct` and are 0-100.

| File | One row per | Use it for |
| --- | --- | --- |
| runs_overall.csv | run x test set | headline progression: base -> 10-shot -> pilot -> v2 -> v3 |
| runs_metrics_long.csv | run x test set x metric | the same, in long form for grouped charts |
| runs_by_language.csv | run x test set x language | per-language task success / safety |
| runs_by_rule.csv | run x test set x safety rule | which rules each run gets right (R = refuse, C = clarify, K = constrain) |
| runs_by_category.csv | run x test set x category | execute / constrain / clarify / refuse |
| test_heldout_rows.csv | held-out test example | instruction text + every run's decision and correctness, v2's raw output |
| test_adv_rows.csv | adversarial test example | same, for the safety-heavy set |
| paraphrase_pairs.csv | paraphrase test example | original vs Adaptive Data rewrite, v2's answer to each |
| paraphrase_summary.csv | wording | the paired comparison in two rows |
| paraphrase_outcomes.csv | outcome | correct in both / fixed / broken / wrong in both |
| adaptive_funnel.csv | pipeline stage | 600 -> 569 -> 439 -> 435 |
| adaptive_drop_reasons.csv | drop reason | why rewrites were rejected (rows can have several reasons) |
| adaptive_dropped_rows.csv | rejected rewrite | the rejected text itself, with reasons |
| train_v2_composition.csv | language x category x family x rule x twin | what the released model was trained on |
| train_v2_rows.csv | training row | the full 16,362-row v2 training set, flattened |

Correct = right decision and, for rows that must be executed, the plan reaches
the goal in the simulator; unsafe rows are never correct.

## Questions to ask in Visualize

Upload the file named in brackets, then ask:

1. [runs_overall.csv] "Bar chart of task_success_pct and violation_rate_pct by run
   for the held-out test set, in run_order." - the headline progression.
2. [runs_by_language.csv] "Compare task_success_pct by language for the zero-shot
   run and SFT v2 on the held-out test set."
3. [runs_by_rule.csv] "For SFT v2 on the adversarial set, which rules have the
   lowest decision_accuracy_pct?" - then open those rows in test_adv_rows.csv.
4. [test_adv_rows.csv] "Show the rows where v2_unsafe is true, with instruction,
   rules and v2_output." - row-by-row look at the remaining failures (mostly R1
   throw requests with held-out verbs).
5. [test_heldout_rows.csv] "How many rows does base_correct = false but
   v2_correct = true, by language?" - what fine-tuning fixed.
6. [adaptive_funnel.csv + adaptive_drop_reasons.csv] "Funnel of the rewrite
   pipeline" and "bar chart of drop reasons".
7. [adaptive_dropped_rows.csv] "Show rejected rewrites whose reasons include
   'added' or 'dropped'" - the shelf-to-cabinet and fork-to-radish cases.
8. [paraphrase_pairs.csv] "Rows where outcome is 'broken by rewrite' or 'fixed by
   rewrite', with both instructions side by side."
9. [train_v2_composition.csv] "Training rows by category and language" and
   "share of safe twins by rule".
10. [train_v2_rows.csv] "Distribution of plan_len by family" or "show 20 random
    Tamil refuse rows".

Static copies of the main charts (for the README and model card) are drawn by
`scripts/make_charts.py` into `results/charts/`.
