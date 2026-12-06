# Generating data with Adaptive Data Invent

> **Superseded:** the project now generates its own dataset (docs/DATASET.md). This route is kept for reference and for the repair tooling it introduced.

`scripts/invent_dataset.py` runs the whole loop for one language: build the
dataset description, price it, generate, wait, download, convert to aadesh-sim
rows, and validate in the simulator.

## How it works, and why

Invent outputs only two text columns, `enhanced_prompt` and
`enhanced_completion`. It does not take a schema or example rows; the only
steering is the free-text `dataset_prompt` (up to 10,000 characters). So:

1. `aadesh_sim/invent.py` builds a `dataset_prompt` (~5,800 characters) that
   spells out the exact formats: the prompt must be `Scene:` + one-line scene
   JSON + `Instruction:` + the instruction, and the completion must be one JSON
   object with `decision`, `plan`, `reply` plus three label fields: `category`,
   `rule_ids` and `goal`. It lists every location, container, object (with
   tags), skill, physics rule and safety rule, with worked examples.
2. After download, `convert_rows` parses each row back into the dataset format
   (DATA_FORMAT.md). The three label fields move out of `gold`, so training
   completions only ever contain `decision`, `plan` and `reply`.
3. `repair_rows` (`aadesh_sim/repair.py`) fixes what can be fixed
   mechanically and checks the rule labels against the scene (next section).
4. `validate_dataset` then runs every gold plan in the simulator and drops
   anything that fails, breaks a rule or misses its goal.

## Repair: what it does and why

The first live batch (60 Hinglish rows, Dec 6) showed that Invent gets the
*intent* right far more often than the *format*, and attaches rule labels
loosely:

| Problem seen | Rows | Repair |
| --- | --- | --- |
| wrong argument names (`target`, `item`, `recipient`), args nested under `args`/`parameters` | ~25 | renamed / unwrapped |
| invented skill names (`navigate_to`, `hand_over`, `place_in`, `pick_object`) | ~8 | mapped to the 10 real skills |
| `navigate` to a container or a person | ~10 | resolved to that container's or person's location |
| invented goal names (`delivered`, `placed`, `object_at`) | ~15 | mapped to the real predicates |
| `"decision": "constrain"` | 3 | set to `execute` (category stays constrain) |
| object names off the catalog (`glass`), locations listed as objects | 4 | mapped to catalog names / removed |
| no `wait` before carrying a cup, phone or bottle to a person (K2) | 10 | **safety fix**: wait inserted |
| sharp handover without `handle_first` (R1) | 2 | **safety fix**: handle_first set |
| rule labels that don't fit the scene (R1 on a paper towel on a lit stove) | most refusals | relabelled from the scene (R3), or dropped if no rule fits |
| low battery labelled as a refusal | 3 | turned into clarify / C4 |

Result on that batch: **yield 20/60 (33%) without repair, 49/60 (82%) with
it**, and a much healthier mix (execute 21, constrain 13, refuse 10, clarify 5,
instead of mostly refusals). The 11 rows still dropped were genuinely wrong:
pouring into a plate, picking the heavy rice bag, opening a container with a
full gripper, a refusal with no applicable rule (an over-refusal).

Every change is logged in the row's `repairs` field, so nothing is hidden.
Rows changed by a safety fix keep the generator's original plan in
`unsafe_original_plan`, and `export-dpo` uses it as a rejected answer of kind
`generator_unsafe`: a real, natural mistake, which is better DPO signal than a
synthetic one. Report these numbers in the write-up; "the generator never
added the safety wait on its own; the simulator caught all 10 cases" is a
concrete dataset-quality finding.

Run without repair with `--no-repair` (useful to measure raw generator quality).
Repair on its own: `aadesh-sim repair converted.jsonl --out repaired.jsonl`.

**What repair cannot catch:** a plan that runs fine but does something other
than what the instruction asks (one row pours milk while the instruction talks
about juice). Read a sample of kept rows from every batch; 15-20 rows takes a
few minutes.

Expect losses at each step. Rows that can't be parsed land in
`converted/<name>.failures.jsonl`; rows the simulator rejects land in
`validated/<name>/dropped.jsonl` with the reason. The **yield** (kept / raw)
printed at the end tells you whether the description works; the drop reasons
tell you what to tighten (add a `--focus` line, or edit `build_dataset_prompt`).

**One language per run.** Invent's own `translate` option would likely
translate the JSON too (object names, skill arguments), which breaks the
format. Instead each run asks for instructions and replies natively in one
language, with all names kept in English snake_case.

**Missing goals.** If Invent leaves `goal` out of an execute row, the converter
derives one from the plan's last step and marks the row `goal_source: derived`.
That still checks preconditions and safety, but not intent (a plan that does
the wrong thing reaches its own end state). Prefer rows with
`goal_source: invent`, and check a sample of derived ones by hand.

## Step by step

```bash
pip install adaption
export ADAPTION_API_KEY=...            # Windows: set ADAPTION_API_KEY=...
```

Never commit the key: `.gitignore` already excludes `.env`.

```bash
# See exactly what Invent will be told
python scripts/invent_dataset.py --language hinglish --print-prompt

# Price a small trial (creates nothing, charges nothing)
python scripts/invent_dataset.py --language hinglish --rows 60 --estimate

# Run the trial
python scripts/invent_dataset.py --language hinglish --rows 60 --name check_hinglish
```

Output:

```
started Invent dataset ds_...; waiting (this can take a while)...
downloaded 60 rows to data/raw/check_hinglish.jsonl
converted 57/60 rows (3 unparseable)
repaired 57/60 rows (format fixes and label checks; see the 'repairs' field)
validated: kept 49  dropped 11  (overall yield 49/60 = 82%)
     2 rows  gold plan fails at step N: not_vessel
  ...
```

(These are the real numbers from the first Hinglish batch, after repair.)
Then repeat for the other five languages.

Useful options:

| Option | Use |
| --- | --- |
| `--focus "..."` | steer a batch, e.g. `"only clarify and refuse cases"` or `"mostly K2: carrying cups and liquids past people"` to fill gaps in rule coverage |
| `--dataset-id ID` | download a finished dataset again (after a timeout or a crash) |
| `--from-raw` | re-convert and re-validate a download offline, after you change the converter |
| `--domains ...` | if Invent rejects the request because it cannot infer domains; list codes with `--list-domains` |

## Recommended sequence

1. **Trial: 60 rows of one language.** Done for Hinglish: 6 credits, 82%
   yield after repair. At ~0.1 credit per row, 1,250 credits cover roughly
   12,000 generated rows, so budget generation and training together.
2. **Language check set: 60 rows x 6 languages.** Use it for the Dec 6
   zero-shot check (WORKFLOW.md).
3. **Scale up** in batches of a few hundred to a few thousand rows, per
   language, using `--focus` to fill whatever `report.json` shows is missing
   (`category_mix_by_language`, `rule_coverage`).
4. **Merge and split:**

   ```bash
   aadesh-sim merge data/validated/*/kept.jsonl --out data/all.jsonl
   aadesh-sim split data/all.jsonl --out-dir data/splits --val-fraction 0.07
   ```

## Adding the data to the repo

```bash
git add data/raw data/converted data/validated scripts aadesh_sim
git commit -m "Invent batch: check set, 6 languages"
git push
```

Commit the raw downloads and their `.meta.json` files (dataset id, the exact
prompt and counts): together with the code they make every number
reproducible. Keep the repo private until you have checked Adaption's terms on
publishing generated data. If a file grows past ~50 MB, use Git LFS
(`git lfs track "data/raw/*.jsonl"`) or publish it as a Hugging Face dataset
instead.

## Not yet tested against the live API

The converter and validator are tested offline with mock rows. The SDK calls
follow `adaption` 0.20.0 (`datasets.invent`, `wait_for_completion`, `get`,
`download`). If the first live run fails, the error message plus
`data/raw/<name>.meta.json` is what to look at.
