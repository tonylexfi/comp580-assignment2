# Assignment 2 — MinHash for Efficient Agent Trajectories

**Code repository:** https://github.com/tonylexfi/comp580-assignment2

Harness Spartacus 0.5.0 (unmodified), MinHash seed 580. **Model used for the reported runs:
DeepSeek `deepseek-chat`, not the assigned `gemini-3.5-flash-lite`.** The Gemini key available to us is
on Google's free tier, capped at 15 requests per minute for `gemini-3.5-flash-lite`; the four
configurations need about 6,900 model requests, which is days at that cap. DeepSeek is reached through
the harness's own OpenAI-compatible backend (only its endpoint and key are set, by `run.py`), with the
same prompt, tools and settings in every configuration. `run.py` still defaults to
`gemini-3.5-flash-lite`, so every command below runs on the assigned model when given a Gemini key with
enough quota; only `--model deepseek-chat` reproduces our numbers.

## 1. Implementation

**`minhash.py`.** Text is lower-cased and split into word tokens; the shingle set is every run of
**three consecutive words**. A signature is **128** minima under the hash family
`h_i(x) = (a_i·x + b_i) mod (2^61 − 1)`, where `x` is a 60-bit value taken from a BLAKE2b digest of the shingle and
`(a_i, b_i)` come from `random.Random(580)`. The estimated Jaccard similarity is the fraction of equal
positions. `LSHIndex` cuts a signature into 64 bands of 2 rows; two items are candidates if any band
is equal, and `query` re-scores candidates with the full signature and returns those at or above the
threshold. Only `hashlib` and `random` are used; the MinHash and LSH logic is written out.

**`policy.py` — task-level reuse.** A task is answered without the agent only if it passes three gates.

1. *Similarity.* MinHash/LSH finds verified tasks at or above the dataset threshold.
2. *Validity.* The candidate must equal the task on the normalised fields that decide the answer
   (table below). Normalisation removes spelling variants only (`E-1211` = `e1211`,
   `lattice/net/http.py::fetch` = `lattice.net.http.fetch`, `Raman, P.` = `Priya Raman`,
   `https://doi.org/10.…` = `doi:10.…`). For tickets and bugs these fields are necessary but not
   sufficient, because the cause is told in free text, so the two texts may also differ only in
   scattered words: the longest run of consecutive shingles missing from the other text must be ≤ 12.
3. *Agreement.* If the candidates that passed gates 1–2 carry different answers, the policy abstains.

| schema (detected from the record's fields) | shingled text | fields that must be equal | threshold |
|---|---|---|---|
| tickets | subject + body | product, error code, platform (+ gap ≤ 12) | 0.50 |
| bugs | title + body + stack trace | exception, top frame, release series (+ gap ≤ 12) | 0.50 |
| citations | title, surnames, venue, year, DOI | DOI, title, authors, canonical venue, year | 0.50 |
| docs | title + body | document identifier, status class | 0.15 |
| corpus (hosts, configs, code, logs, …) | subject + body | scenario, question kind, target | 0.15 |
| anything else | the whole task | identical words | 0.99 |

The index starts from `env/history.jsonl`. The runner calls `Policy.add` for an agent's answer **only
after `verify.py` accepted it**, so later duplicates of an incoming task can reuse it and a wrong
answer is never propagated. Nothing reads `hidden/`; no answer is hard-coded.

**`content.py` — content-level reuse.** Inside one agent run, every `read_file`, `bash` and `grep`
output of at least 400 characters goes through `ContentCache.fold`. MinHash/LSH (threshold 0.5) finds
the most similar output the model has already seen in full. If there is one, the model receives a
two-line `[reuse]` header naming the earlier call, followed by **only the lines that differ**, each
shown whole with its line number (`-12<TAB>old line`, `+12<TAB>new line`). Because a line that differs
in a single character is shown verbatim, numbers, identifiers and changed or missing settings always
reach the model. The **original output is returned** when the fold does not rebuild the original
exactly (`restore` checks every fold), when it saves less than 30 % of the characters, when the similar
output was itself a fold (references never chain), when the model asks for a folded output a second
time, or when more than 800 K characters have been shown (the harness may have summarised the earlier
output). The wrapped tools are handed to the harness through its public `extra_tools` argument.

**`run.py` / `analyze.py`** are the experiment runner and the tables/plots; the three files above hold
all of the optimisation logic. `run.py --model deepseek-chat` points the harness's OpenAI backend at
`https://api.deepseek.com/v1` with `DEEPSEEK_API_KEY`; no harness file is edited.

## 2. Datasets and setup

Eight datasets: **tickets** (70 tasks), **bugs** (60), **docs** (60), **citations** (70), **hosts**
(40), **configs** (40), **code** (40), **logs** (40) — 420 tasks per configuration.

Four configurations — `baseline`, `task`, `content`, `combined` — use the same model, prompt, tasks
(in `seq` order), harness settings (sub-agents off, no persistence) and verifier. Each task runs in a
fresh directory that contains only what `env/` provides. Completion time is MinHash indexing and lookup
plus the agent's wall-clock time; content-processing time is inside the agent's time and is also
reported separately. Verification time is excluded in all configurations.

*Seeds.* The MinHash family is seeded (580) and tasks run in a fixed order, so every reuse decision is
deterministic given the same verified answers. The harness exposes no sampling seed (its OpenAI backend
sends no temperature, so DeepSeek samples at its default), and the harness must stay unchanged, so agent
answers vary between repetitions; section 3.3 measures how much.

## 3. Results

### 3.1 Reuse decisions against history alone (deterministic, no agent run)

`python3 analyze.py --offline …` asks `policy.py` about every incoming task with only `history.jsonl`
indexed, and grades each reused answer with the dataset's `verify.py`. Cells are *tasks answered by
reuse (of which wrong)*; full grid in `report/offline.md`.

| dataset | policy.py at its default threshold | similarity only, 0.3 | similarity only, 0.5 | similarity only, 0.7 | similarity only, 0.9 |
|---|---|---|---|---|---|
| tickets (70) | 13 (0) | 37 (15) | 23 (10) | 13 (3) | 7 (0) |
| bugs (60) | 13 (0) | 35 (13) | 19 (5) | 17 (5) | 6 (0) |
| docs (60) | 19 (0) | 32 (14) | 23 (9) | 21 (9) | 11 (2) |
| citations (70) | 24 (0) | 54 (29) | 49 (24) | 31 (7) | 24 (0) |
| hosts (40) | 12 (0) | 32 (22) | 22 (12) | 16 (6) | 7 (1) |
| configs (40) | 13 (0) | 33 (19) | 24 (13) | 14 (7) | 6 (0) |
| code (40) | 12 (0) | 37 (25) | 29 (17) | 15 (7) | 7 (2) |
| logs (40) | 12 (0) | 31 (22) | 26 (17) | 13 (6) | 6 (1) |

With the validity and agreement gates, **no reused answer is wrong at any threshold from 0.1 to 0.9 on
any of the eight datasets** (118 of 420 tasks, 28 %, are answered from history at the defaults).
Similarity alone is wrong for 8–43 % of the tasks at 0.5 and is still wrong at 0.9 on four datasets.

![Effect of the similarity threshold](report/offline_threshold.png)

Index build takes 0.05–0.31 s per dataset and a lookup 0.4–2.7 ms per task.

### 3.2 Content folding over the scenario files (deterministic, no agent run)

Every file of every scenario read once through `content.py`, fresh cache per scenario:

| dataset | files | folded | characters in → shown | saved | overhead per file |
|---|---|---|---|---|---|
| code | 283 | 139 | 759,713 → 340,045 | 55.2 % | 5.3 ms |
| configs | 212 | 164 | 459,692 → 280,535 | 39.0 % | 5.9 ms |
| hosts | 175 | 119 | 439,877 → 341,202 | 22.4 % | 8.6 ms |
| logs | 181 | 0 | 1,375,218 → 1,375,218 | 0.0 % | 15.4 ms |

tickets, bugs, docs and citations have no scenario files.

### 3.3 Agent runs: four configurations

One run of all four configurations on the eight datasets, `deepseek-chat`, 1,680 tasks, no API errors.
Full per-dataset tables (tool calls, model requests, input tokens, times, MinHash and content overhead):
`report/tables.md`. Totals over the 420 tasks:

| configuration | accuracy | reused (wrong) | tool calls | model requests | input tokens | completion time | MinHash | content processing |
|---|---|---|---|---|---|---|---|---|
| baseline | 99.3% (417) | — | 2,117 | 2,092 | 7.60 M | 1,999 s | — | — |
| task | 98.3% (413) | 149 (0) | 1,385 (−35%) | 1,372 (−34%) | 4.86 M (−36.0%) | 1,349 s (−32.5%) | 14.8 s | — |
| content | 97.4% (409) | — | 2,110 | 2,080 | 7.44 M (−2.1%) | 2,035 s (+1.8%) | — | 23.9 s |
| combined | 99.0% (416) | 150 (0) | 1,373 (−35%) | 1,352 (−35%) | 4.88 M (−35.7%) | 1,331 s (−33.4%) | 15.1 s | 16.4 s |

Completion time includes MinHash indexing, lookups and indexing new answers, and content processing.

| dataset | baseline | task (tokens saved) | content (tokens saved) | combined (tokens saved) |
|---|---|---|---|---|
| tickets | 69/70 | 70/70 (35.1%) | 70/70 (5.1%) | 70/70 (37.3%) |
| bugs | 60/60 | 60/60 (32.0%) | 59/60 (3.1%) | 60/60 (31.2%) |
| docs | 60/60 | 60/60 (31.0%) | 60/60 (−4.1%) | 60/60 (37.4%) |
| citations | 69/70 | 63/70 (41.3%) | 60/70 (3.9%) | 66/70 (43.1%) |
| hosts | 40/40 | 40/40 (41.8%) | 40/40 (1.6%) | 40/40 (28.8%) |
| configs | 40/40 | 40/40 (28.9%) | 40/40 (−4.8%) | 40/40 (40.5%) |
| code | 40/40 | 40/40 (46.8%) | 40/40 (8.0%) | 40/40 (40.3%) |
| logs | 39/40 | 40/40 (26.5%) | 40/40 (0.7%) | 40/40 (22.0%) |

**No reused answer was wrong** (299 reuses over the two reuse configurations), and no recorded tool
call mentions `hidden`. Every failed task is one the agent answered itself.

**Run-to-run variance.** The accuracy differences come from the model, not from reuse. Citations is the
only dataset where the configurations differ by more than one task; there, no tool output was folded in
the content run, so the agent saw exactly what the baseline saw, and the failed tasks differ between
configurations. Repeating the citations baseline twice gave **65/70 and 66/70** (failing on different
tasks), against 69/70 in the reported run, so the spread of 60–69 is sampling noise of the same agent.

**Content-level reuse folded nothing live**: 1,689 tool outputs in the content run and 1,107 in the
combined run, 0 folded, so every content-run difference from the baseline in the tables is noise. The
agent reads 3–7 different things per task (instructions, task, history, one or two files) and, where the
scenario has near-copies, it compares them itself with one `diff a.py b.py` call instead of reading each
copy, so no two outputs within a run are near-duplicates. The fold logic itself works: section 3.2 folds
22–55% of the scenario files when they are all read. Its cost was 23.9 s over 1,689 outputs (14 ms each).

![Accuracy versus token savings](report/accuracy_vs_savings.png)

![Performance across datasets](report/datasets.png)

![Overhead versus time saved](report/overhead.png)

The threshold study can also be replayed over the live baseline run (each reused task scores the
verifier's verdict on the reused answer and costs no tokens; agent tasks keep their recorded cost):

![Threshold replay over the live baseline](report/threshold.png)

Total spend for the experiments, including the two repeats: about 27 M input tokens on `deepseek-chat`.

## 4. Questions

**1. When is task-level reuse beneficial?** When the incoming stream repeats work that was already
verified: the same ticket re-filed, the same citation in another house style, the same question about
the same scenario. A duplicate eliminates the agent entirely when (a) a verified answer for it is in
the index, (b) every field that determines the answer is equal after normalisation, and (c) all
matching candidates agree. Then the cost of the task is one lookup (0.4–2.7 ms) instead of a full
agent run. In the live run 149 of 420 tasks (35%) were answered this way, all correct, cutting tool
calls by 35%, model requests by 34%, input tokens by 36% and completion time by 32.5%; 31 of those
reuses came from incoming tasks verified earlier in the same stream (118 are possible from history
alone, section 3.1). It is not beneficial when tasks rarely repeat: then every lookup is overhead.

**2. Is high similarity sufficient?** No. Ticket `T-07ab1c` ("E-2185: TLS handshake failed on
Android") has estimated similarity **0.85** with verified ticket `H-d1018e`: the same product and
error code and an almost identical report, except *macOS 15.3* → *Android 15 (Pixel 8)*. `verify.py`
rejects the macOS ticket's resolution for it. Genuine duplicates on the same dataset are paraphrased and score lower:
half of them (7 of 14) are below 0.9. The same pattern appears at 0.93 on docs (identical incident
report, "resolved" → "ongoing") and 0.94 on hosts (identical question about another scenario). The
method rejects all three at gate 2, because platform, status class and scenario are part of the key;
for cases where the key is equal but the described cause differs, the gap check rejects a rewritten
passage, and gate 3 abstains when valid candidates disagree.

**3. Effect of the threshold.** In the replay over the live run, `policy.py` keeps the baseline's accuracy
at every threshold on every dataset, and a lower threshold only adds safe reuses (tickets: 22 reused,
30.9% tokens saved at 0.1–0.3 versus 11, 15.3% at 0.9). Raising it trades reuse for safety only when
similarity is the sole gate: on tickets, similarity-only goes from 37 reused / 15 wrong at 0.3 to 7 / 0 at 0.9, and by then
it has also dropped half of the 14 duplicates that `policy.py` reuses safely at a low threshold. No single value suits every dataset. Corpus questions are short and
duplicates are heavily reworded, so safe reuse on hosts falls from 13 tasks at 0.1 to 10 at 0.3 and 6
at 0.9; citation duplicates are near-identical after field normalisation and reuse is flat (24) at
every threshold. With validation the threshold only decides how many candidates are examined, so the
defaults are 0.15 where the key is sufficient (corpus, docs) and 0.50 where free text also matters
(tickets, bugs).

**4. When is content-level reuse effective?** When one run reads several outputs that are mostly the
same and differ in a few whole lines. In our live runs that never happened (0 of 2,796 outputs folded,
section 3.3): the agent reads few files per task and compares near-copies with `diff` itself, so content
reuse only added 14 ms per output. Over the scenario files it is effective when they are all read. `code` (55 % of file characters removed) and `configs` (39 %)
are that case: scenario files are near-copies with a handful of changed lines, which are exactly what
the model needs. It helps less on `logs` (0 %): almost every line carries a new timestamp or request
id, so a line-level difference is nearly the whole file, the 30 % saving bar is not met and the
original is returned. It has little to act on in tickets, bugs, docs and citations, which have no
families of near-duplicate files to read. An agent that opens each variant file in turn is the case it is built for; we did not observe one.

**5. Which optimisation is more valuable?** Task-level reuse, clearly: live, it saved 36% of input
tokens, 35% of tool calls and 32.5% of completion time at no loss of accuracy attributable to reuse
(0 wrong reuses; the accuracy changes are within the 65–69/70 spread of repeated baselines), and it
applies to all eight datasets. Content-level reuse trims a
fraction of the input of tasks that still run, and only on three of the eight. Prefer task-level reuse
for streams with recurring tasks and an answer-determining key; prefer content-level reuse when tasks
are new but each one reads many near-duplicate artifacts (fleets of hosts, config variants, code
copies); they compose, since content reuse acts only on tasks that task reuse did not answer. Combined behaved
like task-level reuse alone (35.7% tokens, 33.4% time saved), because content reuse never fired.

**6. Limitations and one improvement.** MinHash sees shared word triples, not meaning. A duplicate
rewritten in other words scores low (one safe hosts duplicate is lost between thresholds 0.1 and
0.15), while a hard negative that changes one decisive word scores above 0.85; safety therefore rests
on schema-specific keys, and an unknown schema falls back to exact matches. Overhead outweighs savings
where nothing can be folded: live, content processing cost 23.9 s over 1,689 outputs and saved nothing;
on `logs` it costs 15.4 ms per file even when every file is read,
and on a stream without duplicates every lookup and the index build are pure cost. *Improvement:*
weight shingles by rarity (IDF-weighted MinHash over the history), so identifiers, versions and
numbers dominate the similarity and boilerplate counts for little; hard negatives would then score
low without a hand-written key per schema.

## 5. Reproducing

Python ≥ 3.9. This repository holds only our files; the harness, datasets and verifiers come from the
assignment repository, unchanged. Keys are read from the environment or `~/.config/spartacus/env`. The
raw results of our run are in `results/`.

```bash
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
git clone https://github.com/tonylexfi/comp580-assignment2
cp comp580-assignment2/*.py Assignment2_COMP_580/ && cd Assignment2_COMP_580
python3 -m pip install git+https://github.com/sahiljoshi515/Spartacus matplotlib
export DEEPSEEK_API_KEY=...          # our runs; for the assigned model export GEMINI_API_KEY and drop --model
D=assignment2/datasets
SETS="$D/tickets $D/bugs $D/docs $D/citations $D/hosts $D/configs $D/code $D/logs"
python3 analyze.py --offline --out report --datasets $SETS                  # sections 3.1 and 3.2, no key
python3 run.py --model deepseek-chat --datasets $SETS --jobs 16             # results/<dataset>/<config>.jsonl
python3 analyze.py --out report --datasets $SETS                            # report/tables.md and figures
python3 run.py --model deepseek-chat --datasets $D/citations --configs baseline --out repeat1   # variance check
```

`run.py` resumes an interrupted run; `--configs`, `--limit`, `--threshold` and `--no-validate`
(similarity-only ablation) are optional.
