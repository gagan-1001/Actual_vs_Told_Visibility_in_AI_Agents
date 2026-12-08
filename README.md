# Actual and Told Visibility in LLM Agent Networks

Research code, frozen discussion materials, recorded outputs, and analysis for the **fixed-feed `css500x5-01` study**.

**Authors:** Gaganpreet, THS Eswar Reddy, and Rajesh Sharma. Plaksha University, Mohali, Punjab, India.

## Research question

Does expressed policy stance depend on an agent's structural audience, the audience size announced in its prompt, or their interaction?

The experiment crosses actual LOW/HIGH visibility with told LOW/HIGH visibility. Its objective is to evaluate that hypothesis, including reporting results that do not support it.

## Recorded experiment

| Item | Recorded design |
|---|---|
| Agents | 500 |
| Matched pairs | 250 |
| Assigned agents per LL/LH/HL/HH cell | 125 |
| Rounds | Baseline 0, interaction rounds 1–4 |
| Potential follower ties | 6,244, directed reader-to-author |
| Planned incoming authors | Five per pair, fixed before generation |
| Accepted posts | 2,498: 498 baseline and 2,000 interaction posts |
| Delivered peer-post links | 9,948 |
| Reply links | 1,913 |
| Writers | Gemma 3 12B, Phi-4-mini-reasoning 3.8B, Mistral Small 3.2 24B, Llama 3.1 8B |
| Stance scorer | Qwen2.5:14B |

Within a pair, agents share writer model, persona, evidence assignment, followed authors, and planned feed order. A saved randomization assigns different stated-audience cues. Each interaction uses accepted posts from the preceding round. Source authors stay fixed while their post content changes. Missing or budget-trimmed posts can reduce actual delivery. All 12 assigned background cards are available at baseline.

The discussion concerns reported Chandigarh ride-aggregator licence suspensions. The 36-card collection is a controlled stimulus containing regulatory provisions, attributed news claims, and explicitly unverified experiences. It is not a representative opinion survey or a current legal-status advisory.

## Main results

- First-interaction high-minus-low audience differences in mean absolute stance were **0.000** for actual LOW and **0.040** for actual HIGH. Both confidence intervals included zero.
- Signed cell-round slopes ranged from approximately **−0.173 to 0.568**. All 16 pointwise confidence intervals were below the unit-slope reference.
- No audience-cue slope contrast had an unadjusted p-value below 0.05.
- Mean absolute stance was **1.185** at baseline and **0.902** in the final round. This is a descriptive trajectory, not a causal estimate of time or exposure.

The expected audience-cue amplification was not clearly supported in this configuration. One network, shared-source dependence, one scorer, an ordinal measurement rubric, and incomplete blinded human validation limit interpretation. A zero score can include off-topic or unclear expression. Nonsignificance does not establish equivalence. A unit slope alone does not establish an echo chamber.

## Repository map

```text
src/                     Recorded generation source snapshot + supplied context
analysis_tools/          Later analysis scripts, explicitly separate from the snapshot
data/run/                Archived manifests, raw event DB, scoring DBs and reports
results/                 Readable responses, statistics, plots, HTML explorers, notebook
results/posthoc_absolute_stance/
                         Later exploratory absolute-stance regressions
paper/                   Portable analysis, LaTeX, figures, tables and paper data
presentation/            Archived deck, latest supplied slides, two workflow slides, notes
diagrams/                Editable draw.io diagrams and presentation source
resources/official/      Supplied rules and STA public notice
docs/                    Data guide, provenance, reproducibility and submission notes
scripts/                 Data restoration, manifest verification and new-config preparation
tests/                   Offline integrity and independent statistical checks
provenance/              Original configuration and file-level source inventory
```

Some archive files retain absolute historical Windows paths. They document provenance; they are not portable resume instructions. See [reproducibility notes](docs/REPRODUCIBILITY.md).

## Start here: inspect saved posts without running models

Open **`results/responses.sqlite`** in a SQLite browser. Select `posts` or `responses` to read all accepted text. `incoming_details` joins each response to its actual incoming texts, authors, rounds and scores.

```sql
SELECT agent_id, post_id, round_number, model_name,
       actual_visibility, told_visibility,
       response_text, stance_score
FROM posts
ORDER BY round_number, agent_id;
```

The raw `sandbox_events` table is an audit log: hashes protect event integrity; they do not replace the post text. Use the readable database for routine browsing.

## Verify the submission offline

Python 3.12+ is recommended. The following commands use the standard library and make no model calls:

```powershell
python scripts/verify_package.py
python -m unittest discover -s tests -v
```

The raw event DB and two large scoring DBs are losslessly gzip-compressed to stay below GitHub's per-file limits. To restore them:

```powershell
python scripts/restore_databases.py
```

Restoration refuses to overwrite a different existing file. Decompressed large DBs are ignored by Git. The readable `results/responses.sqlite` needs no restoration.

## Reproduce the paper statistics and figures

Create a separate environment and install the analysis dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python.exe paper/build_assets.py
```

This uses saved data and regenerates local paper assets; it does not run agents. The portable analysis includes its own OLS/t calculations. Inspect any generated changes before committing. Compile `paper/main.tex` with a LaTeX distribution or upload the `paper/` contents to Overleaf.

For interactive work, open `results/presentation_analysis/plot_results.ipynb` in Jupyter. Inspect its input-path cell before running it: it is an archived notebook and may retain historical paths. HTML explorers are in the same folder.

## Mathematical outcomes

The primary score is direction × strength, from −3 (immediate reinstatement pole) to +3 (full suspension pole). For each agent-turn, X is the mean **signed** score of the distinct peer posts actually delivered; Y is the scored outgoing post. The main OLS model is `Y = alpha + beta * X + error`, fitted per cell and interaction round. Round 0 has no incoming peer mean.

Confidence intervals use the recorded pair-clustered working covariance. Shared exposure between pairs remains a limitation. Matched signed/extremity contrasts, sign-flip tests and within-round Holm adjustments are recorded separately.

The later absolute-stance analysis fits `abs(Y)` against `mean(abs(incoming scores))`; it also exports `abs(mean(incoming scores))` as a different sensitivity specification. These results are **post hoc** and are not the original signed beta estimates.

## Optional future model execution

No model weights, Ollama installation, paid API credentials or virtual environments are included. `src/requirements.txt` and legacy modules retain earlier development dependencies; the recorded experiment uses the local workflow. The additional requirements are in `requirements-inference.txt`.

To inspect a portable new-run configuration without launching inference:

```powershell
python scripts/prepare_new_config.py
python src/project_cli.py plan --config src/examples/research500x5.portable.json
```

The helper creates a new configuration with an absolute path to this checkout's locked design. It does not alter historical manifests. Starting a fresh model run additionally requires Ollama, the listed models, runtime checks, and a successful real smoke test. It can take substantial compute. Archived runs must not be resumed under a changed environment or rewritten identity checks.

## Paper, sources and ownership

`paper/main.tex` and `paper/archived_paper.pdf` are the previously packaged versions. `paper/latest_supplied_draft.tex` is a later supplied manuscript snapshot and may differ. The subsequent official-notice citation advice is recorded in `docs/PAPER_STATUS.md`; do not assume every archived PDF includes it.

The official 2025 rules support regulatory provisions. The 2026 STA public notice specifically documents the announced Uber and Rapido suspensions, not all four companies or current licensing status. Full third-party Shore and Liu PDFs are not redistributed here; links are in [sources](docs/SOURCES.md).

This submission does not assign an open-source licence. Copyright and third-party permissions remain with the respective holders. See [reuse notes](docs/REUSE.md). The authors should choose a licence together before granting broader reuse rights.

## Publishing

Upload the **contents** of this repository folder, not just its ZIP, so GitHub displays this README and the code. Follow [submission instructions](docs/GITHUB_UPLOAD.md). No GitHub repository or remote push was created by this packaging step.
