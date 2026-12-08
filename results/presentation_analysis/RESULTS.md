# 500-agent visibility run across five rounds

## Result for presentation

The completed exploratory run recorded 2,500 turns and accepted 2,498 posts. All accepted posts have valid Qwen2.5:14B stance scores. Both rejected turns occurred in round 0. Across all accepted posts the signed mean is **−0.5168** and mean absolute stance is **1.0332**. The post-weighted mean counts each accepted post once. The accompanying agent CSV averages within agent so it can also support equal-agent weighting.

The main audience-cue comparison uses round 1, when matched agents read cue-free baseline posts. Told HIGH minus told LOW mean absolute stance was **0.000** at actual LOW (95% CI [−0.224, 0.224]) and **+0.040** at actual HIGH (95% CI [−0.176, 0.256]). Both Holm-adjusted p-values are 1.000. No matched stance or extremity comparison in any round has a within-round Holm p below .05 (minimum .3232). These estimates indicate little evidence of increased first-interaction extremity from the audience cue in this network.

## Stance by round

Signed scores run from −3 toward immediate lifting of the suspensions to +3 toward retaining them for their full terms. Absolute stance is the mean of the individual magnitudes, so it keeps strength when positive and negative scores cancel in the signed mean. Both are properties of scored expression. Round 0 is the baseline.

| Round | Scored posts | Mean signed | Mean absolute | Signed variance | Absolute variance |
|---|---:|---:|---:|---:|---:|
| 0 | 498 | -0.7590 | 1.1847 | 1.6963 | 0.8672 |
| 1 | 500 | -0.6500 | 1.1860 | 1.8512 | 0.8651 |
| 2 | 500 | -0.4200 | 0.9560 | 1.6549 | 0.9159 |
| 3 | 500 | -0.3820 | 0.9380 | 1.6434 | 0.9080 |
| 4 | 500 | -0.3740 | 0.9020 | 1.5773 | 0.9022 |
| ALL | 2498 | -0.5168 | 1.0332 | 1.7068 | 0.9060 |

Signed expression becomes less negative across successive rounds. Mean absolute stance is essentially flat between baseline and round 1, then falls to 0.902 in round 4. This is a change in corpus-level means. Individual agents can move differently and later feeds incorporate earlier responses. The cell summaries and per-agent data are available in the CSVs.

## Regression and what its parameters mean

For agent i in round r, X is the mean signed score of distinct delivered peer posts and Y is the current outgoing stance score. We fit Y = alpha + beta X + error separately by cell and round. Baseline has no peer exposure and therefore no slope. Eligibility requires a valid outgoing score and valid scores for all delivered peers, with at least one peer. Reported n gives the number of eligible agents.

- **Alpha** is fitted outgoing stance when mean incoming stance is zero. **Beta** is the change in fitted outgoing stance per one-point higher incoming stance. The OLS slope is covariance(X,Y) divided by variance(X). Both are estimates across agents.
- **SE** estimates uncertainty under the pair-clustered covariance model. The coefficient variance is SE squared. Incoming and outgoing variance are sample variances in squared stance points. Residual variance is SSE / residual degrees of freedom, and RMSE is the square root of SSE / n.
- **95% CI** is estimate ± the reference t critical value times SE. For a slope, **t0** tests beta = 0 and **t1** tests beta = 1, using (beta − null)/SE. Their two-sided p-values answer different questions. The coefficient CSV includes t, p and CI against zero for *both* alpha and beta.
- **R²** is the fraction of observed outcome variance explained by the regression. Adjusted R² penalizes the number of predictors and may be negative. Neither measures causal influence.
- **Slope contrasts** compare told HIGH with told LOW at fixed actual visibility. The interaction subtracts the actual-LOW contrast from the actual-HIGH contrast. Pair tests use 9,999 sign flips and Holm adjustment within each round. Cell and slope-contrast p-values are unadjusted.

### Cell slopes

| Round | Cell | n | Alpha | Beta | SE | 95% CI for beta | t vs 0 | p vs 0 | t vs 1 | p vs 1 | R² | Adjusted R² |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | HH | 125 | -0.514 | 0.160 | 0.164 | [-0.166, 0.486] | 0.973 | 0.333 | -5.106 | 1.2e-06 | 0.0066 | -0.0015 |
| 1 | HL | 125 | -0.338 | 0.518 | 0.158 | [0.206, 0.829] | 3.285 | 0.00133 | -3.062 | 0.0027 | 0.0771 | 0.0696 |
| 1 | LH | 125 | -0.543 | 0.080 | 0.193 | [-0.301, 0.461] | 0.417 | 0.677 | -4.777 | 4.92e-06 | 0.0014 | -0.0068 |
| 1 | LL | 125 | -0.446 | 0.238 | 0.192 | [-0.141, 0.618] | 1.244 | 0.216 | -3.974 | 0.000119 | 0.0120 | 0.0039 |
| 2 | HH | 125 | -0.407 | 0.187 | 0.173 | [-0.155, 0.528] | 1.083 | 0.281 | -4.713 | 6.45e-06 | 0.0088 | 0.0008 |
| 2 | HL | 125 | -0.198 | 0.373 | 0.174 | [0.029, 0.716] | 2.147 | 0.0338 | -3.615 | 0.000435 | 0.0373 | 0.0295 |
| 2 | LH | 125 | -0.142 | 0.147 | 0.196 | [-0.242, 0.536] | 0.749 | 0.455 | -4.345 | 2.86e-05 | 0.0051 | -0.0030 |
| 2 | LL | 125 | -0.565 | -0.173 | 0.185 | [-0.540, 0.194] | -0.931 | 0.354 | -6.324 | 4.21e-09 | 0.0069 | -0.0011 |
| 3 | HH | 125 | -0.306 | 0.337 | 0.197 | [-0.053, 0.727] | 1.709 | 0.0899 | -3.366 | 0.00101 | 0.0258 | 0.0178 |
| 3 | HL | 125 | -0.391 | 0.266 | 0.200 | [-0.130, 0.661] | 1.328 | 0.187 | -3.674 | 0.000354 | 0.0177 | 0.0097 |
| 3 | LH | 125 | -0.240 | 0.399 | 0.186 | [0.031, 0.767] | 2.144 | 0.034 | -3.231 | 0.00158 | 0.0336 | 0.0258 |
| 3 | LL | 125 | 0.016 | 0.568 | 0.195 | [0.181, 0.954] | 2.909 | 0.0043 | -2.215 | 0.0286 | 0.0667 | 0.0591 |
| 4 | HH | 125 | -0.101 | 0.198 | 0.173 | [-0.145, 0.541] | 1.141 | 0.256 | -4.628 | 9.15e-06 | 0.0104 | 0.0023 |
| 4 | HL | 125 | -0.307 | 0.279 | 0.167 | [-0.051, 0.609] | 1.675 | 0.0964 | -4.325 | 3.11e-05 | 0.0183 | 0.0103 |
| 4 | LH | 125 | -0.218 | 0.246 | 0.224 | [-0.197, 0.689] | 1.100 | 0.273 | -3.366 | 0.00101 | 0.0102 | 0.0022 |
| 4 | LL | 125 | -0.451 | 0.282 | 0.150 | [-0.015, 0.578] | 1.882 | 0.0622 | -4.798 | 4.51e-06 | 0.0180 | 0.0100 |

Cell labels list actual visibility first. All 16 conditional intervals lie below the unit-slope benchmark. Four cell intervals exclude zero before multiplicity adjustment. This supports generally shallow fitted relationships relative to a unit slope within this network. A shallow slope alone cannot establish echo-chamber formation or movement toward neutral stance.

### Do slopes converge?

| Interaction round | Mean of 4 slopes | Mean absolute slope | Range across cells |
|---|---:|---:|---:|
| 1 | 0.249 | 0.249 | 0.437 |
| 2 | 0.133 | 0.220 | 0.545 |
| 3 | 0.392 | 0.392 | 0.302 |
| 4 | 0.251 | 0.251 | 0.084 |

The final round has the tightest spread, and all four estimates are positive (0.198 to 0.282). Their center remains roughly 0.25, almost identical to round 1. Round 3 has the strongest average association. This is descriptive late-round clustering of estimates, with no monotone movement toward zero or formal convergence test. Four repeated rounds in one network are insufficient to infer an asymptotic trend. Pooled OLS slopes by round are 0.261, 0.135, 0.390 and 0.250. Their R² values are about 1.65%, 0.45%, 3.37% and 1.36%.

## Factors and interpretation

The exploratory adjusted regressions include incoming stance, actual and told visibility and their intercept interaction, within-feed stance dispersion (population SD), follower in-degree, writer model and assigned information diet. They use one model per interaction round and a pair-clustered covariance. Coefficients compare otherwise equal modeled covariates, and categorical effects use Gemma and the balanced evidence diet as reference categories. Actual group and in-degree encode related design features. The adjusted models do not isolate causal contributions from the covariates, and their p-values are exploratory and unadjusted.

Writer family stands out descriptively: Phi's fitted outgoing stance is 0.56 to 0.84 points more positive than Gemma's across rounds, after modeled adjustment. Llama's adjusted estimate is more positive in rounds 1, 3 and 4, with nominal p below .05 in those rounds. The round-2 feed dispersion coefficient is −0.361 (nominal p=.047), an exploratory association that needs replication. The cell slope contrasts provide little evidence of a consistent told-visibility difference. For example, at actual HIGH the estimated contrast moves from −0.358 in round 1 (p=.065) to −0.081 in round 4 (p=.716). None of the 12 slope contrasts has nominal p below .05.

Structural follower counts define opportunities to be seen. The delivered feed defines observed exposure. Writer models, evidence diets and incoming content can all covary with output. Shared feeds create across-pair dependence, and post-round-1 incoming stance can already carry effects of others' cues. The pair-clustered intervals describe uncertainty under their working assumptions in this one graph. A single Qwen scorer adds measurement uncertainty outside those intervals.

## Interaction and example

The fixed graph has 6,244 directed follows. Its edge convention is reader to followed author. Realized exposure comprised 9,948 delivered post links. A reply is a separate action pointing to one delivered parent post. The archive records 1,913 reply edges. Use the network layer figure to compare all three and the interaction explorer to select any agent and round.

The worked example uses the smallest ID with all five responses and all five scored peers in each interaction, agent 0. Baseline has no peer feed, and its output is p:0:0 with stance −2. In every interaction, the feed uses the previous-round posts of agents 364, 452, 169, 228 and 179, in that order. Mean incoming stance is −0.4, −0.6, +0.4 and −1.4 in rounds 1–4. Agent 0's corresponding output scores are 0, 0, 0 and −1. The linked workflow contains all five exact response texts, incoming post IDs, texts and scores. Its prompt export includes all context and the prompt hash.

The seeded design fixes the five source authors from shared followees before text generation. The engine filters to the immediately previous round and preserves the saved order. A missing accepted source post is skipped, and whole posts can be trimmed to the prompt budget. The audience cue starts in round 1, the supplied evidence and persona remain in the prompts, and Qwen scoring takes place after generation.

## File guide

- plot_results.ipynb regenerates the five figures. Run it from this folder.
- post_stance.csv, agent_all_rounds.csv, stance_summary.csv, stance_by_cell.csv and stance_all_rounds_by_cell.csv contain post, agent and aggregate scores.
- regression_coefficients.csv contains fit statistics and coefficient uncertainty. round_statistics.csv adds tests against beta=1. paired_by_round.csv and slope_contrasts_by_round.csv contain direct comparisons.
- graph_edges.csv, delivered_feeds.csv, reply_edges.csv and interaction_explorer.html map connections.
- agent_workflow.html, example_feeds.csv, example_responses.csv and example_exact_prompts.txt document the worked example.
