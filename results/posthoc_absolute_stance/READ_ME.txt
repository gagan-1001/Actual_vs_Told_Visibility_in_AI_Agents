POST-HOC ABSOLUTE-STANCE ANALYSIS

Primary: |outgoing stance| = alpha + beta * mean(|incoming post stance|) + error.
Sensitivity: replace mean(|stance|) with |mean(stance)|. These differ when signs mix.
Source is read-only. Existing signed analyses and inference outputs are unchanged.
OLS includes an intercept. Pooled estimates adjust for categorical round (round 1 reference).
SE/95% CI use matched-pair clusters, finite-sample corrections and a t reference.
Within a cell each pair contains only one agent; clustering does not capture dependence between shared-source pairs.
Reported tests are two-sided and unadjusted, so multiple testing must be considered.
Beta > 1 alone does not establish extremity amplification with a nonzero intercept.
The descriptive difference is outgoing extremity minus average incoming extremity.
This is one realized network with a single scorer; results are exploratory, not independent-network causal evidence.
All saved incoming items must be scored; partial feeds and missing outgoing scores are excluded.

Posts: 2498; eligible interaction turns: 2000.

cell                 scope   n    alpha      beta       se    ci_low  ci_high   p_zero        p_one       r2  mean_extremity_difference
  LL               round_1 125 1.338885 -0.139984 0.185411 -0.506964 0.226996 0.451684 9.871392e-09 0.004554                     0.0124
  LL               round_2 125 0.459083  0.435120 0.208339  0.022760 0.847481 0.038796 7.651969e-03 0.032774                    -0.2016
  LL               round_3 125 0.820695  0.105914 0.195141 -0.280325 0.492153 0.588272 1.107454e-05 0.002305                    -0.0176
  LL               round_4 125 0.689353  0.204537 0.205110 -0.201434 0.610508 0.320607 1.697457e-04 0.008144                    -0.0832
  LL pooled_round_adjusted 500 1.019838  0.134206 0.096462 -0.056720 0.325132 0.166632 3.740568e-15 0.017438                    -0.0725
  LH               round_1 125 1.075179  0.086645 0.183187 -0.275933 0.449223 0.637052 2.028805e-06 0.001810                     0.0124
  LH               round_2 125 0.523665  0.325183 0.218136 -0.106569 0.756936 0.138570 2.444214e-03 0.019120                    -0.2656
  LH               round_3 125 0.739530  0.209546 0.198635 -0.183609 0.602701 0.293510 1.167874e-04 0.008529                    -0.0016
  LH               round_4 125 0.704150  0.296386 0.214635 -0.128438 0.721209 0.169800 1.355842e-03 0.016141                     0.0208
  LH pooled_round_adjusted 500 0.918186  0.221566 0.106091  0.011581 0.431551 0.038804 2.494315e-11 0.021787                    -0.0585
  HL               round_1 125 0.718787  0.362522 0.187500 -0.008593 0.733637 0.055460 9.073958e-04 0.028980                    -0.0852
  HL               round_2 125 0.957287 -0.017763 0.201341 -0.416274 0.380748 0.929843 1.505439e-06 0.000066                    -0.2624
  HL               round_3 125 0.344206  0.587535 0.189773  0.211921 0.963150 0.002426 3.164602e-02 0.068006                    -0.0544
  HL               round_4 125 0.974855 -0.039876 0.193205 -0.422283 0.342531 0.836823 3.538592e-07 0.000347                    -0.0384
  HL pooled_round_adjusted 500 0.901326  0.217788 0.097772  0.024271 0.411306 0.027716 7.504760e-13 0.022546                    -0.1101
  HH               round_1 125 0.670810  0.432279 0.188524  0.059136 0.805422 0.023535 3.152224e-03 0.043149                    -0.0452
  HH               round_2 125 0.830194  0.155045 0.201468 -0.243716 0.553807 0.443014 5.174057e-05 0.004902                    -0.1824
  HH               round_3 125 0.487975  0.513271 0.194680  0.127944 0.898598 0.009448 1.371988e-02 0.053784                     0.0176
  HH               round_4 125 0.724931  0.068831 0.183635 -0.294634 0.432295 0.708432 1.405150e-06 0.001141                    -0.1824
  HH pooled_round_adjusted 500 0.852238  0.288426 0.096848  0.096735 0.480116 0.003489 2.368844e-11 0.043072                    -0.0981