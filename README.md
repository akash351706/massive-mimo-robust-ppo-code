# Code, trained weights and results: reinforcement learning from ACK/NACK feedback for joint robust precoding and MCS selection in massive MIMO systems

Akash B, Srividhya R, Department of Electronics and Communication Engineering, Rajalakshmi Engineering College, Chennai, India.
Code, trained weights and numerical results behind the figures and tables of the paper "Reinforcement learning from ACK/NACK feedback for joint robust precoding and MCS selection in massive MIMO systems" (submitted).

- `code/cdppo.py`: simulator, precoders, policy, both training stages. `rel.py`: packet-error limit and wideband extension, tuned baselines.
  `learned.py`: multiplier network, unfolded robust WMMSE, mismatch cases. `gen3gpp.py`: 3GPP TR 38.901 channels (needs sionna-no-rt 2.2.1).
  `wb3gpp.py`: link over these channels. `anchor.py`: WMMSE-anchored variant. `evaluate.py`, `evaluate2.py`, `evaluate3.py`: test routines. `run_main.py`, `run_rest.py`: regenerate the result tables.
  `confirm.py`: repeat of the six mismatch cases on new channels. `recipes.py`, `run_head.py`, `rel_head.py`, `aw_head.py`: training recipes.
- `weights/`: S1, S2 stages 1 and 2; RC with packet-error limit; AD2_<case> mismatch cases; SITE_<scenario> 3GPP; AW, AX_<case>, AY_<scenario> the same three for the anchored variant; AD, AT, AR first adaptation study
  (own credit, team credit, rate network only); ND, SC, B1, B2 ablations; CF conference agent; SUP, UNF learned baselines. Suffix = seed.
- `results/`: numbers behind all tables and figures.
The 3GPP channel files are not included; regenerate them with `gen3gpp.py`: make(scenario, n, seed) with
umi train 8000/11, umi test 6000/12, uma train 8000/13, uma test 6000/14, saved as g_<scenario>_<train|test>.npz (H, v).
Needs Python 3 with jax, numpy, scipy, pandas, matplotlib. The recipes expect CS_WORKDIR to point to a folder that contains `.cache/`; `measured.py` reads the measured channels from `data/meas/`.
Version 3 tunes every baseline on a finer back-off grid, so its numbers replace those of versions 1 and 2. Early cells of the record still show the older, coarser tuning.
New in version 4: `multicell.py`, `train_mc.py` (interference from neighbouring cells; weights MC, MA), `structcov.py` (numerical check of Proposition 2),
`covpol.py` (covariance-aware policy; weights CP_<case>), `evaluate4.py` (held-out tests). Results: results_multicell, results_cov, results_structcov, results_runtime_cov.

New in version 6: measured channels. `readmeas.py` reads the TFRecords, `measured.py` builds the multi-user slots, `train_meas.py` trains (weights MM, MB, MD; final versions MMb, MBb, MDb),
`evaluate5.py` tests on runs 4 and 5 (results_measured.csv). The measurements are not included: F. Euchner, M. Gauger, "CSI Dataset dichasus-005x", DaRUS, doi:10.18419/darus-2204, licence CC BY 4.0.
New in version 8: `results_measured_iterations.csv` (learned MCS on 2 to 30 WMMSE iterations).
New in version 7: stronger baselines and tests. `strong.py` (learned rate network on fixed robust WMMSE, correction of the reported error power, per-user OLLA), `train_strong.py` (training, adaptation cost, soft decoding),
`evaluate6.py`, `evaluate7.py` (held-out tests). Weights: RN learned MCS, RT learned MCS with corrected tau, AT_<case> anchored policy with corrected tau, RM measured channels, RQ estimated covariance, RX neighbouring cells,
SA and SR finite block length (anchored policy, learned MCS), COST curves of the adaptation cost, tau_fix selected corrections. Results: results_strong, final6, olla, olla2, soft, extra, measured2, measured_olla, measured_cov30.
Code, figures and text were written with the help of Claude Opus 5.5 (Anthropic); see the declaration in the paper.

