# Project constitution

Read this before writing or changing code. It holds the decisions, not the code.
If a convention here is wrong, change it in a commit so both of us pick it up.
Owners: Henrik Reiss, Kevin Pesenti. MSc thesis, SSE, due December 2026.

## What the thesis is

Out-of-sample test in European equities of Epstein, Wang, Choi & Pelger (2025),
"Attention Factors for Statistical Arbitrage", ICAIF '25, arXiv:2510.11616.

One research question: does the attention factor result, and the cost advantage that
produces it, survive in European equities?

Two legs:
1. US replication, Jan 1998 - Dec 2021, to validate the pipeline against the paper's
   net Sharpe of 2.28.
2. Europe, SAME window 1998-2021. Weights re-estimated on European data, with
   hyperparameters validated on European data by the same pre-registered searches
   (the headline, decided 2026-10-12) and with the US headline values (comparison).

## Hard invariants

Violating any of these invalidates the result. Tests exist for most of them; do not
weaken a test to make code pass.

- POINT IN TIME. Any feature or universe decision at date t uses only information
  available at t. Universe membership for month m is set by market cap in month m-1.
- Prefix invariance is the operational form: rebuilding features from data truncated
  at t must leave the values at t unchanged. `tests/test_no_lookahead.py` enforces it.
- Europe: one line per company. No secondary listings, no depositary receipts, no
  secondary share classes. The US replication follows the paper instead (decided
  2026-09-23): its Figures 3-4 name depositary receipts (Mizuho, NatWest, Ecopetrol),
  Canadian listings, MLP units, REITs and Alphabet twice, so the US universe ranks every
  listed common-equity line, receipts at company-level cap (docs/us_characteristics.md).
- Weights refit ANNUALLY, on rolling 8-year windows. Not the 125/1000-day schedule of
  Guijarro-Ordonez, Pelger & Zanotti.
- Hyperparameters come only from a pre-registered search on a market's first training
  window, never from out-of-sample years. Europe: the US search's values, or (decided
  2026-10-12) the same searches on Europe's own first window (`configs/europe_search_*.yaml`:
  fit 1993-1995, net Sharpe on 1996-1997; only the data differ from the US searches).
- A Sharpe above 10 is a diagnostic of a broken universe, not a result. Long & Xiao
  (2024) was withdrawn for exactly this.
- US CRSP data comes from the CIZ tables (`crsp.dsf_v2`), never legacy `crsp.dsf`.
  Legacy stopped updating after 2024 and silently truncates the sample. CIZ folds the
  delisting return into `dlyret` on the delisting day, so no Shumway (1997) merge is
  needed, BUT that row fails the common-share flags (they are blank on it): it is
  pulled separately (`crsp_delisting.parquet`) and merged in stage 2. The first build
  (2026-09-15) lacked it; fixed 2026-09-22.

## Paper parameters (verified against arXiv 2510.11616, 2026-09-06)

- Universe: 500 largest by prior-month market cap.
- 39 characteristics in six themes, built per Chen, Pelger & Zhu (2024),
  rank-quantile normalised; 79 features after adding cross-sectional medians and rf.
- Embedding dim 32. K queries with softmax factor weights. K=30 is the headline.
- LongConv time-series filter: 1 layer, 32 hidden. Residual lookback 30 days.
- lambda_Var = 100.
- Cost term in the objective: 0.0005 * ||w_t - w_{t-1}||_1 + 0.0001 * ||max(-w_t, 0)||_1.
- Reference results (Table 2): attention K=30 gross SR 3.97 (mu 16.66%, sigma 4.20%),
  net SR 2.28 (mu 9.52%), market beta 0.05. Costs mu - mu_net = 7.14% a year, ~2.8bp
  a day, imply turnover ~0.47/day at 5bp/1bp with a short leg of 0.5 (||w||_1 = 1).
  PCA + LongConv, K = 1-100: gross SR 2.3-2.8 (sigma 5.3-5.9%) falls to 1.2-1.6 net.
  PCA + OU goes negative net for every K.

## Headline specification (decided 2026-10-10)

- Configs: `configs/us_headline.yaml`, `configs/europe_headline.yaml`. Until 2026-10-12
  one set of hyperparameters for both markets, selected by the pre-registered US search
  (`configs/us_search.yaml`, fit 1990-1995, net Sharpe on 1996-1997; run
  20261010T110947Z_search_K30_val1996-1997): sobol-036 = lambda_var 17.6, input_scale
  87.9, score temperature 0.342, lambda_ridge 2.63e-5, batch 125, cumulative input /
  window_vol, level_hidden 0; the rest is Table 4. Kevin's sobol-009 placed 4th.
- Every reported return uses validated values (2026-10-10): the PCA benchmarks and the
  rows that change how the model trades (raw input, lag 1) get their own searches on the
  same window (`searches:` in `configs/thesis_matrix.yaml`); rows that change only the
  data keep the headline values.
- Europe: europe17 (all 17 exchange countries), top 200 by prior-month cap, ECU to 1998 /
  EUR after, training from 1993. europe12 is a robustness row.
- Europe holidays: gaps of <= 3 pooled days filled with a zero local return (stage 2b,
  `scripts/fill_europe_holidays.py` -> `data/<market>/holfill/`) and positions held on
  every non-traded close (`execution.stale_when_closed`). `data/<market>/shared/` stays
  the unfilled build, for the robustness row.
- Execution lag 0 (the paper's timing); lag 1 is a robustness row.
- Europe headline = Europe-validated values (decided 2026-10-12, before any of those
  runs existed): `configs/thesis_matrix_europe.yaml` reruns every Europe row of the
  thesis matrix with the winners of the six searches repeated on Europe's first window
  (each carries its US winner into the finalists); results in `runs/_matrix/thesis_eu`.
  The Europe rows of `runs/_matrix/thesis` (US values) are the comparison, not the
  headline, whatever the two show.
- Paper-gap diagnostics (2026-10-16): `configs/gap_matrix.yaml` (with the 800-name build
  `configs/us_data_top800.yaml` -> `data/us/top800`) tests the explanations of the gap to the
  paper in `Thesis/diagnostics/2026-10-16_paper_gap`. Diagnostic rows only: they never
  replace a headline value and select nothing; results in `runs/_matrix/gap`. Likewise
  `configs/gap2_matrix.yaml` (2026-10-19; size vs breadth, with the ranks 301-800 build
  `configs/us_data_rank301_800.yaml` -> `data/us/rank301_800`): results in `runs/_matrix/gap2`.
- Fixed-window experiment (2026-11-01), outside the thesis rows: `configs/exp_fixedwin_matrix.yaml`
  compares `policy.residual_window: fixed` (the 30-day window re-hedged with the trade date's
  model, `configs/us_headline_fixedwin.yaml`) with the headline's rolling window. Results in
  `runs/_matrix/exp_fixedwin`; never a headline value. The full sequential version
  (`configs/exp_fixedwin_full_matrix.yaml`: the thesis `us_attention` row twice, K 1-100, seeds
  0-4) gives the fixed row its own search, `configs/us_search_fixedwin.yaml` (= us_search.yaml
  with residual_window held fixed); results in `runs/_matrix/exp_fixedwin_full`.
- Ensemble experiment (2026-11-02), outside the thesis rows: averaging the five seeds' weights into one
  book raised K = 30 net Sharpe out of sample (`runs/_matrix/exp_fixedwin_full/seed_ensemble.py`), an
  idea found after seeing those runs. So the validation window decides first:
  `scripts/ensemble_validation.py` (`configs/us_ensemble_val*.yaml`, K = 30) compares the search winner on
  five seeds with the search's top five configurations, and `configs/exp_ensemble_k30_matrix.yaml` runs
  the other four candidates out of sample. Never a headline value until a decision says so.
- Receipts experiment (2026-11-04): removing depositary receipts from the saved
  K = 30 books lowered net Sharpe by about 0.55, all of it before 2010, an idea found after seeing those runs
  (`runs/_matrix/exp_ensemble_k30/traded/rebook_no_receipts.py`). `configs/exp_no_receipts_matrix.yaml` retrains
  the headline on two universes, rows that change only the data and so keep the headline values:
  `configs/us_data_no_receipts.yaml` (the 500 largest non-receipts) and `configs/us_data_drop_receipts.yaml`
  (the default members without their receipts, not replaced). Results in `runs/_matrix/exp_no_receipts`; they
  bear on the US-Europe comparison, since Europe has no receipts. Retrained, the row with empty slots also loses
  after 2010, so "all of it before 2010" describes the re-booking only. Decided 2026-11-06: `us_no_receipts` is a
  robustness row of Table 11, read from that matrix on seeds 0-2 like the other rows (`scripts/thesis_tables.py`);
  `us_drop_receipts` stays a diagnostic. Never a headline value.
- Model v2 (decided 2026-11-06): `configs/us_headline_v2.yaml`, `configs/europe_headline_v2.yaml`, the headline
  with four changes, all config keys, so every earlier row still reproduces. (1) X is the 39 rank
  characteristics: the 39 medians and rf are the same for every name on a date, so they cannot move a softmax
  over names, whatever the paper's 79 features intend; `level_hidden` has nothing left to read and stays 0.
  (2) `features.timing: asof` reads `features_asof.parquet` (stage 2c, `scripts/build_asof_tables.py`): monthly
  and annual characteristics reach X on the first trading day of a month instead of the second, ranks are over
  that day's universe and an entrant has real values. Same numbers as before on every other day. (3)
  `policy.residual_window: fixed` with `data.returns_history`: a name trades from its first day in the universe
  on returns from before it entered, residualised with the trade date's factor model, once it has 30 of them.
  (4) The policy input is cumulative, not searched, in both markets (Europe's 2026-10 search had picked raw).
  `configs/thesis_v2_matrix.yaml` reruns every attention row but the raw-input ones with new searches
  (`configs/*_search_v2*.yaml`, same windows, budget and rule), plus a ladder of K = 30 rows on the old values,
  one change at a time; results in `runs/_matrix/thesis_v2`. The fixed window was tested out of sample before
  it was adopted (`runs/_matrix/exp_fixedwin_full`). The rows above stay the
  headline until the results are in and a decision says otherwise.
- PCA rows under model v2 (2026-11-06): `configs/thesis_v2_pca_matrix.yaml`, six searches
  (`configs/*_search_pca_v2*.yaml`, `*_search_ou_v2.yaml`) and every PCA row, with a ladder; results in
  `runs/_matrix/thesis_v2_pca`. Two of the four changes reach PCA: `policy.residual_window: fixed`
  (`trading.make_fixed_windows`) and cumulative input. PCA reads no characteristics, and a PCA name already has 252
  days of returns, so as-of features and `returns_history` do nothing; stage one is unchanged. The PCA book
  holds 486 of 498 names (Europe 186 of 199) against attention's 497 (198.5). Not the same experiment as attention's
  fixed window: B_t is fitted on a span containing the window days, so the re-hedged path is in sample for the
  hedge, and its sd falls 14% (US K = 30), 18% (Europe K = 30), 42% (US K = 100) against rolling. Read
  the ladder before calling the two rows like for like. The rows of `runs/_matrix/thesis` stay until a decision.
- Table 4 search (2026-11-08): `configs/us_search_t4.yaml`, `configs/europe_search_t4.yaml` search every tuning
  parameter of the paper's Table 4 (hidden dim, dropout, attention dim, epochs, LongConv layers, lambda_VAR, LR,
  weight decay, LongConv init, lambda_squash) next to the five open settings of the v2 searches, on the same window
  with model v2: 512 Sobol points, top 10 on three seeds, the paper's Table 4 as `base` and the v2 winners as
  named finalists. `configs/search_t4_k30_matrix.yaml` runs K = 30, `configs/search_t4_allk_matrix.yaml` one search
  per K (same out dir `runs/_matrix/search_t4`). Two Table 4 knobs needed code: `policy.layers` > 1 (every window
  position through each layer but the last: 8.5x a one-layer epoch at hidden 32) and `policy.kernel_init: random`.
  One layer with `geom_decay` is the model of every earlier run, number for number. Searches only: no value
  replaces a headline value until a decision says so. The K = 30 searches ran on CPUs (2026-11-08); the other K
  can run on GPUs (`configs/search_t4_allk_gpu_matrix.yaml`, `--device cuda`, docs/cloud_runs.md section 19): the
  same searches, but a GPU trial is not the CPU trial number for number (other dropout draws and float sums), so
  `scripts/gpu_probe.py` checks the ranking first, and the thesis has to say which K ran where.
- Quick per-K search, US (2026-11-09): `configs/search_t4q_us_matrix.yaml` runs `configs/us_search_t4_quick.yaml`
  once per K: the Table 4 space with one LongConv layer, the first 256 points of the same Sobol draw, finalists
  on seeds 0-2, `us_v2_headline` as a named finalist (not the 2-layer K = 30 Table 4 winner, which waits for the
  Table 4 decision). Its rows `us_attention_t4q_K<K>`
  trade 1998-2021 on seeds 0-4 with each K's own winner. Decided before any of it existed: they are DIAGNOSTIC
  rows, what choosing the values per K buys out of sample, compared on the same seeds with thesis_v2's
  `us_attention` (the K = 30 values at every K); never a headline value until a decision says so. Asked after
  the out-of-sample K = 100 rows of `runs/_matrix/thesis_v2` had been seen.
  Results in `runs/_matrix/search_t4q`.
- Quick per-K search, Europe (2026-11-09): `configs/search_t4q_eu_matrix.yaml` runs
  `configs/europe_search_t4_quick.yaml` (the US quick search on Europe's first window, only the data differ) once
  per K, each carrying that K's US quick winner into its finalists (`keep_from: search_t4q/us_t4q_K<K>`, read from
  the finished US matrix). Its rows `eu_attention_t4q_K<K>` trade 1998-2021 on seeds 0-4 with each K's own Europe
  winner. Decided before any of it existed: DIAGNOSTIC rows, compared on the same seeds with thesis_v2's
  `eu_attention`; never a headline value until a decision says so. Asked after the US quick search, its rows and
  the Europe rows of `runs/_matrix/thesis_v2` had been seen. Results in
  `runs/_matrix/search_t4q_eu`.
- Per-K headline (decided 2026-11-10, Henrik): the per-K rows are now the HEADLINE in both markets,
  `us_attention_t4q_K<K>` (`runs/_matrix/search_t4q`) and `eu_attention_t4q_K<K>` (`runs/_matrix/search_t4q_eu`),
  each K trading with the winner of its own search. Reason: choosing the values per K is the more sensible approach
  than carrying the K = 30 values to every K. thesis_v2's `us_attention` and `eu_attention` (the K = 30 values at
  every K) become the comparison. Decided after both sets of out-of-sample rows had been seen.
  Not done yet: the PCA + LongConv and OU benchmarks have no per-K searches (their rows are still those
  of `runs/_matrix/thesis`; `thesis_v2_pca` never ran), and every K = 30 exhibit of the write-up (periods,
  ensembles, ablations, diversity) is on the v2 values, which are not the per-K winner at K = 30 in the US.
- Per-K PCA benchmarks (2026-11-10): `configs/pca_perk_matrix.yaml` gives PCA + LongConv and PCA + OU the per-K
  treatment of the attention headline, both markets. LongConv: `configs/{us,europe}_search_pca_perk.yaml` once per
  K (1, 3, 5, 8, 15, 30, 100) = the attention quick search's space for every knob the PCA policy has, one layer,
  same 256 points of the same draw (the four attention-only knobs stay in the space as `{unused: true}`, drawn and
  dropped, so PCA sobol-i has attention sobol-i's LongConv values), finalists top 10 + base (Table 4) + the October
  K = 30 PCA winners on seeds 0-2, same window; Europe keeps that K's US winner. OU: the 3 x 3 grid at each K.
  Mechanics: fixed residual window + cumulative input, AND every search and row again with the rolling window
  (`*_pca_perk_rolling.yaml`, `us_search_ou.yaml`), because the fixed window's hedge is in sample (above); which
  window is the PCA headline is decided after the results, plus the never-run K = 30 ladder of thesis_v2_pca. Rows
  `<market>_pca_longconv_perk[_rolling]_K<K>` (seeds 0-4) and `<market>_pca_ou_perk[_rolling]_K<K>` (one run:
  deterministic), 1998-2021. CANDIDATES for the benchmark headline; the rows of `runs/_matrix/thesis` and
  `thesis_eu` stay until a decision. Designed after the out-of-sample attention per-K rows and the October PCA rows
  had been seen. Results in `runs/_matrix/pca_perk`.
- Per-K benchmark headline (decided 2026-11-10, Henrik, after the pca_perk results): the FIXED-window per-K rows
  are the benchmark headline in both markets, `<market>_pca_longconv_perk_K<K>` and `<market>_pca_ou_perk_K<K>`
  (`runs/_matrix/pca_perk`, run 2026-11-10, commit 35b8d63). Reason: the attention headline also uses the fixed
  window (model v2), so attention against PCA is like for like. The thesis has to say that the fixed window's hedge
  is in sample. The rolling twins (`*_perk_rolling_K<K>`) and the October rows of `runs/_matrix/thesis` and
  `thesis_eu` become the comparison. Decided after the out-of-sample rows had been seen.
  Report: `Thesis/diagnostics/2026-11-10_pca_perk` (private, outside the repo).
- K = 30 exhibits on the per-K values (decided 2026-11-10, after the out-of-sample results had been seen):
  `configs/table4_k30_rerun_matrix.yaml` reruns the drivers table (the six theme ablations, `features.drop_groups`)
  and the US top-200 row on the per-K K = 30 values (the winner of `search_t4q/us_t4q_K30`, sobol-076) instead of
  the v2 values, seeds 0-4, 1998-2021, with `us_attention_t4q_K30_base` as a reproduction check of search_t4q's
  K = 30 row. Results in `runs/_matrix/table4_k30_rerun`.
- Objective without R_f (decided 2026-11-17, Henrik): `objective.subtract_rf: false` in all ten base configs, so
  training maximises mean(net) / sd(net), the same Sharpe the validation search scores and the tables report.
  Reason: the book is roughly self-financing, so its net return is already an excess return. Every run and search
  before this date trained with the paper's (Rbar_net - R_f) / sd; their saved configs still say true and
  reproduce. rf stays a model input. Nothing has been rerun under the new objective yet.
- Full rerun, thesis_v3 (decided 2026-11-17, Henrik, before any of it ran): `configs/thesis_v3_matrix.yaml` reruns
  every reported row on the objective without R_f and the audited input data, with the rules of the per-K headline:
  attention and PCA + LongConv each with its own search per K, PCA + OU on its grid, both markets, seeds 0-4,
  1998-2021; at K = 30 the six theme ablations (both markets), the US top 200 and the 2022-2025 holdout (both
  markets). Added at K = 30, both markets: (1) the search's #2 and #3 finalists out of sample (`hyper_rank`), and an
  ensemble validation (`ensembles:`, scripts/ensemble_validation.py) that decides on 1996-97 whether the thesis
  reports the winner's five-seed book or the top-three x five-seed book (`compare: [seeds, all]`); every book is
  reported either way, and the ensemble chapter uses K = 30 in both markets. (2) Three mechanism rows, each with its
  own search (the 2026-10-10 rule): trained without costs in the objective, its search scored on gross Sharpe, its
  rows reported after 5bp / 1bp (`evaluation.turnover_cost` / `short_cost`, `metrics.eval_costs`); two-step attention
  (`training.two_step`: factors on explained variance first, then the policy on the frozen residuals); trained and
  traded at lag 1. Spec names are those of search_t4q / search_t4q_eu / pca_perk / table4_k30_rerun. Run on
  Kevin's AWS account (docs/rerun_thesis_v3.md); results in `runs/_matrix/thesis_v3`. The earlier matrices become
  the comparison.
- Halts closed, not masked (decided 2026-11-18, Henrik, before thesis_v3 ran; Kevin's data check, item 2):
  `data.return_gaps: closed` in the base configs. The loaders had masked a member on any day without a return, so
  the day-t weight, decided at the close of t-1, knew the stock would not trade on t, and the book sold before the
  gap and missed the reopening return. Now a run of days without a row inside a name's trading life, at most 63
  market days long, is a halt: return 0 and market closed from its first member day to its end (like a
  holiday-filled row), so the position is held and earns the reopening return; days after a name's last return and
  longer runs stay masked (exits). `src/afe/data/return_gaps.py` holds the rule (slots, PCA panel, robustness
  re-scoring all read it); the PCA stage-one meta records it and the runner refuses a mismatch. 2026-11-17 builds:
  US 239 member-days (193 in 1998-2021), Europe 3,169 (194). Every run before it used `masked` and reproduces.
- Gross-objective cells of the mechanism table (decided 2026-11-23, Henrik, AFTER thesis_v3's out-of-sample rows had been
  seen): `configs/thesis_v3_gross_matrix.yaml`, K = 30, both markets, seeds 0-4. Two-step
  attention (`training.two_step`) and PCA + LongConv trained without costs (`objective.turnover_cost` / `short_cost` 0), each with
  its own search on 1996-97 (the costs held at 0, so it scores gross Sharpe) and reported after 5bp / 1bp
  (`evaluation.*_cost`). Completes {joint attention, two-step attention, PCA} x {net, gross} with thesis_v3's rows:
  same code, data, seeds and rules, `thesis_v3_matrix.yaml` unedited. DIAGNOSTIC rows, never a headline value. Results in
  `runs/_matrix/thesis_v3_gross`; docs/cloud_runs.md section 24.
- Review follow-ups (decided 2026-11-26, Henrik, after the external review of 2026-11-25 and AFTER thesis_v3's
  out-of-sample rows, its 2022-2025 holdout included, had been seen; `Thesis/part2/v13/REVIEW_FINDINGS.md`). Three
  matrices, K = 30, both markets, seeds 0-4, same code, data bundle and rules as thesis_v3, returns after 5bp / 1bp.
  Tier 1 `configs/review_t1_matrix.yaml`: PCA + LongConv and PCA + OU on 2022-2025 with the PCA headline values (stage
  one rebuilt to 2025 into `pca_l252_2025`, `configs/<m>_pca_stage1_2025.yaml`), and a lambda_Var sweep of the joint
  model on the headline values (0.1, 1, 10, 100, 1000 in both markets; a very large lambda_Var approaches the
  two-step model, which itself has no lambda_Var); the five-seed holdout books come from the saved weights
  (`scripts/holdout_books.py`), no training. Tier 2 `configs/review_t2_matrix.yaml`: the headline with
  `objective.subtract_rf: true`, and the paper's values (the searches' `base`). Tier 3 `configs/review_t3_matrix.yaml`:
  a US top-200 quick search at K = 30 (Europe has its own 200-name search, the US top 200 traded with the US-500
  values) and its winner on 1998-2021; for it, `search_validation.py` loads members up to cap rank 200 when a search
  holds `sample.universe_size` in `fixed` (no earlier search does). Headline values sit in blocks copied from
  thesis_v3's resolved configs. DIAGNOSTIC rows, never a headline value. Results in `runs/_matrix/review_t1`,
  `review_t2`, `review_t3`; docs/cloud_runs.md section 25.
- PCA lookback windows (2026-12-03, Henrik, AFTER every thesis_v3 row had been seen): BACKGROUND RESEARCH, not a thesis
  row. `configs/exp_pca_window_matrix.yaml`, US only, PCA + LongConv only, K = 15 and 30, seeds 0-4, 1998-2021, each K
  on its thesis_v3 PCA headline values (no search per window). One knob, the stage-one lookback L = `factors.cov_window`
  = `factors.loading_window` (the loadings are regressed on the last loading_window days of the PCA window, so the two
  move together): 63, 126, 504 (`configs/us_pca_stage1_cw<L>.yaml` -> `data/us/shared/pca_cw<L>`) against 252, which
  is thesis_v3's own row rerun on the same machine. L = 504 starts training in 1991 (`sample.data_start`: the data
  begin in 1989), so its 1998 model has 7 years. Selects nothing, never a headline value. Results in
  `runs/_matrix/exp_pca_window`; docs/cloud_runs.md section 26.
- Wide search, US, K = 30 (2026-12-07, Henrik, AFTER every thesis_v3 row had been seen): BACKGROUND RESEARCH, not a
  thesis row. `configs/search_wide_k30_matrix.yaml` runs `configs/us_search_t4_wide.yaml` once: the quick search's 15
  dimensions, window, model v2 and rule, each range at least as wide, wider past every edge thesis_v3's US K = 30 winner
  sat on (hidden to 256, epochs from 3, ridge to 1e-7, squash to 0.1) and about a decade wider elsewhere; 512 points
  of a new Sobol draw (sobol-i is not the quick search's), finalists top 10 + base + `v3_headline` (that winner) on
  seeds 0-2. Rows on seeds 0-1, 1998-2021, run with `--split-years` (each year its own job, then a merge): the winner,
  and the comparison `us_attention_headline_K30`, the headline values (thesis_v3's `us_attention_t4q_K30`) split the
  same way on the same machine. A split run is not the sequential run number for number, so the wide row compares
  with that row only. Selects nothing, never a headline value. Results in `runs/_matrix/search_wide`;
  docs/cloud_runs.md section 27. For split runs, `merge_year_runs.py` now copies the yearly `models/<year>.pt` into
  the merged run and `check_matrix_outputs.py --list-run-dirs` lists the year runs, so they are packed (2026-12-07).

## Trading costs: limits, not replication

The thesis does NOT reproduce European execution costs one for one. That needs intraday
quote and venue data and a calibrated impact model, none of which we are simulating.

- Headline statistic is the BREAK-EVEN COST: the per-trade cost at which each strategy
  stops earning.
- Performance is reported as a FUNCTION of assumed cost, not at a single point. The
  paper's 5bp/1bp is one point on that curve, kept for comparability.
- Statutory transaction taxes are a computable floor, not a cost model:
  UK stamp duty 50bp on purchases, French FTT 30bp, Italian FTT 10bp.
- Spreads, market impact, venue fragmentation and borrow costs are named as unmodelled.

## Data

- US characteristics: CRSP CIZ + Compustat, cross-checked against Open Source Asset
  Pricing (Chen & Zimmermann 2022).
- Europe returns and market cap: Compustat Global Security Daily via WRDS.
- Europe characteristics: Jensen, Kelly & Pedersen Global Factor Data
  (`contrib.global_factor` on WRDS). Forward-fill monthly to daily as in the US build.
- Europe evaluation factors: Fama-French international five-factor; JKP as cross-check.
- European universe: 200 largest pooled across the 17 exchange countries of europe17
  (GB DE FR CH NL IT ES SE BE DK FI NO IE PT AT LU GR), point in time monthly, returns
  in ECU/EUR with USD as robustness. (The proposal's 500 was replaced on 2026-10-10:
  EU rank ~125-193 has the cap of the US 500th.)

- Input audit (2026-11-17, Henrik: the clear fixes plus the recommended options, then rebuild;
  `Thesis/diagnostics/2026-11-17_input_data_audit`, private). Every build since reads: Europe
  COGS/XSGA zeros of cost-by-nature filers and zero-asset records as missing, ECU accounts at 1,
  twelve bad FX quotes dropped, RELX NV+PLC and Royal Dutch+Shell T&T as one company each (group
  accounts), Arcelor's old gvkey out after its merger; US broken-quote no-trade days folded into the
  next return, ABB's 2023 delisting return dropped, three oversized receipts excluded, receipts
  ranked only if they traded on 90% of the last six months' days, a line ranked only after a month
  of listing, the 20,000x receipt guard only without a home-market cap, Nasdaq volume Gao-Ritter
  adjusted; both markets Spread = Corwin-Schultz (split-adjusted), Vol = value traded, December ME
  used only while the company cap stays within 8x of it grown by its return. Config keys in
  `configs/us_data*.yaml` and `configs/europe1{7,2}_data.yaml`; docs/us_characteristics.md and
  docs/europe_build.md say what each does. Every run before it used the old data, backed up in
  `data/<market>/private/prev_20261117_audit`. Same day, from Kevin's data check (Henrik: "fix and
  rebuild"): a line is ranked only if still listed at the end of the ranking month (both markets);
  Europe hands a company to its other line when its carrying line is delisted mid-month, keeps the last
  traded close on non-traded rows, and sets INVT 0 on bank and insurer records; US receipts keep an
  ended CCM link (AmBev 1998-2013) and the US rf comes from the monthly T-bill. PCA residuals
  (`pca_l252`) are not shipped: the matrices' `prep` step builds them on the run machine.

OPEN, to settle before the feature builder is written: JKP's European characteristics do
not map one to one onto the 39 US Chen-Pelger-Zhu definitions. Current plan is the
INTERSECTION so both markets share one feature definition, at the cost of dropping
characteristics. Alternative is JKP's fuller European set at the cost of comparability.

## Working rules

- NO DATA IN THE REPO. CRSP, Compustat and JKP extracts are licensed. `data/` and
  `*.parquet` are gitignored. WRDS credentials live in `.env`, never in code.
- Notebooks are not source. The pipeline lives in `src/afe/` with YAML configs in
  `configs/`. Notebooks are for looking at results and have outputs stripped.
- Never report a number that did not come out of a run directory. If you do not have
  the number, say so. Do not estimate, interpolate or recall it from the paper and
  present it as ours.
- Every run writes a directory under `runs/` containing the resolved config, git commit
  hash, seed, package versions and a metrics JSON. See `src/afe/runs.py`.
- Numerical invariant tests are written by hand from the paper, not generated. A test
  written by the same model that wrote the code mostly asserts that the code does what
  it does.
- Pull requests stay under roughly 300 lines. Anything larger does not get read
  properly, and unread generated code is how a lookahead bug reaches the thesis.
- Neither of us merges code we generated without the other reading the diff.
- Interfaces before implementation. `docs/schemas.md` is the contract between the data
  layer and everything downstream. Change it in its own commit, before the code.

## Ordering

Europe does not start until the US replication reproduces net Sharpe near 2.28.
Until then, downstream work runs against the synthetic fixture in
`src/afe/data/synthetic.py`, which conforms to the same schema.

## Ownership

- Henrik: data and universe layer. WRDS extraction, universe construction, feature
  build, both markets to one schema.
- Kevin: attention factor model, LongConv policy, evaluation, break-even cost curve.
- Both review each other. Swap halves later in the project so both can defend all of it.
