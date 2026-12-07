# Running on a rented machine (AWS spot)

A full 1998-2021 run trains 24 independent annual models one after another: about an hour
on the laptop at K=30, and a multiple of that for several seeds or yearly lambda
selection. The years do not depend on each other, so on a machine with many cores every
year can be its own process and the whole run takes about as long as its slowest year.

- `scripts/run_years_parallel.sh` starts one process per year (and seed), N at a time,
  and merges the results.
- `scripts/merge_year_runs.py` puts the per-year run directories back into one. The only
  number that changes is turnover on each year's first date: a standalone year starts from
  no position, the sequential runner from last year's book. Merged metrics equal the
  sequential ones (checked on the K=1 run of 2026-09-24: largest daily turnover difference
  1.4e-7, float32 rounding; and end to end, validation runner on 2020-2021 at one epoch:
  parallel and sequential print the same metrics line).
- `scripts/cloud_setup.sh` installs the pinned environment on Ubuntu 24.04.

Why CPU and not GPU: the runners never move tensors to a device, and one training step is
small (500 names, 30 factors, 125 days), so a GPU would need code changes and would still
lose to 24 CPU processes.

Which runners reproduce a sequential run: `run_attention_us_val.py` seeds every year from
(seed, year), so parallel and sequential give the same numbers. `run_attention_us.py`
seeds once per process, so every standalone year starts from the same draw; that is a
valid run but not the same numbers as its sequential version.

## 0. Before the first run: licence

`returns.parquet` holds CRSP returns and `features.parquet` is built from CRSP and
Compustat. Check with the SSE library that the WRDS subscription allows processing on a
cloud machine you control. Whatever the answer, keep to an EU region, encrypt the disk,
never share the machine, and terminate it (which deletes the disk) when done.

## 1. One-time AWS setup (console, about 15 minutes plus the quota wait)

1. Sign in at console.aws.amazon.com. Region, top right: **Europe (Stockholm) eu-north-1**.
2. **Spot quota.** New accounts may only run a few spot vCPUs. Service Quotas -> AWS
   services -> Amazon Elastic Compute Cloud (Amazon EC2) -> **All Standard (A, C, D, H, I,
   M, R, T, Z) Spot Instance Requests** -> Request increase at account level -> 96.
   Approval takes minutes to a day, so do this first.
3. **SSH key.** Use the laptop key already in the Windows agent. In PowerShell:
   `Get-Content $HOME\.ssh\id_ed25519.pub | Set-Clipboard`. Then EC2 -> Key Pairs ->
   Actions -> Import key pair, name `henrik-laptop`, paste, Import. The private key never
   leaves the laptop.

## 2. Launch the machine (every run, about 5 minutes)

EC2 -> Instances -> **Launch instances**:

| field | value |
|---|---|
| Name | `afe-run` |
| AMI | Ubuntu Server 24.04 LTS, 64-bit (x86) |
| Instance type | `c7i.24xlarge` (96 vCPU, 192 GiB). If not offered or pricey: `c6i.24xlarge`, `c6a.24xlarge`, `m7i.24xlarge`. Stay on x86 (Intel/AMD), like the laptop |
| Key pair | `henrik-laptop` |
| Network settings | Create security group, Allow SSH traffic from **My IP** only |
| Storage | 30 GiB gp3; Advanced -> Encrypted: Yes |
| Advanced details -> Purchasing option | tick **Spot instances**, keep the defaults (one-time, terminate on interruption) |

Launch, open the instance, copy its **Public IPv4 address**. Current prices: EC2 -> Spot
Requests -> Pricing history. Sizing rule: jobs = min(vCPUs / 4, RAM GiB / 5). Each
process of the validation runner loads 1990 to its year and peaked at 4.4 GB for 2021.

## 3. Send code and data (PowerShell on the laptop)

The code goes as a git bundle, so run directories on the machine still record the commit.
Bundle the branch you want to run; it must be committed.

```powershell
$IP = "1.2.3.4"   # the Public IPv4 address
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-integration
git bundle create $env:TEMP\afe.bundle ops/parallel-year-runs
tar -cf $env:TEMP\us_shared.tar -C C:\Users\henri\Desktop\SSE\masterThesis\attention-factors-europe\data\us\shared returns.parquet universe.parquet features.parquet
scp $env:TEMP\afe.bundle $env:TEMP\us_shared.tar "ubuntu@${IP}:~"
ssh "ubuntu@$IP"
```

The first `scp` asks to trust the host key: type `yes`. The data is about 126 MB.

## 4. Set up the machine (on the VM, about 5 minutes)

```bash
git clone -b ops/parallel-year-runs ~/afe.bundle ~/dlsa      # sudo apt-get install -y git if missing
cd ~/dlsa/attention-factors-europe
mkdir -p data/us/shared && tar -xf ~/us_shared.tar -C data/us/shared
bash scripts/cloud_setup.sh                                  # ends with "afe ok, torch 2.14.0+cpu"
export PYTHON=~/afe-venv/bin/python
nproc && free -g
```

Smoke test, two years at one epoch (numbers meaningless, a few minutes):

```bash
bash scripts/run_years_parallel.sh --jobs 2 --threads 4 --first 2020 --last 2021 -- \
    scripts/run_attention_us_val.py --K 30 --epochs 1 --grid 0.1
```

It should end with `finished: 2 run directories, 0 failed` and a merged metrics line.

## 5. The run (on the VM)

Run inside tmux so a dropped SSH connection does not kill it:

```bash
tmux new -s afe
export PYTHON=~/afe-venv/bin/python
bash scripts/run_years_parallel.sh --jobs 24 --threads 4 -- \
    scripts/run_attention_us_val.py --K 30 --select once
```

Detach with `Ctrl-b` then `d`; come back with `tmux attach -t afe`. Watch with `htop`, or
`tail -f runs/_logs/*/s0_2021.log`. Every process first repeats the lambda selection on
1990-1997 (the same computation in each, so it costs money, not time), then trains its
year. Expect roughly 4 laptop refits of wall time, 10-20 minutes; not yet measured on AWS.

Variants: more seeds with `--seeds "0 1 2 3 4"` (Table 3 of the paper averages seeds; 120
processes, 24 at a time); the score target jointly with `--tau-grid 0.5 1 2`; a fixed
lambda with `-- scripts/run_attention_us.py --K 30 --config <config>`.

The last lines print the merged metrics and the merged run directory,
`runs/<stamp>_attention_val_K30_s0_merged/`. That directory is the result to cite; its
manifest lists the per-year directories it came from.

## 6. Bring the results home and shut down

On the VM: `tar -czf ~/runs.tgz -C ~/dlsa/attention-factors-europe runs`. Then in
PowerShell on the laptop:

```powershell
scp "ubuntu@${IP}:~/runs.tgz" $env:TEMP\
tar -xzf $env:TEMP\runs.tgz -C C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-integration\attention-factors-europe
```

Then EC2 -> Instances -> select -> Instance state -> **Terminate**. Check that EC2 ->
Volumes is empty and EC2 -> Spot Requests has nothing open. Until the instance is
terminated it is billed, whether or not anything runs.

## If AWS takes the machine back

Spot instances can be reclaimed with two minutes' notice, and everything on the disk
goes with them, finished years included. Runs are short, so relaunch and start over.
(For a long matrix see section 18: a persistent request that stops instead of terminating.) If
it keeps happening, pick another instance type or availability zone, or tick nothing
under Purchasing option (on-demand) for the 20 minutes. A single year that failed can be
rerun alone (`--first Y --last Y`) and merged with the others:
`$PYTHON scripts/merge_year_runs.py $(cat runs/_logs/<stamp>/run_dirs.txt) runs/<rerun dir>`.

Numbers from different CPUs differ in the last digits (float rounding), which is far
below seed noise.

## 7. The thesis matrix (2026-10-10)

`configs/thesis_matrix.yaml` is the whole set of runs behind the thesis tables, fixed
before any of it ran: the headline grid (attention, PCA + LongConv, PCA + OU, every K, five
seeds, both markets), the characteristic-group ablation, the robustness rows and the
2022-2025 holdout: 239 runs. `scripts/run_matrix.py` runs them on one machine: each job is
one full sequential runner process (all years, so lagged and held positions cross year
ends exactly as on the laptop; no year merging), longest first, as many at a time as
`--jobs` and the memory budget allow. The two PCA stage ones are built on the machine first.

Every return uses validated hyperparameters (fit 1990-1995, net Sharpe on 1996-1997). The
attention headline values are already in `configs/us_headline.yaml` / `europe_headline.yaml`
(the US search, run on the laptop). Five more searches run on the machine before the runs
that need them: PCA + LongConv, PCA + OU thresholds, attention with raw input, attention at
lag 1, PCA + LongConv at lag 1 (`searches:` in the matrix; each uses 8-12 job slots for
roughly 45 minutes). The runs that do not wait on a search (about 140, the long US
attention grid among them) start at once. `runs/_matrix/thesis/searches.json` lists what
each search selected.

Size: about 150 laptop process-hours by the matrix's own rough cost model (US attention
K=30 about an hour per job at 2 threads; Europe about half; K=100 about twice). Memory:
about 5.5 GB per US attention job, 3 GB per Europe job (estimates with margin; the US
validation runner peaked at 4.4 GB). Machine: **m7i.24xlarge** (96 vCPU, 384 GiB) runs 46
jobs x 2 threads without hitting the memory budget, so expect roughly 3-5 hours. A
c7i.24xlarge (192 GiB) also works; the budget then keeps about 28 US jobs in flight.
Storage: **60 GiB** gp3, encrypted (the two PCA stage ones are about 12 GB, the 239 run
directories about 3 GB, the environment about 3 GB).
Because a reclaimed spot machine loses everything, prefer **on-demand** for this run, or
copy `runs/` home every hour or two (the ledger lets a new machine skip what came back).

On the laptop (PowerShell), from the branch to run, committed and pushed:

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-europe\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --dry-run | Select-Object -First 3    # 246 jobs: 2 PCA builds, 5 searches, 239 runs
& $PY scripts\make_bundle.py --out $env:TEMP\afe_bundle             # ~0.3 GB: afe_data.tar, SHA256SUMS, COMMIT
$IP = "1.2.3.4"
scp $env:TEMP\afe_bundle\afe_data.tar $env:TEMP\afe_bundle\SHA256SUMS $env:TEMP\afe_bundle\COMMIT "ubuntu@${IP}:~"
ssh "ubuntu@$IP"
```

The code is cloned on the machine from the public fork; only the licensed data is copied.
(Without GitHub access: `make_bundle.py --git-bundle`, copy `afe.bundle` too, and clone
from `~/afe.bundle` instead.)

On the machine:

```bash
read BRANCH COMMIT < ~/COMMIT
git clone --depth 1 -b $BRANCH https://github.com/KevinPesentii/dlsa-master-thesis.git ~/dlsa
[ "$(git -C ~/dlsa rev-parse HEAD)" = "$COMMIT" ] && echo "commit OK" || echo "COMMIT DIFFERS: stop"
cd ~/dlsa/attention-factors-europe
tar -xf ~/afe_data.tar && sha256sum -c ~/SHA256SUMS     # every line "OK"
bash scripts/cloud_setup.sh                              # ends with "afe ok, torch 2.14.0+cpu"
PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --smoke --jobs 16              # builds both PCA stage ones (~20 min), each search
                                                         # on 2 points, every spec once at 1 epoch; "0 failed"
tmux new -s afe
$PY scripts/run_matrix.py --jobs 46 --threads 2 2>&1 | tee runs/matrix_console.log
```

Progress: `tail -f runs/matrix_console.log`, `htop`, one log per job in
`runs/_matrix/thesis/logs/`. Restarting the same command skips finished jobs; add
`--retry-failed` to rerun failures (their logs say why). `--groups headline` (or ablation,
robustness, extension) runs a subset. At the end it prints a table by spec and writes
`runs/_matrix/thesis/summary.csv` (one row per run) and `summary_by_spec.csv` (mean and sd
over seeds).

Bring everything home (run directories hold the daily series, weights and yearly models;
several GB) and terminate the machine:

```bash
tar -czf ~/runs_thesis.tgz -C ~/dlsa/attention-factors-europe runs
```
```powershell
scp "ubuntu@${IP}:~/runs_thesis.tgz" $env:TEMP\
tar -xzf $env:TEMP\runs_thesis.tgz -C C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-europe\attention-factors-europe
```

## 8. The Europe-validated matrix (2026-10-12)

`configs/thesis_matrix_europe.yaml` reruns the 121 Europe runs of section 7 with
hyperparameters validated on EUROPEAN data. Its six searches are the US ones
(`configs/us_search*.yaml`) with only the data changed (`configs/europe_search_*.yaml`):
every candidate is fitted on 1993-1995 and scored by its net Sharpe on 1996-1997, the same
Sobol points in the same order, and each search carries its US winner into the finalists.
The runs wait for their search; `runs/_matrix/thesis_eu/searches.json` lists the winners.
Spec names are section 7's, so the Europe rows with the US values (`runs/_matrix/thesis`)
stay the comparison.

Size: in the section 7 run the Europe jobs took 4,242 process-minutes, the longest 92
(attention K = 100); the six searches together fit in the 46 slots and take roughly 15-40
minutes. Expect about 2-2.5 hours on 46 slots, more if a winner trains slower (e.g. batch
63). Memory is about 3 GB per job, so a **c7i.24xlarge** (192 GiB) is enough; the
m7i.24xlarge works as before. Storage: **40 GiB** (the Europe PCA stage one is 5.7 GB).

Everything else is section 7 with three changes: the bundle carries only the European
tables (`--markets europe`, about 0.15 GB, no CRSP data), every `run_matrix.py` command
names the matrix, and the results come home under their own name.

```powershell
& $PY scripts\run_matrix.py --matrix configs\thesis_matrix_europe.yaml --dry-run | Select-Object -First 1   # 128 jobs: 1 PCA build, 6 searches, 121 runs
& $PY scripts\make_bundle.py --markets europe --out $env:TEMP\afe_bundle_eu
scp $env:TEMP\afe_bundle_eu\afe_data.tar $env:TEMP\afe_bundle_eu\SHA256SUMS $env:TEMP\afe_bundle_eu\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7:

```bash
$PY scripts/run_matrix.py --matrix configs/thesis_matrix_europe.yaml --smoke --jobs 16   # PCA stage one (~5 min), "0 failed"
tmux new -s afe
$PY scripts/run_matrix.py --matrix configs/thesis_matrix_europe.yaml --jobs 46 --threads 2 2>&1 | tee runs/matrix_eu_console.log
tar -czf ~/runs_thesis_eu.tgz -C ~/dlsa/attention-factors-europe runs
```

At home, unpack `runs_thesis_eu.tgz` as in section 7: the run directories have new
timestamped names and the ledger is `runs/_matrix/thesis_eu`, so nothing of the first
matrix is overwritten.

## 9. The paper-gap matrix (2026-10-16)

`configs/gap_matrix.yaml` tests the explanations of the gap to the paper in
`Thesis/diagnostics/2026-10-16_paper_gap`. Each row is the US headline (sobol-036) with one
change:
- the 800 largest listings instead of 500 (`configs/us_data_top800.yaml`, built on the laptop
  into `data/us/top800`);
- λ_ridge 1e-3;
- no score temperature;
- a paper-literal setting.

The headline itself runs too, as the paired baseline. Every row runs at K = 8 / 30 / 100 and
seeds 0-2 with the yearly models saved: 45 runs, no prep jobs, no searches. Diagnostic rows
only: nothing is selected on them.

Size, from the section 7 run (2 threads, 46 jobs in flight): US attention jobs took about
90 / 115 / 205 minutes at K = 8 / 30 / 100.
- The 800-name jobs do about 1.6 times the work (`cost_scale` in the matrix). The longest,
  K = 100 on 800 names, needs roughly 5-6 hours and sets the wall-clock. Everything else is
  done within about 3.5 hours.
- Memory: 5.5 GB per 500-name job and 10 GB per 800-name job (`mem_gb` in the matrix; the
  full 800-name panel load peaked at 7.9 GB on the laptop), about 290 GB for all 45. Use the
  **m7i.24xlarge** (384 GiB) again: all 45 jobs fit its budget at once. On a c7i.24xlarge
  (192 GiB) the budget holds about half of them back and the run takes longer.
- Storage: 30 GiB (the bundle is about 0.4 GB, the 45 run directories about 2 GB).

```powershell
& $PY scripts\run_matrix.py --matrix configs\gap_matrix.yaml --dry-run | Select-Object -First 1   # 45 jobs
& $PY scripts\make_bundle.py --markets us us_top800 --out $env:TEMP\afe_bundle_gap
scp $env:TEMP\afe_bundle_gap\afe_data.tar $env:TEMP\afe_bundle_gap\SHA256SUMS $env:TEMP\afe_bundle_gap\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7:

```bash
$PY scripts/run_matrix.py --matrix configs/gap_matrix.yaml --smoke --jobs 8   # 5 rows once, 1 epoch, 1998: "0 failed"
tmux new -s afe
$PY scripts/run_matrix.py --matrix configs/gap_matrix.yaml --jobs 46 --threads 2 2>&1 | tee runs/matrix_gap_console.log
tar -czf ~/runs_gap.tgz -C ~/dlsa/attention-factors-europe runs
```

At home, unpack `runs_gap.tgz` as in section 7. The results are under `runs/_matrix/gap`
(ledger, `summary.csv`, `summary_by_spec.csv`), and the run directories have new
timestamped names, so nothing earlier is overwritten.

## 10. The second paper-gap matrix (2026-10-19)

`configs/gap2_matrix.yaml` asks why the 800 largest listings helped in the run of section 9
(`runs/_matrix/gap`: K = 30 net Sharpe 1.50 -> 1.84, no gain at K = 8). The 800 names are our 500
plus 300 smaller firms, so that run could not tell breadth (more names per factor) from size (the
smaller firms' returns). Four rows, each at K = 8 / 30 / 100 and seeds 0-2 with the yearly models
saved: 36 runs, no prep jobs, no searches. Diagnostic rows only: nothing is selected on them.
- `us_headline` and `us_top800`: the rows of section 9 again, as baselines from the same machine;
- `us_rank301_800`: the headline on the 500 listings ranked 301-800
  (`configs/us_data_rank301_800.yaml`, built on the laptop into `data/us/rank301_800`; 2021 caps
  $9.5-42bn, against $18.5bn and up for the headline; ranks 301-500 are in both). The headline's
  breadth with the 800-name build's smaller firms;
- `us_top800_paper_literal`: section 9's paper-literal setting on the 800 names. That setting had
  the paper's σ and cost drag but lost gross Sharpe; the 800 names gained gross Sharpe.

Machine: **m7i.8xlarge** on-demand (32 vCPU, 128 GiB), as for the run of 2026-10-18, with
`--jobs 16 --threads 2`.
- Durations on that machine (2026-10-18 ledger): 500-name jobs about 49 / 61 / 115 minutes at
  K = 8 / 30 / 100, 800-name jobs about 57 / 74 / 206.
- Memory: half the jobs here have 800 names (10 GB each against 5.5), so the budget (85% of RAM,
  about 105 GB) keeps 11-14 jobs in flight rather than 16.
- A simulation of the scheduler with those durations gives about 56 process-hours and **about
  5 hours** wall-clock, roughly $9 at the Stockholm on-demand price ($1.71/h). The six 800-name
  K = 100 jobs (about 3.5 hours each) start first and set the floor.
- Storage: 30 GiB (bundle about 0.5 GB, the 36 run directories about 2 GB).

On the laptop:

```powershell
& $PY scripts\run_matrix.py --matrix configs\gap2_matrix.yaml --dry-run | Select-Object -First 1   # 36 jobs
& $PY scripts\make_bundle.py --markets us us_top800 us_rank301_800 --out $env:TEMP\afe_bundle_gap2
scp $env:TEMP\afe_bundle_gap2\afe_data.tar $env:TEMP\afe_bundle_gap2\SHA256SUMS $env:TEMP\afe_bundle_gap2\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7:

```bash
$PY scripts/run_matrix.py --matrix configs/gap2_matrix.yaml --smoke --jobs 8   # 4 rows once, 1 epoch, 1998: "0 failed"
tmux new -s afe
$PY scripts/run_matrix.py --matrix configs/gap2_matrix.yaml --jobs 16 --threads 2 2>&1 | tee runs/matrix_gap2_console.log; tar -czf ~/runs_gap2.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

The last line archives `runs/` and stops the machine when the matrix ends, so an unattended run
costs only its own hours (a stopped instance is billed for its volume only, a few cents a day). To
collect: EC2 -> Instance state -> **Start** (it gets a new public IP), then in PowerShell

```powershell
scp "ubuntu@${IP}:~/runs_gap2.tgz" $env:TEMP\
tar -xzf $env:TEMP\runs_gap2.tgz -C C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-europe\attention-factors-europe
```

and **Terminate** the instance (check that EC2 -> Volumes is empty). The results are under
`runs/_matrix/gap2` (ledger, `summary.csv`, `summary_by_spec.csv`); the run directories have new
timestamped names, so nothing earlier is overwritten. The leg replay of the saved seed-0 models
runs on the laptop afterwards (`replay_legs.py ... --matrix gap2 --spec <row>` in the diagnostics
folder; it loads one year of the panel at a time, so 800 names fit in memory).

## 11. The fixed-window experiment (2026-11-01)

`configs/exp_fixedwin_matrix.yaml` asks whether the policy should see the past of the residual
portfolio it actually trades. The headline (`policy.residual_window: rolling`) hedges each day of
the 30-day window with that day's factor weights and loadings; `us_fixedwin`
(`configs/us_headline_fixedwin.yaml`) re-hedges the whole window with the trade date's
(`src/afe/model/attention_pipeline.py`, `fixed_residual_windows`). Two rows, the US headline and the
headline with only that change, each at K = 8 / 30 / 100 and seeds 0-1: 12 runs, no prep jobs, no
searches. Outside the thesis rows: nothing is selected on them.

Machine: **m7i.8xlarge** on-demand (32 vCPU, 128 GiB), as in section 10, with `--jobs 12 --threads 2`:
every job starts at once.
- Durations on that machine (2026-10-18 ledger): headline jobs about 49 / 61 / 115 minutes at
  K = 8 / 30 / 100. The fixed window adds
  no measurable time: on the laptop (1998, K = 30, the two side by side at 3 threads) one refit took
  215 s against 213 s for rolling. Not measured at K = 8 / 100; the extra work is K x 30 factor returns
  per date.
- Memory: 5.5 GB per job, 66 GB for all 12, inside the budget (85% of RAM).
- Wall-clock is set by the four K = 100 jobs: about 2 hours, so roughly 2.5 hours with setup and
  about $4 at the Stockholm on-demand price ($1.71/h).
- Storage: 30 GiB (bundle about 0.3 GB, the 12 run directories well under 1 GB).

**Faster: one job per year (`--split-years`).** Every run is 24 independent annual refits done one
after the other, which is what makes a K = 100 job take 2 hours. With `--split-years` each year is
its own job (288 in all, about 5 minutes each at K = 100 on that machine), and a merge job per run
(`scripts/merge_year_runs.py`, seconds) puts the years back together under the run's id, with the
turnover at each year seam charged from the previous year's book. The summary is as before.
- The numbers are NOT those of a sequential run: `run_attention_us.py` seeds once per process, so
  every year starts from the same draw. Both rows run split, so the paired comparison holds; do not
  set split rows beside the sequential ones of `runs/_matrix/gap` / `gap2`.
- Work: about 900 process-minutes of training (the sequential durations above, 2 x 2 x (49 + 61 +
  115)) plus 288 panel loads of about 20 s.
- Memory: a year job peaked at 2.0 GB (2.4 GB private) on the laptop (K = 100, 2021); the scheduler
  counts 3 GB.
- **m7i.24xlarge** on-demand (96 vCPU, 384 GiB, $5.14/h), `--jobs 48 --threads 2`: an estimated
  25-40 minutes for the matrix (the range allows for a crowded machine running each job slower, as
  the 46-job run of section 7 did), well under an hour with setup, about $5. Needs an on-demand quota
  of 96 vCPUs (Service Quotas -> "Running On-Demand Standard instances").
- With the 32-vCPU quota: the **m7i.8xlarge** with `--split-years --jobs 16 --threads 2`, an estimated
  1-1.25 hours instead of about 2.

On the laptop, from the branch, committed and pushed:

```powershell
& $PY scripts\run_matrix.py --matrix configs\exp_fixedwin_matrix.yaml --dry-run | Select-Object -First 1   # 12 jobs
& $PY scripts\make_bundle.py --markets us --out $env:TEMP\afe_bundle_fixedwin
scp $env:TEMP\afe_bundle_fixedwin\afe_data.tar $env:TEMP\afe_bundle_fixedwin\SHA256SUMS $env:TEMP\afe_bundle_fixedwin\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7:

```bash
$PY scripts/run_matrix.py --matrix configs/exp_fixedwin_matrix.yaml --smoke --jobs 2   # 2 rows once, 1 epoch, 1998: "0 failed"
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/exp_fixedwin_matrix.yaml --jobs 12 --threads 2 2>&1 | tee runs/matrix_fixedwin_console.log; tar -czf ~/runs_fixedwin.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

Split into years instead (m7i.24xlarge; on the m7i.8xlarge `--jobs 16`):

```bash
$PY scripts/run_matrix.py --matrix configs/exp_fixedwin_matrix.yaml --smoke --split-years --jobs 4   # 1998 + 1999 per row, merged: "0 failed"
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/exp_fixedwin_matrix.yaml --split-years --jobs 48 --threads 2 2>&1 | tee runs/matrix_fixedwin_console.log; tar -czf ~/runs_fixedwin.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

Run one or the other into a matrix directory, never both: a restart counts a run as done when its
id has a finished entry in the ledger, whichever way it ran. The last line archives `runs/` and
stops the machine when the matrix ends. To collect: EC2 ->
Instance state -> **Start** (new public IP), then in PowerShell

```powershell
scp "ubuntu@${IP}:~/runs_fixedwin.tgz" $env:TEMP\
tar -xzf $env:TEMP\runs_fixedwin.tgz -C C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-europe\attention-factors-europe
```

and **Terminate** the instance (check that EC2 -> Volumes is empty). The results are under
`runs/_matrix/exp_fixedwin` (ledger, `summary.csv`, `summary_by_spec.csv`); compare `us_fixedwin`
with `us_headline` seed by seed.

## 12. The fixed-window experiment, full sequential run (2026-11-01)

`configs/exp_fixedwin_full_matrix.yaml` repeats the thesis headline row as it ran (`us_attention` of
`configs/thesis_matrix.yaml`: K = 1 / 3 / 5 / 8 / 15 / 30 / 100, seeds 0-4, every year in one process,
yearly models saved; net Sharpe 1.594 at K = 30 in `runs/_matrix/thesis`) twice:
- `us_attention`: the rolling window with the headline values (sobol-036), unchanged. It is there as
  a baseline from the same machine: the same config gave K = 30 net 1.59 on the m7i.24xlarge of
  2026-10-10 and 1.50 on the m7i.8xlarge of 2026-10-18, half the effect being tested;
- `us_attention_fixedwin`: `policy.residual_window: fixed` with its own validated values. Like the
  raw-input and lag-1 rows of the thesis, it gets the headline's search with only that change held
  fixed: `configs/us_search_fixedwin.yaml` (= `configs/us_search.yaml` plus `fixed:
  policy.residual_window: fixed`; 128 Sobol points, fit 1990-1995, net Sharpe on 1996-1997, best mean
  of the top 5 over seeds 0-2). The search runs on the machine first (12 workers); the fixed row
  waits for it and runs with its winner (`hyper: us_fixedwin`); the baseline starts at once.

71 jobs: 1 search and 70 runs. Diagnostic rows, outside the thesis: nothing is selected on the
out-of-sample years. `--groups fixedwin` runs the search and the fixed row only (35 runs, compared
with `runs/_matrix/thesis` across machines).

Size, from the ledgers of the thesis run (m7i.24xlarge, 46 jobs: US attention K = 1-100 about 85-208
minutes, the US attention searches about 40 minutes) and of 2026-10-18 (m7i.8xlarge, 16 jobs: K = 8 /
30 / 100 about 49 / 61 / 115). A simulation of the scheduler with those durations:
- **m7i.8xlarge** on-demand (32 vCPU, 128 GiB), `--jobs 16 --threads 2`: about **5.5 hours**, about
  $10. The search holds 12 of the 16 slots for its first hour, then the 66 remaining runs share them.
- **m7i.24xlarge** on-demand (96 vCPU, 384 GiB), `--jobs 46 --threads 2`, the type of the thesis run:
  about **4.2 hours**, about $23; needs an on-demand quota of 96 vCPUs.
- Memory: the search 30 GB (12 x 2.5), runs 5.5 GB each; inside the budget on both.
- Storage: 30 GiB (the 70 run directories with their yearly models about 2-3 GB).

On the laptop, from the branch, committed and pushed:

```powershell
& $PY scripts\run_matrix.py --matrix configs\exp_fixedwin_full_matrix.yaml --dry-run | Select-Object -First 1   # 71 jobs
& $PY scripts\make_bundle.py --markets us --out $env:TEMP\afe_bundle_fixedwin_full
scp $env:TEMP\afe_bundle_fixedwin_full\afe_data.tar $env:TEMP\afe_bundle_fixedwin_full\SHA256SUMS $env:TEMP\afe_bundle_fixedwin_full\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7:

```bash
~/afe-venv/bin/python scripts/run_matrix.py --matrix configs/exp_fixedwin_full_matrix.yaml --smoke --jobs 4   # search on 2 points, each row once: "0 failed"
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/exp_fixedwin_full_matrix.yaml --jobs 16 --threads 2 2>&1 | tee runs/matrix_fixedwin_full_console.log; tar -czf ~/runs_fixedwin_full.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

(`--jobs 46` on the m7i.24xlarge.) Collect as in section 11 (`runs_fixedwin_full.tgz`). The results are
under `runs/_matrix/exp_fixedwin_full` (ledger, `summary.csv`, `summary_by_spec.csv`, `searches.json`
with the fixed row's selected values, `searches/us_fixedwin/` with every trial); compare
`us_attention_fixedwin` with `us_attention` seed by seed.

## 13. Seed ensemble against config ensemble, K = 30 (2026-11-02)

One book holding the mean of the five seeds' weights beat every single seed out of sample
(`runs/_matrix/exp_fixedwin_full/seed_ensemble.py`: K = 30 net 1.58 -> 1.97 rolling, 1.67 -> 2.06 fixed).
Before that idea goes anywhere, the validation window has to choose it: does the protocol prefer the
search winner on five seeds, or the search's top five configurations side by side?

1. `scripts/ensemble_validation.py` on the first training window (fit 1990-1995, booked on 1996-1997),
   once per residual window (`configs/us_ensemble_val.yaml`, `configs/us_ensemble_val_fixedwin.yaml`):
   the five best finalists of that window's search x seeds 0-4 = 25 search trials each, whose
   validation books are averaged both ways. The rule with the higher validation net Sharpe wins
   (`metrics.json` -> `choice`); `books.csv` has every book.
2. `configs/exp_ensemble_k30_matrix.yaml`: the out-of-sample runs either answer needs, the four other
   candidates of each window at K = 30, seeds 0-4, 1998-2021 (40 runs). The winner's runs are in
   `runs/_matrix/exp_fixedwin_full`; the books are put together at home.

Size, from the K = 30 runs of the two last matrices (63 minutes each on the m7i.8xlarge at 16 jobs,
119 on the m7i.24xlarge at 46) and one search trial about 1.5 minutes:
- **m7i.8xlarge** on-demand, `--jobs 16`: validation about 10 minutes, then the 40 runs in three
  waves, about **3.4 hours** in all, about $6.
- **m7i.24xlarge** on-demand, `--jobs 25` for the validation and `--jobs 40` for the runs: one wave
  that runs slower per job, about **2.2 hours**, about $12.
- Memory: 2.5 GB per validation worker, 5.5 GB per run. Storage: 30 GiB is plenty.

On the laptop, from the branch, committed and pushed:

```powershell
& $PY scripts\run_matrix.py --matrix configs\exp_ensemble_k30_matrix.yaml --dry-run | Select-Object -First 1   # 40 jobs
& $PY scripts\make_bundle.py --markets us --out $env:TEMP\afe_bundle_ensemble
scp $env:TEMP\afe_bundle_ensemble\afe_data.tar $env:TEMP\afe_bundle_ensemble\SHA256SUMS $env:TEMP\afe_bundle_ensemble\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7, a smoke test
(2 candidates x 2 seeds at 1 epoch, then each matrix row once):

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/ensemble_validation.py --config configs/us_ensemble_val.yaml --smoke --jobs 4 --run-dir runs/_smoke/ensval   # ends "-> seeds" or "-> configs"
$PY scripts/run_matrix.py --matrix configs/exp_ensemble_k30_matrix.yaml --smoke --jobs 8   # "0 failed"
```

Then the run in tmux, one line (m7i.8xlarge; on the m7i.24xlarge `--jobs 25` and `--jobs 40`):

```bash
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
for w in us_ensemble_val us_ensemble_val_fixedwin; do $PY scripts/ensemble_validation.py --config configs/$w.yaml --jobs 16 --threads 2 --run-dir runs/_ensval/$w; done 2>&1 | tee runs/ensval_console.log; $PY scripts/run_matrix.py --matrix configs/exp_ensemble_k30_matrix.yaml --jobs 16 --threads 2 2>&1 | tee runs/matrix_ensemble_console.log; tar -czf ~/runs_ensemble.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

Progress from the laptop: `ssh "ubuntu@$IP" "tail -n 3 ~/dlsa/attention-factors-europe/runs/ensval_console.log ~/dlsa/attention-factors-europe/runs/matrix_ensemble_console.log"`.
The validation answer is the last line of `ensval_console.log` for each window, minutes after the
start. Collect as in section 11 (`runs_ensemble.tgz`); the results land in `runs/_ensval/<config>/`
and `runs/_matrix/exp_ensemble_k30`.

## 14. The headline without depositary receipts, K = 30 (2026-11-04)

Taking receipts out of the saved K = 30 books lowered net Sharpe by about 0.55, all of it before 2010, and left
one US run where Europe on the US values stands (`runs/_matrix/exp_ensemble_k30/traded/rebook_no_receipts.py`).
Nothing was retrained there: the models still saw receipts. `configs/exp_no_receipts_matrix.yaml` retrains the
headline, sobol-036 at K = 30 and seeds 0-4, on three universes (15 runs):
- `us_headline`: the baseline on this machine, as in the gap matrices;
- `us_drop_receipts`: the same members without their receipts, slots left empty. Only the receipts change, so
  this is the row to read against `us_headline` and against the re-booked books;
- `us_no_receipts`: the 500 largest listings that are not receipts. Slots refilled with smaller names, so it
  moves for two reasons, and the 800-name row of section 9 says the smaller names matter.

Size, from the K = 30 runs of sections 12 and 13 (63 minutes each at 16 jobs): **m7i.8xlarge** on-demand,
`--jobs 16`, about **1.1 hours**, about $2. Memory 5.5 GB per run, storage 30 GiB.

On the laptop, from the branch, committed and pushed; the two builds are about 15 minutes each and need no WRDS:

```powershell
& $PY scripts\build_us_dataset.py --config configs\us_data_no_receipts.yaml
& $PY scripts\build_us_dataset.py --config configs\us_data_drop_receipts.yaml
& $PY scripts\run_matrix.py --matrix configs\exp_no_receipts_matrix.yaml --dry-run | Select-Object -First 1   # 15 jobs
& $PY scripts\make_bundle.py --markets us us_no_receipts us_drop_receipts --out $env:TEMP\afe_bundle_receipts
scp $env:TEMP\afe_bundle_receipts\afe_data.tar $env:TEMP\afe_bundle_receipts\SHA256SUMS $env:TEMP\afe_bundle_receipts\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/exp_no_receipts_matrix.yaml --smoke --jobs 3   # "0 failed"
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/exp_no_receipts_matrix.yaml --jobs 16 --threads 2 2>&1 | tee runs/matrix_no_receipts_console.log
```

Collect as in section 11; the results land in `runs/_matrix/exp_no_receipts`.

## 15. Model v2, the whole attention thesis matrix (2026-11-06)

`configs/thesis_v2_matrix.yaml`: model v2 (`configs/us_headline_v2.yaml`, CLAUDE.md) on every attention row of
the two thesis matrices but the raw-input ones, with the same spec names, plus a ladder of K = 30 rows on the
old values that takes the old headline to v2 one change at a time. Four searches run first (`us_v2`,
`us_v2_lag1`, `eu_v2`, `eu_v2_lag1`); each row but the ladder trades with a winner. 214 runs + 4 searches:

| group | rows | runs |
|---|---|---|
| headline | `us_attention`, `eu_attention`, `eu_attention_usvalues`: K 1-100, seeds 0-4 | 105 |
| ablation | six characteristic groups x two markets, K = 30, seeds 0-2 | 36 |
| robustness | lag 1 x two, unfilled, europe12, US top 200, no receipts, K = 30, seeds 0-2 | 18 |
| extension | 2022-2025 x two, K = 30, seeds 0-4 | 10 |
| ladder | four US steps, five Europe steps, K = 30, seeds 0-4 | 45 |

The PCA rows use no characteristics, so `runs/_matrix/thesis` and `thesis_eu` keep their numbers (with the fixed
window: section 16).

Size: about 167 laptop process-hours by the matrix's cost model; the thesis matrix was about 150 and took 5.2
hours on the m7i.24xlarge at 46 jobs. Expect about **6 hours**, about **$35** on-demand, spot not advised: 6
hours is long to lose. Memory: 5.5 GB per US run, 3 GB per Europe run, 2-2.5 GB per search worker. Storage:
**40 GiB** gp3, encrypted. Results about 3.5 GB, every run keeping its weights (15 MB a US run, 6 MB a Europe run);
`evaluation/diagnostics.py` says what else a run keeps (6 MB at K = 30, more with K, less for Europe's names).

On the laptop, from the branch, committed and pushed. The stage 2c tables take about 5 minutes and need no WRDS:

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-model-v2\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
foreach ($c in "us_data", "us_data_no_receipts", "europe17_data", "europe12_data") { & $PY scripts\build_asof_tables.py --config configs\$c.yaml }
& $PY scripts\run_matrix.py --matrix configs\thesis_v2_matrix.yaml --dry-run | Select-Object -First 1   # 218 jobs
& $PY scripts\make_bundle.py --markets us europe us_no_receipts us_no_receipts_asof --out $env:TEMP\afe_bundle_v2
scp $env:TEMP\afe_bundle_v2\afe_data.tar $env:TEMP\afe_bundle_v2\SHA256SUMS $env:TEMP\afe_bundle_v2\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7, a smoke test (each search on
2 points at 1 epoch, then every spec once):

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/thesis_v2_matrix.yaml --smoke --jobs 16   # "0 failed"
```

Then the run in tmux, one line, which also packs the results and stops the machine:

```bash
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/thesis_v2_matrix.yaml --jobs 46 --threads 2 2>&1 | tee runs/matrix_v2_console.log; tar -czf ~/runs_v2.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

Progress from the laptop: `ssh "ubuntu@$IP" "tail -n 3 ~/dlsa/attention-factors-europe/runs/matrix_v2_console.log"`.
Look once after the first hour: the four winners are in `runs/_matrix/thesis_v2/searches/*/metrics.json`, and a net
Sharpe above 10 on validation means something broke. A restart of the same command skips what finished.

Collect as in section 11 (`runs_v2.tgz`, then terminate the machine); the results land in
`runs/_matrix/thesis_v2`. `summary_by_spec.csv` has every row; the ladder is the group `ladder`, read top to
bottom, and its last US step against `us_attention` is what the new search did. Run directories on the machine
hold machine paths in the ledger: map them by basename, as before. Full factor weights on any date of a run:
`python scripts/factor_replay.py runs/<run> --dates 2008-10-01`.

## 16. The PCA rows under model v2 (2026-11-06)

`configs/thesis_v2_pca_matrix.yaml`: every PCA row of the two thesis matrices with the fixed residual window and
cumulative input, so that attention and its benchmarks trade on one set of mechanics (the file's header says why
the other two changes of model v2 do not reach PCA). Same spec names, six new searches, a ladder. 167 runs + 6
searches + 2 stage-one builds, 175 jobs:

| group | rows | runs |
|---|---|---|
| headline | `us_pca_longconv`, `eu_pca_longconv`, `eu_pca_longconv_usvalues`: K 1-100, seeds 0-4 | 120 |
| headline | `us_pca_ou`, `eu_pca_ou`: K 1-100, one deterministic run | 16 |
| robustness | lag 1 x two, K = 30, seeds 0-2 | 6 |
| ladder | two US steps, three Europe steps, K = 30, seeds 0-4 | 25 |

Size: 41 laptop process-hours by the matrix's cost model, against 167 for the v2 matrix, which took 5.6 hours on the
m7i.24xlarge at 46 jobs. Expect **2 to 3 hours**, about **$15** on-demand. The stage ones rebuild on the machine:
6 GB each, 10 and 4 GB of memory. Memory: 3 GB per US run, 2 GB per Europe run. Storage: **40 GiB** gp3, encrypted.
Results about 2 GB. No data of its own: the bundle of section 15 is enough, only `COMMIT` changes.

On the laptop, from the branch, committed and pushed:

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-model-v2\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\thesis_v2_pca_matrix.yaml --dry-run | Select-Object -First 1   # 175 jobs
& $PY scripts\make_bundle.py --markets us europe --out $env:TEMP\afe_bundle_v2_pca
scp $env:TEMP\afe_bundle_v2_pca\afe_data.tar $env:TEMP\afe_bundle_v2_pca\SHA256SUMS $env:TEMP\afe_bundle_v2_pca\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7, a smoke test (each search on
2 points at 1 epoch, then every spec once):

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/thesis_v2_pca_matrix.yaml --smoke --jobs 16   # "0 failed"
```

Then the run in tmux, one line, which also packs the results and stops the machine:

```bash
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/thesis_v2_pca_matrix.yaml --jobs 46 --threads 2 2>&1 | tee runs/matrix_v2_pca_console.log; tar -czf ~/runs_v2_pca.tgz -C ~/dlsa/attention-factors-europe runs; sudo shutdown -h now
```

Look once after the first hour: the six winners are in `runs/_matrix/thesis_v2_pca/searches/*/metrics.json`. Collect
as in section 11 (`runs_v2_pca.tgz`, then terminate the machine). The ladder is the group `ladder`, read top to
bottom: step 0 against the October rows is the machine noise, step 1 is what the fixed window did, and the last
step against the headline row is what the new search did. Read it before calling the rows like for like: B_t is fitted
on a span containing the window, so PCA's fixed window is not the same experiment as attention's
(docs/pca_longconv_benchmark.md).

## 17. The Table 4 search, searches only (2026-11-08)

`configs/us_search_t4.yaml` and `configs/europe_search_t4.yaml`: the v2 searches (section 15) with every tuning
parameter of the paper's Table 4 searched as well, instead of held at the paper's values. Same window (fit
1990-1995 US, 1993-1995 Europe, net Sharpe on 1996-1997), model v2 held, nothing out of sample. 15 dimensions:

| setting | range | paper |
|---|---|---|
| hidden dim d (`policy.hidden`) | 16, 32, 64 | 32 |
| dropout | 0, 0.1, 0.2, 0.3 | 0.1 |
| attention dim d_x (`model.embedding_dim`) | 16, 32, 64 | 32 |
| epochs | 10, 20, 30, 45, 60 | 30 |
| LongConv layers | 1, 2 | 1 |
| lambda_VAR | 0.1-300, log | 100 |
| learning rate | 0.0003-0.03, log | 0.003 |
| weight decay (LongConv) | 0.005-0.5, log | 0.05 |
| LongConv init | geometric decay, random | geometric decay |
| lambda_squash | 0.0001-0.01, log | 0.001 |
| input scale, score temperature, ridge, batch days, window_vol | as in section 15 | not in the paper |

512 Sobol points on seed 0, then the best 10, the paper's Table 4 (`base`) and the v2 winners (`us_v2_headline`,
`eu_v2_headline`, named finalists) on seeds 0-2; each Europe search also carries its US winner. Every winner lands
in `runs/_matrix/search_t4/searches/<name>/selected.yaml` and `searches.json`. No run trades with them: that is a
later matrix, after a decision.

Two matrices, one out dir:

- `configs/search_t4_k30_matrix.yaml`: K = 30, US then Europe, 46 workers each.
- `configs/search_t4_allk_matrix.yaml`: one search per K of Table 2 (1, 3, 5, 8, 15, 30, 100) and market, two at a
  time with 23 workers each. Same name and the same two K = 30 searches as the K = 30 matrix, so it can run after
  it and skip them.

Size, m7i.24xlarge on-demand ($5.14/h) at 46 workers: K = 30 only about **7.6 hours** (US 6.4, then Europe 1.2;
1 in 10 draws of the finalists about 9), about **$40**; every K about **47 hours**, about **$240**, or about 40 more
hours after a K = 30 run. The searches of different K are independent: on several machines the wall-clock falls,
the cost does not. These are estimates: laptop timings of each setting on the US first window
(`policy.layers`, hidden, attention dim, K; 2026-11-08), scaled by the 195 s (US) and 38 s (Europe) a v2 trial took on
this machine (section 15); the deeper stack may lose more than that to a fully loaded machine, so allow a third
more.

The cost is the LongConv layers: a deeper stack runs every one of the 30 window positions through each layer but
the last, where one layer reads only the last one, so a 2-layer epoch costs 8.5x a one-layer one at hidden 32 and
16x at hidden 64. The mean US trial is about 25 minutes (v2: 3), the longest (2 layers, hidden 64, 60 epochs) about
3 hours; trials start longest first, so those do not end a search. Three layers (not searched: the paper's value
and double, as for d and d_x) would cost about 65% more; with one layer only the search would take 1.2 hours.

Memory: 2.5 GB per worker plus up to 4.4 GB for a deeper stack (above that it recomputes its pieces in backward);
the matrix budgets 6.5 GB per US worker and 3 GB per Europe worker.
Storage: **30 GiB** gp3, encrypted. Results are small (trials.jsonl, under 50 MB).

On the laptop, from the branch, committed and pushed (the data is the bundle of section 16, only `COMMIT` changes):

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-table4\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\search_t4_k30_matrix.yaml --dry-run    # 2 jobs (allk: 14)
& $PY scripts\make_bundle.py --markets us europe --out $env:TEMP\afe_bundle_t4
scp $env:TEMP\afe_bundle_t4\afe_data.tar $env:TEMP\afe_bundle_t4\SHA256SUMS $env:TEMP\afe_bundle_t4\COMMIT "ubuntu@${IP}:~"
```

On the machine, after the clone, `sha256sum -c` and `cloud_setup.sh` of section 7, a smoke test (each search on
2 points, the base and the named finalists, 1 epoch):

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/search_t4_k30_matrix.yaml --smoke --jobs 8   # "0 failed"
```

Then the run in tmux (`search_t4_allk_matrix.yaml` for every K), which also packs the results and stops the machine:

```bash
tmux new -s afe
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python   # again inside tmux: PY does not carry over
$PY scripts/run_matrix.py --matrix configs/search_t4_k30_matrix.yaml --jobs 46 --threads 2 2>&1 | tee runs/matrix_t4_console.log; tar -czf ~/runs_t4.tgz -C ~/dlsa/attention-factors-europe runs/_matrix/search_t4; sudo shutdown -h now
```

On Spot, use section 18 instead of the tmux line: a one-time Spot machine loses the search with its disk.
The other K on GPUs: section 19.

Progress from the laptop: `ssh "ubuntu@$IP" "tail -n 2 ~/dlsa/attention-factors-europe/runs/_matrix/search_t4/logs/search_us_t4_K30.log"`
(one line per finished trial, `[search i/513]`). A restart of the same command resumes every search from its
trials.jsonl. Collect as in section 11 (`runs_t4.tgz`, then terminate the machine). Read the finalists table at the
end of each search log: the paired difference of the winner against `base` (Table 4) and against the v2 winner on
the same three seeds is what searching Table 4 bought on validation.

## 18. Spot for a long matrix: persistent request, resumed at every boot (2026-11-08)

A one-time Spot instance is terminated on interruption and its disk goes with it, so a 7-hour search would start
over. A **persistent** Spot request with interruption behaviour **Stop** keeps the disk instead: AWS stops the
machine (two minutes' notice) and starts it again when capacity returns. `scripts/spot_resume.sh install` makes
the matrix part of the boot: a systemd service starts `run_matrix.py` now and at every boot until the matrix has
finished. A restarted matrix skips finished jobs and each search resumes from its `trials.jsonl`, so an
interruption costs the trials in flight (the longest go first, so early on that can be up to ~3 hours of the deep
trials) plus the time without capacity. A log line cut off by the stop is dropped and rerun (`runs.read_jsonl`).
At the end the service packs `runs/_matrix/<name>` and the console log into `~/<name>.tgz`, leaves
`~/<name>.done` and shuts the machine down; a later boot then does nothing.

Launch as in section 2 with the instance type of the matrix (m7i.24xlarge for section 17; m6i.24xlarge or
m7a.24xlarge also have the 384 GiB its memory budget assumes), and under Advanced details:

| field | value |
|---|---|
| Purchasing option | **Spot instances** -> Customize |
| Request type | **Persistent** |
| Interruption behavior | **Stop** |
| Request valid until | a few days ahead, so a forgotten request lapses |
| Maximum price | leave empty (capped at the on-demand price) |
| Shutdown behavior | Stop (the default) |

Optional: EC2 -> Elastic IPs -> Allocate, then Associate with the instance, so the address survives a stop
(about $0.005/h). Without it, read the new public IP in the console after each restart.
Price and interruption frequency: EC2 -> Spot Requests -> Pricing history, and the Spot Instance Advisor.

Send the bundle, clone, unpack and set up as in section 7, run the smoke test of the matrix, then on the machine,
instead of the tmux line:

```bash
cd ~/dlsa/attention-factors-europe
bash scripts/spot_resume.sh install configs/search_t4_k30_matrix.yaml --jobs 46 --threads 2
bash scripts/spot_resume.sh status                     # "active (running)"
tail -f runs/search_t4_console.log                     # one "=== ... start or resume" line per boot
```

When it is done the machine is stopped. To collect: EC2 -> Instance state -> Start (the service sees the `.done`
file and does nothing), then on the laptop `scp "ubuntu@${IP}:~/search_t4.tgz" $env:TEMP\` and unpack as in
section 11. Then **cancel the Spot request** (EC2 -> Spot Requests -> Actions -> Cancel request, tick "terminate
instances") and check that no volume is left (EC2 -> Volumes). A stop from inside the machine counts as your own
stop, so AWS does not restart it; the request still has to be cancelled, or a stopped instance keeps its disk
(and its cost) until it lapses.

## 19. The Table 4 search at every K, on GPUs (2026-11-09)

The all-K matrix of section 17 is about 40 more hours on the m7i.24xlarge after the K = 30 run, almost all of it
in the 2-layer LongConv trials: large dense operations, which a GPU does far faster than a CPU. So the searches
can train on GPUs: `scripts/search_validation.py --device cuda`, through `scripts/run_matrix.py --device cuda`
(searches only; runs and PCA prep stay on the CPU and a matrix with any to do refuses the flag).
`configs/search_t4_allk_gpu_matrix.yaml` is `search_t4_allk_matrix.yaml` with 8 workers a search and less host
memory a worker: same fourteen searches, same names, same out dir. Unpack the K = 30 results of section 17 into
the repo first and the two K = 30 searches are skipped: the twelve others run (US K = 100, 15, 8, 5, 3, 1, each
Europe search after its US K).

What runs on the GPU and what does not:
- Each worker loads the 1990-1997 panel on the CPU and keeps a copy on one GPU (worker i on GPU i mod the number
  of GPUs); the training steps and the validation spans run there, and the net, turnover and short series come
  back to the CPU to be scored as before. Matmuls stay float32 (TF32 off).
- The initial weights are drawn on the CPU, so they are those of the CPU trial. The dropout masks come from the
  GPU's generator and the float sums run in another order, so a GPU trial is **not** the CPU trial number for
  number. A CPU trial already moves by about 0.25 net Sharpe between the laptop and AWS (2026-11-08); what has to
  hold is the ranking. `scripts/gpu_probe.py` checks both before the run.
- A deeper LongConv runs in pieces of 8192 windows on a GPU (1024 on the CPU) and recomputes them in backward
  above 2^26 hidden values (2^27 on the CPU), since several workers share a GPU. Each process gets at most
  0.85 / (processes per GPU) of the GPU's memory (`--gpu-procs`, which run_matrix sets to `--jobs`); a trial that
  runs out of it is run again from the start with every piece recomputed (same numbers, slower) and its line in
  trials.jsonl says `"oom_retry": true`. Every GPU trial records its `device`.
- The CPU path is unchanged: a CPU smoke search gives the same trials, digit for digit, as commit 9e780db.

**Before anything else: GPU quota.** New accounts usually have none, and the request can take hours to days.
Service Quotas -> Amazon EC2 -> **All G and VT Spot Instance Requests** (for Spot) or **Running On-Demand G and VT
instances**: 48 vCPUs for a 4-GPU machine (4 for a 1-GPU one). G instances may not be offered in Stockholm: if
the launch page does not list them, use Ireland (eu-west-1) or Frankfurt (eu-central-1), and import the
`henrik-laptop` public key there (EC2 -> Key pairs -> Actions -> Import key pair).

Machine: **g6.12xlarge** (4 x NVIDIA L4 24 GB, 48 vCPU, 192 GiB) or **g5.12xlarge** (4 x A10G 24 GB, same CPU and
memory). AMI: **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)**, which has the NVIDIA driver; torch
comes from PyPI with its own CUDA libraries. Storage: the AMI's default size or at least 60 GiB gp3 (the CUDA
build of torch is about 5 GB), encrypted. Spot as in section 18 (persistent, interruption behaviour Stop).
For only a probe, a g6.xlarge (1 x L4, 4 vCPU, 16 GiB) is enough.

None of the GPU speeds have been measured yet. The probe measures them on the machine, and its numbers give the
time and the number of workers per GPU; until then, the guess of 2026-11-08 stands: a few hours on 4 GPUs.

On the laptop, from the branch, committed and pushed (same data as section 17, plus the K = 30 results):

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-table4\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\search_t4_allk_gpu_matrix.yaml --dry-run --jobs 16   # 12 jobs
& $PY scripts\make_bundle.py --markets us europe --out $env:TEMP\afe_bundle_t4gpu
scp $env:TEMP\afe_bundle_t4gpu\afe_data.tar $env:TEMP\afe_bundle_t4gpu\SHA256SUMS $env:TEMP\afe_bundle_t4gpu\COMMIT "ubuntu@${IP}:~"
scp runs\_incoming\search_t4.tgz "ubuntu@${IP}:~/search_t4_k30_cpu.tgz"
```

On the machine (clone and `sha256sum -c` as in section 7), then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
bash scripts/cloud_setup.sh --gpu                       # lists the GPUs, ends with "cuda 12... ['NVIDIA L4', ...]"
tar -xzf ~/search_t4_k30_cpu.tgz                        # runs/_matrix/search_t4: the two K = 30 searches
$PY -m pytest -q tests/test_gpu_search.py               # the CUDA tests run here: "8 passed", none skipped
$PY scripts/gpu_probe.py --search runs/_matrix/search_t4/searches/eu_t4_K30 --stage step
$PY scripts/gpu_probe.py --search runs/_matrix/search_t4/searches/us_t4_K30 --jobs 4
```

Read the probe (`runs/<stamp>_gpu_probe_*/metrics.json`):
- **step**: every line `ok` (relative differences of float32 rounding, around 1e-5). `CHECK` means the GPU
  computes something else: stop.
- **time**: seconds an epoch and peak memory of the heaviest setting with its pieces kept and recomputed. Workers
  per GPU: about 0.85 x GPU memory / (peak reserved + 0.5 GB of context), and no more than the vCPUs allow (one
  core a worker); then `--jobs` = workers per GPU x GPUs.
- **replay**: 16 trials of the K = 30 search plus its winner, on the GPU against the CPU's record. Spearman rho
  near 1 and differences of the size of the machine noise (about 0.25), not a shift of the whole ranking.

Then a smoke run of the matrix, and the run itself as in section 18, with `--device cuda`:

```bash
$PY scripts/run_matrix.py --matrix configs/search_t4_allk_gpu_matrix.yaml --smoke --jobs 4 --device cuda   # "0 failed"
bash scripts/spot_resume.sh install configs/search_t4_allk_gpu_matrix.yaml --jobs 16 --threads 1 --device cuda
bash scripts/spot_resume.sh status                      # "active (running)"
nvidia-smi                                              # every GPU busy, --jobs processes in all
```

`--jobs 16` on 4 GPUs is two searches at a time with 8 workers each, 4 processes a GPU; set it from the probe.
Progress as in section 17 (`runs/_matrix/search_t4/logs/search_us_t4_K100.log`, one line per trial). At the end
the service packs `~/search_t4.tgz` (all fourteen searches, K = 30 included) and stops the machine; collect it and
cancel the Spot request as in section 18.

## 20. A quick Table 4 search at every K, US only, and the rows that trade with it (2026-11-09)

`configs/search_t4q_us_matrix.yaml` (out dir `runs/_matrix/search_t4q`; `runs/_matrix/search_t4` and `thesis_v2`
are untouched):

- **Searches.** `configs/us_search_t4_quick.yaml` once per K (1, 3, 5, 8, 15, 30, 100): the US Table 4 search of
  section 17 with two cuts written into the config before the run. One LongConv layer (the 2-layer trials were 202
  of the 219 process-hours of the K = 30 search, and layers 1 and 2 had the same median and p90 over its 512
  points), and the first 256 points of the same Sobol draw. Finalists on seeds 0-2 as in the v2 searches: the best
  10, the paper's Table 4 (`base`) and `us_v2_headline`. The 2-layer K = 30 Table 4 winner (sobol-300) is not a
  finalist: it would likely win K = 30, its rows would run about 4x longer, and it should not run out of sample
  before the Table 4 decision.
- **Rows** (group `diagnostic`, decided before any of this existed): `us_attention_t4q_K<K>`, thesis_v2's
  `us_attention` row (`configs/us_headline_v2.yaml`, 1998-2021, seeds 0-4, each run year after year) with the
  winner of that K's own search instead of the K = 30 values. They show what choosing the values per K buys out of
  sample, compared on the same seeds with `runs/_matrix/thesis_v2` `us_attention`. Never a headline value until
  a decision says so.

Size: about **190 process-hours** (searches ~130, from the K = 30 trial times of section 17 scaled by K from the
2026-11-08 laptop re-score, K = 1 0.61x, K = 100 2.12x; rows ~64, from thesis_v2's run times on the m7i, 1.3 h a
run at K = 1 to 3.8 h at K = 100). The K = 100 search runs first on all 46 workers (about 1.2 h), then two
searches of 20 at a time, which leaves 6 slots for the five K = 100 runs, the longest jobs. A replay of the
scheduler gives about **5.8 hours** if the winners train like the v2 values (at K = 30 the top one-layer
finalists took 0.5-1.2x the v2 trial time), about 9 if the K = 100 winner trains twice as long.

Machine: **m7i.24xlarge** (96 vCPU, 384 GiB), Spot, persistent, interruption behaviour Stop (section 18), in
eu-north-1. Same machine type as thesis_v2 (whose run times the estimate uses) and as the 2026-11-08 search: the
128 points that drew one layer there are the same candidates here (same cid), and their seed-0 numbers should
come out again, a free reproduction check. A run needs 5.5 GB, so 192 GiB (c7i) would hold back the rows. Not AMD,
not a GPU (one-layer trials are dispatch-bound; the GPU path has never run). Storage 30 GiB gp3, encrypted.
Data: US tables only.

On the laptop, from the branch, committed and pushed:

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-table4\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\search_t4q_us_matrix.yaml --dry-run --jobs 46    # 42 jobs
& $PY scripts\make_bundle.py --markets us --out $env:TEMP\afe_bundle_t4q
scp $env:TEMP\afe_bundle_t4q\afe_data.tar $env:TEMP\afe_bundle_t4q\SHA256SUMS $env:TEMP\afe_bundle_t4q\COMMIT "ubuntu@${IP}:~"
```

On the machine, clone, `sha256sum -c` and `cloud_setup.sh` as in section 7, then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/search_t4q_us_matrix.yaml --smoke --jobs 14   # "0 failed", ~10 minutes
bash scripts/spot_resume.sh install configs/search_t4q_us_matrix.yaml --jobs 46 --threads 2
bash scripts/spot_resume.sh status                     # "active (running)"
tail -n 2 runs/_matrix/search_t4q/logs/search_us_t4q_K100.log   # one line per trial, [search i/257]
```

At the end the service packs `~/search_t4q.tgz` and stops the machine. Collect and cancel the Spot request as in
section 18 (terminate, check EC2 -> Volumes, release any Elastic IP). Read the finalists table at the end of each
`search_us_t4q_K*.log` (the winner's paired difference against `us_v2_headline` on seeds 0-2 is what a per-K
search buys on validation), then `summary.csv` for the rows against thesis_v2.

## 21. The quick per-K search on Europe, and the rows that trade with it (2026-11-09)

`configs/search_t4q_eu_matrix.yaml` (out dir `runs/_matrix/search_t4q_eu`; `search_t4q`, `search_t4` and
`thesis_v2` are untouched) is section 20 for Europe:

- **Searches.** `configs/europe_search_t4_quick.yaml` once per K (1, 3, 5, 8, 15, 30, 100): the US quick search on
  Europe's first window (fit 1993-1995, net Sharpe on 1996-1997), same space, the same 256 points (same names),
  same finalists and rule; only the data differ. Finalists: the best 10, `base`, `eu_v2_headline`,
  `us_v2_headline` and that K's US quick winner, which `keep_from: search_t4q/us_t4q_K<K>` reads from the finished
  US matrix: `runs/_matrix/search_t4q/searches/` travels in the bundle, and run_matrix refuses to start without it
  (nothing US reruns). Each US winner is the same point of the Europe draw (checked 2026-11-09).
- **Rows** (group `diagnostic`, decided before any of this existed): `eu_attention_t4q_K<K>`, thesis_v2's
  `eu_attention` row (`configs/europe_headline_v2.yaml`, 1998-2021, seeds 0-4, sequential) with the winner of
  that K's own Europe search instead of the K = 30 Europe values, compared on the same seeds with
  `runs/_matrix/thesis_v2` `eu_attention`. Never a headline value until a decision says so.

Size: about **48 process-hours**: searches ~22 (the US quick trial times x 0.19, the Europe / US ratio of the
262 one-layer K = 30 trials both Table 4 searches ran), rows ~26 (thesis_v2's `eu_attention` run times, 23 min a
run at K = 1 to 92 at K = 100, x 1.09, the slow-down of the US per-K winners against the v2 values). A replay of
the scheduler at 23 jobs gives about **2.3 hours** (2.7 if the Europe winners train 1.5x the v2 values, 3.4 if
2x): the K = 100 search first on all 23 workers (~18 min), then two searches of 9 workers at a time (~15-22 min
each), which leaves 5 slots for the five K = 100 runs, the critical path.

Machine: **m7i.12xlarge** (48 vCPU, 192 GiB), Spot, persistent, interruption behaviour Stop (section 18), in
eu-north-1. Half the size of section 20's: on 96 vCPU the K = 100 search and its runs would still take ~2 hours
while the rest of the machine sits idle after the first hour. Same CPU as thesis_v2 and the Table 4 searches, so
the one-layer points of the Europe K = 30 Table 4 search should come out again (same cid). A Europe job needs
3 GB: 23 x 3 = 69 GB. Not AMD, not a GPU. Storage 30 GiB gp3, encrypted. Data: Europe tables only, no CRSP.

On the laptop, from the branch, committed and pushed:

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-table4\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\search_t4q_eu_matrix.yaml --dry-run --jobs 23    # 42 jobs
& $PY scripts\make_bundle.py --markets europe search_t4q --out $env:TEMP\afe_bundle_t4q_eu
scp $env:TEMP\afe_bundle_t4q_eu\afe_data.tar $env:TEMP\afe_bundle_t4q_eu\SHA256SUMS $env:TEMP\afe_bundle_t4q_eu\COMMIT "ubuntu@${IP}:~"
```

On the machine, clone, unpack, `sha256sum -c` and `cloud_setup.sh` as in section 7 (the tar also unpacks
`runs/_matrix/search_t4q/searches/us_t4q_K*/`), then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/search_t4q_eu_matrix.yaml --dry-run --jobs 23   # 42 to run, no SystemExit
$PY scripts/run_matrix.py --matrix configs/search_t4q_eu_matrix.yaml --smoke --jobs 16     # "0 failed"
bash scripts/spot_resume.sh install configs/search_t4q_eu_matrix.yaml --jobs 23 --threads 2
bash scripts/spot_resume.sh status                     # "active (running)"
tail -n 2 runs/_matrix/search_t4q_eu/logs/search_eu_t4q_K100.log   # one line per trial, [search i/257]
```

At the end the service packs `~/search_t4q_eu.tgz` and stops the machine. Collect and cancel the Spot request as
in section 18 (terminate, check EC2 -> Volumes, release any Elastic IP). Read the finalists table at the end of
each `search_eu_t4q_K*.log` (the winner against `eu_v2_headline` and the carried US winner on seeds 0-2), then
`summary.csv` for the rows against thesis_v2's `eu_attention`.

## 22. The drivers table and the US top 200 on the per-K K = 30 values (2026-11-11)

`configs/table4_k30_rerun_matrix.yaml` (out dir `runs/_matrix/table4_k30_rerun`; nothing else is touched) reruns two
K = 30 exhibits that still traded with the v2 values on the winner of `search_t4q/us_t4q_K30` (sobol-076), US only,
1998-2021, seeds 0-4, sequential runs: the six theme ablations (`features.drop_groups`, as thesis_v2's `us_drop_*`),
`us_top200_t4q_K30` (`sample.universe_size: 200`, as thesis_v2's `us_top200`) and `us_attention_t4q_K30_base`, the
search_t4q row unchanged. The winner's values sit in the block `t4q_K30`; each resolved config equals
`runs/_matrix/search_t4q/configs/us_attention_t4q_K30.yaml` but for its one key. No searches.

The base row is a reproduction check: its net SR must equal search_t4q's `us_attention_t4q_K30` seed by seed to
1e-6. That needs search_t4q's CPU and thread count, so the same machine as section 20 and `--threads 2`; the laptop
already differs at the first epoch of 1998 (2026-11-11).

Size: 40 runs, about 40 process-hours (search_t4q's K = 30 rows took 39-40 minutes each on the m7i; top 200 is
smaller). All 40 at once: 80 of 96 vCPU, 40 x 5.5 = 220 of 384 GiB, about **1 hour** of wall time.

Machine: **m7i.24xlarge** (96 vCPU, 384 GiB), Spot, persistent, interruption behaviour Stop (section 18), in
eu-north-1, as section 20. Storage 30 GiB gp3, encrypted. Data: US tables only.

On the laptop, from the branch, committed and pushed:

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-table4\attention-factors-europe
$PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\table4_k30_rerun_matrix.yaml --dry-run --jobs 40    # 40 jobs
& $PY scripts\make_bundle.py --markets us --out $env:TEMP\afe_bundle_k30rerun
scp $env:TEMP\afe_bundle_k30rerun\afe_data.tar $env:TEMP\afe_bundle_k30rerun\SHA256SUMS $env:TEMP\afe_bundle_k30rerun\COMMIT "ubuntu@${IP}:~"
```

On the machine, clone, `sha256sum -c` and `cloud_setup.sh` as in section 7, then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY scripts/run_matrix.py --matrix configs/table4_k30_rerun_matrix.yaml --smoke --jobs 8    # "0 failed"
bash scripts/spot_resume.sh install configs/table4_k30_rerun_matrix.yaml --jobs 40 --threads 2
bash scripts/spot_resume.sh status                     # "active (running)"
tail -f runs/table4_k30_rerun_console.log
```

At the end the service packs `~/table4_k30_rerun.tgz` (summaries, configs, logs, ledger) and stops the machine. The
run directories (oos_daily.csv, weights.parquet, diagnostics, models) are under `runs/`, not in that tgz. Start the
machine again (the service does nothing) and pack them; the smoke run's went to `runs/_smoke`:

```bash
tar -czf ~/table4_k30_rerun_rundirs.tgz -C ~/dlsa/attention-factors-europe --exclude 'runs/_*' runs
```

Collect both files and cancel as in section 18.

## 23. The full rerun `thesis_v3`, on Kevin's AWS account (2026-11-17)

`configs/thesis_v3_matrix.yaml`: every reported row again on the objective without R_f and the audited data, plus
the K = 30 ensemble validation, the #2 / #3 finalists and the three mechanism rows (331 jobs, about 15-20 hours on
an m7i.24xlarge). Its own guide, written for running it from a second AWS account, is `docs/rerun_thesis_v3.md`.
Two changes to the tooling of section 18 apply to every matrix from now on: `spot_resume.sh` finds "matrix done in"
anywhere after the last boot (a long summary pushed it out of the 40-line tail before), and it packs every finished
run directory into `~/<name>.tgz` (list from `scripts/check_matrix_outputs.py --list-run-dirs`) together with the
output check `runs/<name>_outputs.txt`.

## 24. The gross-objective rows of the mechanism table, K = 30 (2026-11-23)

`configs/thesis_v3_gross_matrix.yaml` (out dir `runs/_matrix/thesis_v3_gross`; nothing else is touched) adds the two
missing cells of the mechanism table, both markets, seeds 0-4: two-step attention and PCA + LongConv trained WITHOUT
costs, reported after 5bp / 1bp. 26 jobs: 2 PCA stage ones, 4 searches, 20 runs. Same code and data as `thesis_v3`
(commit 1123394 plus this matrix, the bundle's `afe_data.tar` and `SHA256SUMS` unchanged); searches are the
v3 searches with the costs held at 0, so a candidate name means the same point. Asked after thesis_v3's
out-of-sample rows had been seen: diagnostic rows.

Size, estimated from thesis_v3's own times (2 threads, full load): searches 21 + 5 + 8 + 3 = about 37 process-hours, runs 5 x
(90 + 56 + 49 + 63) minutes = about 21, so roughly 58 process-hours. The two US searches run first (15 + 8
workers = 23 slots), Europe's wait for the US winner of their own kind. One chain sets the floor, the US
two-step search (about 1.5 h) and then its 90-minute rows, so more than 48 vCPU mostly buys idle cores.

Server, wall time from replaying the scheduler (slots, memory, v3's measured trial and run times) and prices from AWS's
price file of 2026-11-21 (eu-north-1, Linux; the Spot column is the AWS Spot feed, unchecked, read the console):

| machine | --jobs | wall | on-demand | Spot |
|---|---|---|---|---|
| c7i.8xlarge (32 vCPU, 64 GiB) | 15 | 4.4 h | $1.53/h, about $7.9 | $0.45/h, about $2.3 |
| **c7i.12xlarge (48 vCPU, 96 GiB)** | **23** | **3.2 h** | **$2.29/h, about $9.2** | **$0.56/h, about $2.2** |
| m7i.12xlarge (48 vCPU, 192 GiB) | 23 | 3.2 h | $2.57/h, about $10.3 | $0.90/h, about $3.6 |
| c7i.24xlarge (96 vCPU, 192 GiB) | 46 | 2.5 to 3.1 h | $4.59/h, about $15 to $17.5 | $0.85/h, about $2.8 to $3.2 |
| m7i.24xlarge (96 vCPU, 384 GiB) | 46 | 2.5 to 3.1 h | $5.14/h, about $17 to $20 | $0.96/h, about $3.2 to $3.7 |

The dollar totals include 0.75 h of setup and smoke at the same price. Choice: **c7i.12xlarge, Spot, persistent, interruption
behaviour Stop** (section 18), on-demand if Spot capacity is refused. c7i.8xlarge is $1 cheaper on demand but needs over an
hour more, and its 54 GiB memory budget runs the US two-step and PCA searches one after the other. c7i and m7i are the same
Intel generation (Sapphire Rapids), where earlier rows reproduced bit for bit across m7i sizes; whether a c7i does too is
untested, and thesis_v3's own machine type is not in its run files. AMD (c7a, m7a) and other Intel generations are
further away, so not chosen. A different CPU moves a row like another seed, it does not bias it. Storage: 60 GiB gp3, encrypted (PCA stage ones about 12 GB).

On the laptop, from the branch, committed and pushed (the dry run must say 26 jobs):

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-gross\attention-factors-europe
$env:PYTHONPATH = "src"; $PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY scripts\run_matrix.py --matrix configs\thesis_v3_gross_matrix.yaml --dry-run --jobs 23
```

Data: `afe_data.tar` and `SHA256SUMS` of the thesis_v3 bundle, and a `COMMIT` file naming this branch and commit.

On the machine, clone, `sha256sum -c` and `cloud_setup.sh` as in `docs/rerun_thesis_v3.md` section 4, then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY -m pytest -q tests/test_thesis_v3_gross.py                    # "16 passed"
$PY scripts/run_matrix.py --matrix configs/thesis_v3_gross_matrix.yaml --smoke --jobs 8   # builds both PCA stage ones; "0 failed"
bash scripts/spot_resume.sh install configs/thesis_v3_gross_matrix.yaml --jobs 23 --threads 2
bash scripts/spot_resume.sh status                                # "active (running)"
tail -f runs/thesis_v3_gross_console.log
```

At the end the service runs the output check, packs the matrix directory and every run directory into
`~/thesis_v3_gross.tgz`, writes its sha256 next to it and shuts the machine down. Collect as in section 7 of
`docs/rerun_thesis_v3.md` and terminate everything. A gross row's log prints "net SR" at zero costs (it equals
gross); `metrics.json` and the summary hold the net Sharpe after 5bp / 1bp. The four searches are scored on gross
Sharpe in 1996-97: compare their validation scores only with each other, not with the net searches.

## 25. Review follow-ups (2026-11-26)

Three matrices, all K = 30, US and Europe, seeds 0-4, the same code and rules as `thesis_v3` and its data bundle
unchanged (`runs/_bundle/thesis_v3/afe_data.tar` and `SHA256SUMS` in the `dlsa-rerun` worktree); every return after
5bp / 1bp. Decided by Henrik after the external review (CLAUDE.md, "Review follow-ups"); diagnostic rows. Each tier
has its own out dir and nothing else is touched: `runs/_matrix/review_t1`, `review_t2`, `review_t3`.

| tier | matrix | jobs | what |
|---|---|---|---|
| 1 | `configs/review_t1_matrix.yaml` | 64: 2 PCA stage ones to 2025, 62 runs | (a) PCA + LongConv K = 30 on 2022-2025 with the PCA headline values (2 x 5 runs) and PCA + OU K = 30 on 2022-2025 (2 x 1 run); (b) lambda_Var sweep of the joint model on the headline K = 30 values, 1998-2021: 0.1, 1, 10, 100, 1000 in both markets (2 x 5 x 5 runs; one grid for both, Henrik 2026-11-26) |
| 2 | `configs/review_t2_matrix.yaml` | 20 runs | headline K = 30 with `objective.subtract_rf: true`, and K = 30 with the paper's values (the searches' `base`), 2 x 2 x 5 runs, 1998-2021 |
| 3 | `configs/review_t3_matrix.yaml` | 6: 1 search, 5 runs | US top-200 quick search at K = 30 (16 workers), then its winner on seeds 0-4, 1998-2021 |

Tier 1 (c), the five-seed books of the 2022-2025 holdout (attention from thesis_v3, PCA + LongConv from tier 1), needs
no machine: `scripts/holdout_books.py` averages the saved weights afterwards (below).

The headline values travel as blocks copied from thesis_v3's resolved configs (`runs/_matrix/thesis_v3/configs/<spec>.yaml`,
`matrix.hyper.values`), because `hyper:` reads only a search of the same matrix. Checked 2026-11-26: every tier 1 and
tier 2 row resolves to its thesis_v3 twin but for its own keys (sample window and stage-one dir; lambda_var; subtract_rf;
the ten searched values of `base`). Two new pieces of code: `search_validation.py` loads only the members up to cap rank
200 when a search holds `sample.universe_size` in `fixed` (tier 3; before, a search ignored the key, so a `fixed` 200
would have searched on 500 names; no earlier search holds it), and `scripts/holdout_books.py`.
`tests/test_review_followups.py` checks the matrices (10 tests, no data).

**Size**, from thesis_v3's logged run times (`runs/_matrix/thesis_v3/ledger.jsonl`, m7i.24xlarge, 46 jobs x 2 threads)
and search trials (`searches/<s>/trials.jsonl`):

- Tier 1: sweep 25 x 50.9 min (US, = `us_attention_t4q_K30`; lambda_Var does not change the work) + 25 x 43.2 min
  (Europe, `eu_attention_t4q_K30`) = 39.2 h; PCA holdout 5 x 8 min (US) + 5 x 10.5 min (Europe), i.e. 4 / 24 of
  `<m>_pca_longconv_perk_K30` (48.2 and 62.8 min; the attention holdout rows took 8.5 / 50.9 of theirs), OU under a
  minute each, = 1.6 h; the two stage ones about 25 minutes (the 1998-2021 pair takes about 20, `docs/rerun_thesis_v3.md`;
  four more years). About **41 process-hours**.
- Tier 2: `rf` rows as the headline rows, 5 x 50.9 + 5 x 43.2 min = 7.8 h; `paper` rows scaled by the `base` trial
  against the winner's trial in thesis_v3's K = 30 searches (US 178 s against 87 s, 2.05x: about 104 min a run;
  Europe 34 s against 39 s, 0.87x: about 38 min) = 11.8 h. About **20 process-hours**.
- Tier 3: the US-500 K = 30 search was 17.1 process-hours (282 trials); 200 names run at 0.40x (`us_top200_t4q_K30`
  20.6 min against 50.9 for `us_attention_t4q_K30`), so about 6.9 h; rows 5 x 20.6 min = 1.7 h if the winner trains
  like sobol-076, 3.4 h if it trains like `base`. About **9-10 process-hours**.

**Machine** (Henrik, 2026-11-26): ONE m7i.24xlarge (96 vCPU, 384 GiB), thesis_v3's machine type, so its run times are
the ones the estimate uses and tier 3 runs on an m7i too. Ubuntu 24.04 LTS, eu-north-1, Henrik's own AWS account, Spot,
persistent, interruption behaviour Stop (section 18), on-demand if Spot is refused; 60 GiB gp3 root volume, encrypted
(stage ones about 12 GB); an Elastic IP associated, so the address survives the stops. Tiers 1, 2 and 3 run one after the
other on it, each with `--jobs 46 --threads 2` (two threads per job everywhere, as thesis_v3; tier 2 then runs all 20
jobs at once, the tier 3 search its 16 workers from the matrix):

| tier | wall (run) | process-hours |
|---|---|---|
| 1 | about 1.5 h (62 runs after the smoke built both stage ones, 46 slots: 25 US + 21 Europe sweep runs first, then the last 4 Europe runs and the 12 PCA rows; critical path two Europe runs, ~86 min) | about 41 |
| 2 | about 1.8 h (all 20 at once, 85 GB; critical path a US `paper` run, less on a half-loaded machine) | about 20 |
| 3 | about 1 h (search ~30 min on 16 workers, then the rows, 20-40 min) | about 9-10 |

With setup and the tier 1 smoke (1.15 h: it builds both stage ones, which the run then skips), the smokes of tiers 2 and 3
and the fetch between tiers (about 0.3 h each), about **6-6.5 machine-hours**: on Spot at $0.96/h about **$6-7**, on demand
at $5.14/h about **$31-34** (section 24's prices, AWS price file of 2026-11-21, eu-north-1, Linux; Spot from the feed, read
the console). The machine is stopped (not billed but for the disk and the Elastic IP) between a tier's end, when
`spot_resume.sh` shuts it down, and the restart for the fetch. The separate per-tier machines of the first plan (m7i.24xlarge,
m7i.12xlarge, c7i.8xlarge) are not used.

**Prepare, on the laptop**, from `ops/review-followups`, committed and pushed (tests first):

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-review\attention-factors-europe
$env:PYTHONPATH = "src"; $PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY -m pytest -q tests\test_review_followups.py tests\test_search_validation.py tests\test_thesis_v3.py   # all passed
& $PY scripts\run_matrix.py --matrix configs\review_t1_matrix.yaml --dry-run --jobs 46 | Select-Object -First 1   # "64 jobs in the matrix, 64 to run"
& $PY scripts\run_matrix.py --matrix configs\review_t2_matrix.yaml --dry-run --jobs 46 | Select-Object -First 1   # "20 jobs ..."
$B = "$env:TEMP\afe_review"; New-Item -ItemType Directory -Force $B | Out-Null
$V3 = "C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-rerun\attention-factors-europe"
Copy-Item $V3\runs\_bundle\thesis_v3\afe_data.tar, $V3\runs\_bundle\thesis_v3\SHA256SUMS $B
[IO.File]::WriteAllText("$B\COMMIT", "ops/review-followups $(git rev-parse HEAD)`n")
# tier 3 only: thesis_v3's finished US K = 30 search, which keep_from carries (3 files, no data)
tar -cf $B\v3_us_t4q_K30.tar -C $V3 runs/_matrix/thesis_v3/searches/us_t4q_K30/manifest.json runs/_matrix/thesis_v3/searches/us_t4q_K30/metrics.json runs/_matrix/thesis_v3/searches/us_t4q_K30/selected.yaml
$IP = "1.2.3.4"
scp $B\afe_data.tar $B\SHA256SUMS $B\COMMIT $B\v3_us_t4q_K30.tar "ubuntu@${IP}:~"
```

The tier 3 dry run needs that search under `runs/` (it refuses to start without it): on the laptop, run it in the
`dlsa-rerun` worktree after copying `configs/review_t3_matrix.yaml` and the new `scripts/search_validation.py` there,
or on the machine (below). Expected: "6 jobs in the matrix, 6 to run".

**On the machine**, clone, unpack, check and set up as in `docs/rerun_thesis_v3.md` section 4 (`tar -xf ~/afe_data.tar &&
sha256sum -c ~/SHA256SUMS`, every line OK; `cloud_setup.sh`), once, then per tier (`<t>` = 1, 2, 3, one after the other):

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY -m pytest --version || ~/afe-venv/bin/pip install -q pytest       # cloud_setup.sh installs pytest on GPU machines only
$PY -m pytest -q tests/test_review_followups.py                       # "10 passed"
# tier 3 only: unpack thesis_v3's search and check it
tar -xf ~/v3_us_t4q_K30.tar && sha256sum -c - <<'SUMS'
1443bc9b6566467054842406ef2a345d5183cb44eb9c537cb2d8160719a832b0  runs/_matrix/thesis_v3/searches/us_t4q_K30/manifest.json
ae35cbe6fc58861700c7b22c6838191b356f30d98d15f1d5306b3b228baa38a3  runs/_matrix/thesis_v3/searches/us_t4q_K30/metrics.json
44996e52e8a01096928749575107d8bf678c04874265501f449207c9fef93de5  runs/_matrix/thesis_v3/searches/us_t4q_K30/selected.yaml
SUMS
$PY scripts/run_matrix.py --matrix configs/review_t<t>_matrix.yaml --dry-run --jobs 46 | head -1   # 64 / 20 / 6 jobs
$PY scripts/run_matrix.py --matrix configs/review_t<t>_matrix.yaml --smoke --jobs 8             # "0 failed" (tier 1 builds both stage ones)
bash scripts/spot_resume.sh install configs/review_t<t>_matrix.yaml --jobs 46 --threads 2       # every tier; install replaces the previous tier's service
bash scripts/spot_resume.sh status                                     # "active (running)"
```

Restarting (a Spot stop, a reboot) resumes: finished jobs are skipped and the tier 3 search resumes from its
`trials.jsonl`. Monitor:

```bash
tail -f runs/review_t<t>_console.log
grep -c "done  " runs/review_t<t>_console.log; grep -E "FAILED|SKIP" runs/review_t<t>_console.log
tail -n 30 runs/_matrix/review_t<t>/logs/<job>.log
tail -n 2 runs/_matrix/review_t3/logs/search_us200_t4q_K30.log          # tier 3: one line per trial
free -g; df -h ~
```

At the end the service writes `summary.csv` / `summary_by_spec.csv`, runs the output check into
`runs/review_t<t>_outputs.txt` ("64 / 20 / 6 jobs checked, 0 with problems"), packs the matrix directory and every run
directory into `~/review_t<t>.tgz` with `~/review_t<t>.tgz.sha256`, and shuts the machine down. Failures with a machine
cause: `rm ~/review_t<t>.done` and install again with `--retry-failed`, as in `docs/rerun_thesis_v3.md` section 7.
Fetch (start the instance; the service does nothing), on the laptop:

```powershell
scp "ubuntu@${IP}:~/review_t1.tgz" "ubuntu@${IP}:~/review_t1.tgz.sha256" $env:TEMP\
(Get-FileHash $env:TEMP\review_t1.tgz).Hash.ToLower(); Get-Content $env:TEMP\review_t1.tgz.sha256   # the same hash
tar -xzf $env:TEMP\review_t1.tgz -C C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-review\attention-factors-europe
```

On the one machine, the next tier follows on the same boot: its tests, dry run, smoke and `install` as above (`~/review_t<t>.done`
of the finished tier keeps that tier from running again). After tier 3 is fetched: cancel the Spot request (terminate),
release the Elastic IP, check EC2 -> Volumes, Snapshots and Elastic IPs, as in section 18.

What to read: tier 1 `summary_by_spec.csv` (the sweep against `<m>_attention_t4q_K30` of thesis_v3 at the headline
lambda_Var; the PCA holdout against `<m>_attention_t4q_K30_2022_2025`); tier 2 the `rf` and `paper` rows against the same
headline rows; tier 3 the finalists table at the end of `search_us200_t4q_K30.log`, then the row against
`us_top200_t4q_K30`. A tier 2 `rf` row's log prints "net SR" per year as always; the objective it trained on subtracts
R_f, the reported Sharpe does not.

**Five-seed books of the holdout** (tier 1 (c)), locally once tier 1 is unpacked, in a worktree with `data/` (the US and
Europe tables of the bundle; the `dlsa-review` worktree has none, so copy or link them in) and tier 1 unpacked; thesis_v3's
run directories and matrix files are read where they are, in the `dlsa-rerun` worktree:

```powershell
$V3 = "C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-rerun\attention-factors-europe"
& $PY scripts\holdout_books.py --run-root runs $V3\runs --matrix-root runs\_matrix $V3\runs\_matrix
```

It reads `thesis_v3/{summary.csv,configs}` and `review_t1/{summary.csv,configs}` under the `--matrix-root` directories
(the first that has each), books every member with the runner's own accounting and stops unless each
reproduces its `oos_daily.csv` within 1e-6, then writes `runs/_matrix/review_t1/books/holdout_books.csv` (each seed and
the five-seed `avg_l1` book, the rule of thesis_v3's ensembles, metrics at 5bp / 1bp) and the daily series.
`--models attention` builds the attention books now, before tier 1 has run. It has not yet run on real data (written
2026-11-26 without the data at hand); its member check is the test.

## 26. PCA lookback windows, US, K = 15 and 30 (2026-12-03)

`configs/exp_pca_window_matrix.yaml` (out dir `runs/_matrix/exp_pca_window`; nothing else is touched): PCA + LongConv
with the stage-one lookback L (the correlation PCA window and the loading regression together) at 63, 126, 252 and 504
days, US only, K = 15 and 30, seeds 0-4, 1998-2021, each K on its thesis_v3 PCA headline values. 44 jobs: 4 stage ones
(L = 252 is thesis_v3's own `pca_us` prep) and 40 runs. The L = 252 rows are thesis_v3's `us_pca_longconv_perk_K15` /
`_K30` rerun on this machine, the baseline the other windows are read against. Background research asked after every
thesis_v3 row had been seen: not a thesis row, selects nothing (CLAUDE.md, "PCA lookback windows"). Same code and data as
thesis_v3 plus this matrix and its three stage-one configs; the bundle's `afe_data.tar` and `SHA256SUMS` unchanged.

**Size**, from thesis_v3's logged times (`runs/_matrix/thesis_v3/ledger.jsonl`, m7i.24xlarge, 46 jobs x 2 threads): a
US K = 30 PCA row 47.0-49.7 minutes, a K = 15 row 23.8-25.9; the window does not change the policy's work (the
stage-two batch is the same size). 20 x 48.2 + 20 x 24.9 minutes = **24.4 process-hours**. A US stage one with every K
took 8.8 minutes on an m7i (log of 2026-11-26) and needs 10-11 GB; the four build at once, before any run (the smoke
builds them, the run then skips them). Disk: four stage ones of about 6 GB each.

**Machine**, wall time from a longest-first schedule of those times (K = 30 rows carry `cost_scale: 2.0` so they start
first), plus 0.75 h of setup, smoke (the four stage ones) and packing at the same price. Prices: AWS price file of
2026-12-01 (eu-north-1, Linux, on-demand) and the AWS Spot feed read 2026-12-03 (unchanged since 2026-11-21, so possibly
stale: read the console).

| machine | --jobs | runs | total | on-demand | Spot |
|---|---|---|---|---|---|
| c7i.8xlarge (32 vCPU, 64 GiB) | 15 | 1.65 h | 2.4 h | $1.53/h, about $3.7 | $0.45/h, about $1.1 |
| **c7i.12xlarge (48 vCPU, 96 GiB)** | **23** | **1.2 h** | **2.0 h** | **$2.29/h, about $4.6** | **$0.56/h, about $1.1** |
| m7i.12xlarge (48 vCPU, 192 GiB) | 23 | 1.2 h | 2.0 h | $2.57/h, about $5.1 | $0.90/h, about $1.8 |
| c7i.16xlarge (64 vCPU, 128 GiB) | 31 | 0.85 h | 1.6 h | $3.06/h, about $4.9 | $0.82/h, about $1.3 |
| c7i.24xlarge (96 vCPU, 192 GiB) | 46 | 0.8 h | 1.55 h | $4.59/h, about $7.1 | $0.85/h, about $1.3 |
| m7i.24xlarge (96 vCPU, 384 GiB) | 46 | 0.8 h | 1.55 h | $5.14/h, about $8.0 | $0.96/h, about $1.5 |

Choice: **c7i.12xlarge, Spot, persistent, interruption behaviour Stop** (section 18), on-demand if Spot capacity is
refused; Ubuntu 24.04 LTS, eu-north-1, 60 GiB gp3 root volume, encrypted. It ran the section 24 matrix. With 23 slots the
20 K = 30 rows and three K = 15 rows start together and the other K = 15 rows fill the slots as they free up. Memory: 23 x
3 GB runs, or four 10-11 GB stage ones, fit its 82 GB budget. The baseline is rerun on the same machine, so the comparison
does not depend on c7i reproducing thesis_v3's m7i rows; whether it does is read off the L = 252 rows. AMD (c7a) is cheaper
on Spot but further from thesis_v3's machine; not chosen.

On the laptop, from the branch, committed and pushed (the dry run must say 44 jobs):

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-pcawin\attention-factors-europe
$env:PYTHONPATH = "src"; $PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY -m pytest -q tests\test_exp_pca_window.py                                                  # "11 passed"
& $PY scripts\run_matrix.py --matrix configs\exp_pca_window_matrix.yaml --dry-run --jobs 23 | Select-Object -First 1
                                                                                                 # "44 jobs in the matrix, 44 to run ..."
```

Data: `runs/_bundle/exp_pca_window` (`afe_data.tar` and `SHA256SUMS` of the thesis_v3 bundle, and a `COMMIT` file naming
this branch and commit). Upload them with `scp` (or the `sftp reput` loop of section 25 if the upload resets).

On the machine, clone, `sha256sum -c` and `cloud_setup.sh` as in `docs/rerun_thesis_v3.md` section 4, then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY -m pytest --version || ~/afe-venv/bin/pip install -q pytest
$PY -m pytest -q tests/test_exp_pca_window.py                                     # "11 passed"
$PY scripts/run_matrix.py --matrix configs/exp_pca_window_matrix.yaml --dry-run --jobs 23 | head -1   # 44 jobs
$PY scripts/run_matrix.py --matrix configs/exp_pca_window_matrix.yaml --smoke --jobs 8   # builds the four stage ones; "0 failed"
bash scripts/spot_resume.sh install configs/exp_pca_window_matrix.yaml --jobs 23 --threads 2
bash scripts/spot_resume.sh status                                                 # "active (running)"
tail -f runs/exp_pca_window_console.log
```

At the end the service writes the summaries, runs the output check into `runs/exp_pca_window_outputs.txt` ("44 jobs checked,
0 with problems"), packs the matrix directory and every run directory into `~/exp_pca_window.tgz` with its sha256, and
shuts the machine down. Fetch as in section 25 (into this worktree), then cancel the Spot request (terminate), check
EC2 -> Volumes and Snapshots (licensed data on the disk), and release the Elastic IP if one was associated.

What to read: `summary_by_spec.csv`, each `_cw<L>` row against the L = 252 row of the same K (same seeds, same machine),
paired by seed; the L = 252 rows against thesis_v3's for the reproduction. A run's `metrics.json` names its stage one
(`factor_model: pca_cov<L>_loadings<L>`). A row's log prints the tradable names a day per year: a longer L keeps entrants
out of the PCA set for longer, so it also trades fewer names, part of what the window changes.

## 27. A wide quick search at K = 30, US, and its winner on two seeds against the headline (2026-12-07)

`configs/search_wide_k30_matrix.yaml` (out dir `runs/_matrix/search_wide`; nothing else is touched). Background research
asked after every thesis_v3 row had been seen (CLAUDE.md, "Wide search"): selects nothing, never a headline value. Same
code and data as thesis_v3 plus this matrix and its search config; the bundle's `afe_data.tar` and `SHA256SUMS` unchanged.
Run with `--split-years`: 101 jobs (the search, 4 runs x 24 year jobs, 4 merges):

- **Search** `us_wide_K30`: `configs/us_search_t4_wide.yaml`, the quick search (section 20) on the same window (fit
  1990-1995, net Sharpe on 1996-1997), model v2 and rule (one layer, top 10 + `base` on seeds 0-2), with every range at
  least as wide and twice the points: 512 (the quick search had 256). Wider past each edge thesis_v3's US K = 30 winner
  (sobol-076) sat on, and about a decade wider elsewhere:

  | setting | quick | wide | thesis_v3 winner |
  |---|---|---|---|
  | `policy.hidden` | 16, 32, 64 | 16, 32, 64, 128, 256 | 64 |
  | `training.epochs` | 10, 20, 30, 45, 60 | 3, 5, 10, 20, 30, 45, 60 | 10 |
  | `model.lambda_ridge` | 1e-5 - 1e-2 | 1e-7 - 1e-2 | 2.02e-5 |
  | `policy.lambda_squash` | 1e-4 - 1e-2 | 1e-5 - 0.1 | 0.0068 |
  | `objective.lambda_var` | 0.1 - 300 | 0.01 - 1000 | 10.5 |
  | `policy.input_scale` | 0.3 - 300 | 0.1 - 1000 | 39.4 |
  | `model.score_std_target` | 0.3 - 3 (off 25%) | 0.1 - 10 (off 25%) | 0.837 |
  | `training.lr` | 3e-4 - 3e-2 | 1e-4 - 0.1 | 0.0085 |
  | `training.weight_decay` | 5e-3 - 0.5 | 1e-3 - 1 | 0.0453 |
  | `policy.dropout` | 0 - 0.3 | 0 - 0.5 | 0.1 |
  | `model.embedding_dim` | 16, 32, 64 | 8, 16, 32, 64, 128 | 32 |
  | batch days, input normalise, kernel init, layers (1) | | unchanged | |

  A new Sobol draw: sobol-i is not the quick search's sobol-i, so there is no reproduction check by cid. The thesis_v3
  winner is the named finalist `v3_headline` instead (its values = review tier 1's block `v3_us_K30`). A Sobol draw of
  512 starts with the draw of 256 (scipy, same seed; checked), so sobol-0..255 are the 256-point search of this space.
  `eval_epochs` adds 5, since epochs now start at 3.
- **Rows**, 1998-2021, seeds 0-1, split by years (each year its own job, then `merge_year_runs.py`; section 11),
  returns after 5bp / 1bp: `us_attention_wide_K30`, the winner; and `us_attention_headline_K30`, the comparison: the US
  K = 30 headline values (thesis_v3's `us_attention_t4q_K30`) split the same way on the same machine. A split run seeds
  once per year process, so it is not the sequential run number for number (run_matrix.py's docstring): the wide row is
  compared with this headline row only, paired by seed, and this row against thesis_v3's sequential seeds 0-1 says what
  splitting moves on the headline.

**Size.** No run has trained the new settings, so their cost was measured (2026-12-07): the search's own `train_window`
and `score` on a synthetic panel with the US first window's shape (2,022 days 1990-1997, 500 slots, 1,100 pool names,
39 characteristics, fixed window with returns history, halts closed), 2 threads, one setting at a time, scaled to the
m7i by thesis_v3's logged times. Seconds per epoch against the quick search's reference point (hidden 32, attention dim
32, batch 125, window_vol), median of runs, noise about 6%:

| setting | relative epoch | peak memory above the reference |
|---|---|---|
| hidden 8 / 16 / 64 / 128 / 256 | 0.93 / 1.07 / 1.61 / 3.6 / 9.5 | 0 / 0 / +0.2 / +0.5 / +1.2 GB |
| attention dim 8 / 16 / 64 / 128 | 1.18 / 1.14 / 1.34 / 1.39 | under 0.1 GB |
| batch 42 / 63 / 250 days | 1.38 / 1.23 / 1.16 | under 0.1 GB |
| lookback 20 / 60 (not searched) | 0.97 / 1.26 | +0.1 GB |
| input_normalise none | 0.83 | |
| 2 LongConv layers at hidden 16 / 32 / 64 (not searched) | 6.3 / 13.8 / 35 | +2.5 / +6 GB at 32 / 64 |

A trial is epochs x epoch + one validation score per learning-curve point; settings add (checked on six combinations:
within 16% for every hidden-128/256 one, up to +45% over for cheap ones, i.e. conservative). One scale factor takes
container seconds to m7i seconds under full load (46 jobs x 2 threads): 2.38 from thesis_v3's `us_t4q_K30` (17.1
process-hours over 282 trials, the same 256 points regenerated), 2.43 independently from the 2026-11-08 Table 4 search
(one-layer trials 17 of its 219 process-hours); the model puts 92.7% of that search in its 2-layer trials against 92.2%
logged, so the scale holds for compute-heavy settings too. Single trials are noisier (sobol-076 76 s modelled, 87 s
logged; `base` 118 s, 178 s logged). A run is 24 x (epochs x epoch x 1.34, the 8-year window's days over the search's
6, + a yearly overhead), the overhead fitted so that sobol-076 gives thesis_v3's 50.9 minutes. Allow +-25% on the
totals.

Compute by space, m7i process-hours (the points + `base`; 25 finalist trials; rows = 2 winner runs + 2 headline runs,
sequential; ranges over the unknown winner: finalists and rows as the draw's median candidate / its 90th percentile):

| space | search | finalists | trial mean / longest | one run of the winner | rows | total | worker peak |
|---|---|---|---|---|---|---|---|
| quick (thesis_v3, for scale) | 15.8 | 1.4-3.1 | 3.7 / 10 min | 1.9-3.8 h | 5.6-9.3 | 23-28 | 2.9 GB |
| wide log ranges only, quick's choices | 15.8 | 1.4-3.1 | 3.7 / 10 min | 1.9-3.8 h | 5.6-9.3 | 23-28 | 2.9 GB |
| wide, 128 points | 15.5 | 2.5-12.8 | 7.2 / 46 min | 2.0-9.7 h | 5.7-21.1 | 24-49 | 3.8 GB |
| wide, 256 points | 30.4 | 2.5-14.6 | 7.1 / 46 min | 1.9-9.5 h | 5.6-20.7 | 38-66 | 3.8 GB |
| **wide, 512 points** (this search) | **60.7** | **2.5-15.4** | **7.1 / 47 min** | **1.9-9.7 h** | **5.5-21.2** | **69-97** | **3.8 GB** |
| wide without hidden 256 | 15.9 | 1.4-5.9 | 3.7 / 19 min | 1.5-4.5 h | 4.7-10.8 | 22-33 | 3.2 GB |
| wide + lookback 20 / 30 / 60 | 30.8 | 2.5-15.0 | 7.2 / 47 min | 2.0-9.8 h | 5.7-21.4 | 39-67 | 3.8 GB |
| wide + 2 layers (Table 4) | ~1,500 | 120-1,900 | 6 h / days | 5 h to weeks | | > 1,600 | 8 GB |

Hidden 256 is half the wide search's compute (56%) and its longest trials (hidden 256, 60 epochs, 46 minutes); a winner
with it trains for 1.4-25 hours a run (median 8; hidden 64, thesis_v3's, 0.4-6, and sobol-076 itself 0.85). The 2-layer
row extrapolates the deeper stack above hidden 64 and is there to say no. Wall time is not proportional to points: on 44
workers the search takes about as long as its longest trial, so 128 and 256 points both take ~0.8 h and 512 take 1.4 h.
Split by years, the rows add a panel load per year job (1 minute, +1.6 process-hours): this matrix is **70-99 m7i
process-hours**.

**Machine**, wall = 0.75 h of setup, smoke and packing + the search (longest-first schedule of the modelled trials on
44 workers) + the finalists (as long as the longest finalist, 0.3-0.8 h) + the winner's 48 year jobs (one round on
`--jobs 48`: one year's refit plus its panel load, 0.15-0.47 h, 1.1 h if the dearest point of the draw won) + the
merges; the headline's 48 year jobs run in the 4 slots beside the search (0.6 h, inside it). 48 jobs x 2 threads fill
the 96 vCPU (the scale was calibrated at 46 x 2; within the +-25%). Prices: AWS price file of
2026-12-03 (eu-north-1, Linux, on-demand); Spot from the feed reading of sections 24-26 (2026-11-21, unchanged
2026-12-03), and for the 48xlarge the Spot Instance Advisor's average saving (2026-12-07). Read the console before
launching.

| machine | --jobs | search workers | search | wall | on-demand | Spot | interruptions |
|---|---|---|---|---|---|---|---|
| c7i.12xlarge (48 vCPU, 96 GiB) | 24 | 18 (memory) | 3.4 h | 4.7-5.8 h | $2.29/h, $11-13 | $0.56/h, $2.6-3.3 | 5-10% |
| m7i.12xlarge (48 vCPU, 192 GiB) | 24 | 20 | 3.1 h | 4.4-5.5 h | $2.57/h, $11-14 | $0.90/h, $3.9-4.9 | < 5% |
| c7i.24xlarge (96 vCPU, 192 GiB) | 48 | 39 (memory) | 1.6 h | 2.8-3.6 h | $4.59/h, $13-17 | $0.85/h, $2.4-3.1 | 10-15% |
| **m7i.24xlarge (96 vCPU, 384 GiB)** | **48** | **44** | **1.4 h** | **2.6-3.4 h** | **$5.14/h, $13-18** | **$0.96/h, $2.5-3.3** | **< 5%** |
| c7i / m7i.48xlarge (192 vCPU) | 96 | 82 / 92 | 0.8 h | 2.0-2.8 h | $9.17 / $10.28 per h, $18-29 | ~$2.1 / ~$2.7 per h, $4-8 | < 5% |

The matrix holds 44 workers (the m7i.24xlarge); on another machine set the search's `workers` to the table's value
before committing, or run_matrix caps it at `--jobs` and the memory budget is exceeded. The c7i machines are also short
of memory if a hidden-256 point wins: its year jobs peak at ~4.3 GB (run_matrix books 3), 48 of them ~205 GB.

Choice: **m7i.24xlarge, Spot, persistent, interruption behaviour Stop** (section 18), on-demand if Spot capacity is
refused; Ubuntu 24.04 LTS, eu-north-1, 30 GiB gp3 root volume, encrypted (no PCA stage one); `--split-years --jobs 48
--threads 2`. It is thesis_v3's machine type; its 384 GiB hold 44 workers at 4 GB (a hidden-256 worker peaks at ~3.8
GB) beside the headline's year jobs, and 48 heavy year jobs after; it has the fewest Spot interruptions. Split, an
interruption costs only the year jobs and search trials in flight (the search resumes from its `trials.jsonl`). A
48xlarge finishes ~0.6 h sooner (the search halves; the rows are one round either way) for about twice the money.

Sequential rows instead (no `--split-years`, the way thesis_v3 ran them): 4.4-12.7 h on the m7i.24xlarge (Spot
$4.2-12, on-demand $22-65), the critical path then being the winner's run, 1.9-9.7 h, and an interrupted run restarts
from 1998. Not chosen (2026-12-07, Henrik): split is faster and its cost does not depend on the winner; the price is
that the wide row compares with the split headline row, not with thesis_v3's sequential rows.

Split runs need two script changes of 2026-12-07, both on this branch: `merge_year_runs.py` copies each year's
`models/<year>.pt` into the merged run (the output check asks for them when `evaluation.save_models`, as in
`us_headline_v2.yaml`; earlier merges, e.g. section 11's, lack them), and `check_matrix_outputs.py --list-run-dirs` lists
the year runs a merged run came from, so `spot_resume.sh` packs them too.

On the laptop, from the branch, committed and pushed (the dry run must say 101 jobs):

```powershell
cd C:\Users\henri\Desktop\SSE\masterThesis\Code\dlsa-wide\attention-factors-europe
$env:PYTHONPATH = "src"; $PY = "C:\Users\henri\miniconda3\envs\afe\python.exe"
& $PY -m pytest -q tests\test_search_wide.py                                                     # "8 passed"
& $PY scripts\run_matrix.py --matrix configs\search_wide_k30_matrix.yaml --split-years --dry-run --jobs 48 | Select-Object -First 1
                                                                                                 # "101 jobs in the matrix, 101 to run ..."
```

Data: `afe_data.tar` and `SHA256SUMS` of the thesis_v3 bundle, and a `COMMIT` file naming this branch and commit.

On the machine, clone, `sha256sum -c` and `cloud_setup.sh` as in `docs/rerun_thesis_v3.md` section 4, then:

```bash
cd ~/dlsa/attention-factors-europe; PY=~/afe-venv/bin/python
$PY -m pytest --version || ~/afe-venv/bin/pip install -q pytest
$PY -m pytest -q tests/test_search_wide.py                                         # "8 passed"
$PY scripts/run_matrix.py --matrix configs/search_wide_k30_matrix.yaml --split-years --dry-run --jobs 48 | head -1   # 101 jobs
$PY scripts/run_matrix.py --matrix configs/search_wide_k30_matrix.yaml --split-years --smoke --jobs 8   # "0 failed"
ls runs/_smoke/*_merged/models                                                     # 1998.pt 1999.pt in each of the 2 merged runs
bash scripts/spot_resume.sh install configs/search_wide_k30_matrix.yaml --split-years --jobs 48 --threads 2
bash scripts/spot_resume.sh status                                                 # "active (running)"
tail -n 2 runs/_matrix/search_wide/logs/search_us_wide_K30.log                     # one line per trial, [search i/513]
```

At the end the service writes the summaries, runs the output check into `runs/search_wide_outputs.txt` ("5 jobs checked,
0 with problems"), packs the matrix directory and every run directory (merged runs and their year runs) into
`~/search_wide.tgz` with its sha256, and shuts the machine down. Fetch as in section 25, then cancel the Spot request (terminate), check EC2 -> Volumes and Snapshots
(licensed data on the disk), and release the Elastic IP if one was associated.

What to read: the finalists table at the end of `search_us_wide_K30.log`, the winner's paired difference against
`v3_headline` on seeds 0-2 (what widening bought on validation; is the winner on a new edge? did it come from
sobol-256..511?); then `summary_by_spec.csv`, `us_attention_wide_K30` against `us_attention_headline_K30` paired by
seed, and the headline row against thesis_v3's sequential `us_attention_t4q_K30` seeds 0-1 (what splitting moves).
Two seeds say little on their own: thesis_v3's seed spread of the headline row is the yardstick.
