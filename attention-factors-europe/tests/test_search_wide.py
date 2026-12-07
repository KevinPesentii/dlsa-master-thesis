"""configs/us_search_t4_wide.yaml and configs/search_wide_k30_matrix.yaml (2026-12-07) claim: the wide search is the
US quick search with every range at least as wide (and wider where thesis_v3's winner sat on an edge), the same
window, model v2 and rule, twice the points; the thesis_v3 winner travels as a named finalist; the matrix runs the
search once at K = 30 and two two-seed rows split by years, the winner's and the headline's (thesis_v3's values).
Also the two script changes split rows need: merges carry the yearly models, the packing lists the year runs.
Config and file checks, no data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_matrix_outputs as cmo  # noqa: E402
import merge_year_runs as myr  # noqa: E402
import run_matrix as rm  # noqa: E402
import search_validation as sv  # noqa: E402


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


QUICK, WIDE, M = load("us_search_t4_quick"), load("us_search_t4_wide"), load("search_wide_k30_matrix")
V3_US_K30 = load("review_t1_matrix")["blocks"]["v3_us_K30"]


def test_same_window_model_and_rule_as_the_quick_search():
    for k in ("base_config", "K", "first_oos_year", "validation_years", "fixed"):
        assert WIDE[k] == QUICK[k], k
    assert set(QUICK["eval_epochs"]) <= set(WIDE["eval_epochs"])
    assert {k: WIDE["search"][k] for k in ("sobol_seed", "seed")} == {k: QUICK["search"][k] for k in ("sobol_seed", "seed")}
    assert WIDE["search"]["n_points"] == 2 * QUICK["search"]["n_points"] == 512
    assert {k: v for k, v in WIDE["finalists"].items() if k != "extra"} == \
           {k: v for k, v in QUICK["finalists"].items() if k != "extra"}


def test_every_range_contains_the_quick_range():
    q, w = QUICK["search"]["space"], WIDE["search"]["space"]
    assert list(w) == list(q)                                    # same 15 dimensions, same order
    for k in q:
        if "choice" in q[k]:
            assert set(q[k]["choice"]) <= set(w[k]["choice"]), k
        else:
            assert w[k]["log"][0] <= q[k]["log"][0] and w[k]["log"][1] >= q[k]["log"][1], k
            assert w[k].get("off", 0.0) == q[k].get("off", 0.0), k
    assert w["policy.layers"] == {"choice": [1]}                 # one layer, as the quick search


def test_wider_where_the_thesis_v3_winner_sat_on_an_edge():
    w = WIDE["search"]["space"]
    assert max(w["policy.hidden"]["choice"]) > V3_US_K30["policy.hidden"] == max(QUICK["search"]["space"]["policy.hidden"]["choice"])
    assert min(w["training.epochs"]["choice"]) < V3_US_K30["training.epochs"] == min(QUICK["search"]["space"]["training.epochs"]["choice"])
    assert w["model.lambda_ridge"]["log"][0] < V3_US_K30["model.lambda_ridge"] / 10
    assert w["policy.lambda_squash"]["log"][1] > V3_US_K30["policy.lambda_squash"] * 10


def test_the_named_finalist_is_the_thesis_v3_winner():
    """v3_headline = sobol-076 of the quick draw = review_t1's v3_us_K30 block, on every searched key."""
    sobol_076 = sv.sobol_points(QUICK["search"]["space"], QUICK["search"]["n_points"], QUICK["search"]["sobol_seed"])[76]
    extra = WIDE["finalists"]["extra"]["v3_headline"]
    assert extra == sobol_076 == {k: V3_US_K30[k] for k in QUICK["search"]["space"]}


def test_the_wide_draw_is_balanced_and_inside_its_space():
    space = WIDE["search"]["space"]
    pts = sv.sobol_points(space, WIDE["search"]["n_points"], WIDE["search"]["sobol_seed"])
    assert len(pts) == 512
    assert pts[:256] == sv.sobol_points(space, 256, WIDE["search"]["sobol_seed"])   # 512 extends the draw of 256
    for k, spec in space.items():
        vals = [p[k] for p in pts]
        if "choice" in spec:
            assert set(vals) == set(spec["choice"]), k           # every choice drawn
        else:
            on = [v for v in vals if v is not None]
            assert min(on) >= spec["log"][0] * 0.999 and max(on) <= spec["log"][1] * 1.001, k
    cfg = sv.with_overrides(yaml.safe_load((ROOT / WIDE["base_config"]).read_text()), WIDE["fixed"])
    for p in pts[:5]:
        sv.with_overrides(cfg, p)                                # every key is in the base config


RUNS = [f"{r}_K30_s{s}" for r in ("us_attention_headline_K30", "us_attention_wide_K30") for s in (0, 1)]


def test_matrix_one_search_and_two_two_seed_rows_split_by_years(tmp_path):
    """With --split-years (the documented command): 24 year jobs and a merge per run, 1 + 4 x 25 = 101 jobs."""
    jobs = {j.id: j for j in rm.expand(M, None, tmp_path, 2, False, split_years=True, max_jobs=48)}
    merges = sorted(i for i, j in jobs.items() if j.spec is not None and j.year is None)
    assert merges == RUNS and len(jobs) == 101
    for run in RUNS:
        years = [j for j in jobs.values() if j.id.startswith(run + "_y")]
        assert sorted(j.year for j in years) == list(range(1998, 2022))
        assert jobs[run].after == [j.id for j in years]
    s = M["searches"]["us_wide_K30"]
    assert (s["config"], s["K"]) == ("configs/us_search_t4_wide.yaml", 30) and "keep_from" not in s
    assert jobs["search_us_wide_K30"].slots + 4 <= 48            # the headline's year jobs run beside it
    assert all(j.after == ["search_us_wide_K30"] for j in jobs.values() if j.id.startswith("us_attention_wide_K30_K30_s0_y"))
    assert not any(j.after for j in jobs.values() if j.id.startswith("us_attention_headline_K30_K30_s0_y"))
    v3 = next(x for x in load("thesis_v3_matrix")["specs"] if x["name"] == "us_attention_t4q_K30")
    wide, head = M["specs"]
    assert (wide["config"], wide["hyper"], M["sets"][wide["seeds"]]) == (v3["config"], "us_wide_K30", [0, 1])
    assert (head["config"], head["use"], head["seeds"]) == (v3["config"], ["v3_us_K30"], "seeds2")
    assert M["blocks"]["v3_us_K30"] == V3_US_K30
    assert "--split-years" in (ROOT / "configs" / "search_wide_k30_matrix.yaml").read_text().split("spot_resume.sh install")[1].splitlines()[0]


def test_merge_carries_the_yearly_models(tmp_path):
    """models/<year>.pt of each year run end up in the merged run (evaluation.save_models: the output check asks)."""
    rs = []
    for y in (1998, 1999):
        d = tmp_path / f"run_{y}"
        (d / "models").mkdir(parents=True)
        (d / "models" / f"{y}.pt").write_bytes(bytes([y % 256]))
        rs.append({"dir": d})
    out = tmp_path / "merged"
    out.mkdir()
    myr.merge_models(rs, out)
    assert sorted(f.name for f in (out / "models").iterdir()) == ["1998.pt", "1999.pt"]
    assert (out / "models" / "1999.pt").read_bytes() == bytes([1999 % 256])
    myr.merge_models([{"dir": tmp_path / "no_models"}], tmp_path / "other")   # runs without models: nothing to do
    assert not (tmp_path / "other").exists()


def test_packing_lists_the_year_runs_of_a_merged_run(tmp_path):
    """check_matrix_outputs --list-run-dirs (spot_resume.sh packs what it lists): merged dir, then its year runs."""
    jobs = [j for j in rm.expand(M, None, tmp_path, 2, False) if j.spec is not None]   # as the check expands them
    merged = tmp_path / "runs" / "x_merged"
    merged.mkdir(parents=True)
    (merged / "metrics.json").write_text(json.dumps({"merged_from": ["x_y1998", "x_y1999"]}))
    plain = tmp_path / "runs" / "plain"
    plain.mkdir()
    (plain / "metrics.json").write_text("{}")
    state = {jobs[0].id: {"status": "ok", "run_dir": str(merged)}, jobs[1].id: {"status": "ok", "run_dir": str(plain)}}
    assert cmo.run_dirs(jobs, state) == [str(merged), str(merged.parent / "x_y1998"), str(merged.parent / "x_y1999"),
                                         str(plain)]
