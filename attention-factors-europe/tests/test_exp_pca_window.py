"""The PCA lookback-window experiment of 2026-12-03 (configs/exp_pca_window_matrix.yaml): the design in its header,
read off the matrix against thesis_v3's. Config checks, no data."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_matrix as rm  # noqa: E402
from run_pca_longconv import window_start  # noqa: E402

M = yaml.safe_load((ROOT / "configs" / "exp_pca_window_matrix.yaml").read_text())
V3 = yaml.safe_load((ROOT / "configs" / "thesis_v3_matrix.yaml").read_text())
T1 = yaml.safe_load((ROOT / "configs" / "review_t1_matrix.yaml").read_text())
BASE = yaml.safe_load((ROOT / "configs" / "us_pca_longconv.yaml").read_text())
WINDOWS = [63, 126, 504]

# thesis_v3 us_pca_longconv_perk_K15 = us_pcaq_K15 winner sobol-187, copied by hand from
# runs/_matrix/thesis_v3/configs/us_pca_longconv_perk_K15.yaml (matrix.hyper.values)
K15_VALUES = {"policy.residual_window": "fixed", "policy.input": "cumulative", "policy.input_scale": 1.99,
              "training.batch_days": 125, "policy.input_normalise": "none", "policy.hidden": 32, "policy.dropout": 0.2,
              "training.epochs": 20, "policy.layers": 1, "training.lr": 0.00428, "training.weight_decay": 0.462,
              "policy.kernel_init": "geom_decay", "policy.lambda_squash": 0.00195}


def spec(matrix: dict, name: str) -> dict:
    return next(s for s in matrix["specs"] if s["name"] == name)


def test_names_and_job_count(tmp_path):
    assert M["name"] == "exp_pca_window"
    assert len(M["specs"]) == 8 and len(M["prep"]) == 4
    jobs = rm.expand(M, None, tmp_path, 2, False, max_jobs=23)
    assert len(jobs) == 44                                   # 4 stage ones + 4 windows x 2 K x 5 seeds
    assert {s["runner"] for s in M["specs"]} == {"pca"}       # PCA + LongConv only: no attention, no OU
    assert {s["config"] for s in M["specs"]} == {"configs/us_pca_longconv.yaml"}
    assert sorted({M["sets"][s["K"]][0] for s in M["specs"]}) == [15, 30]
    assert all(M["sets"][s["seeds"]] == [0, 1, 2, 3, 4] for s in M["specs"])


def test_the_policy_values_are_the_pca_headline_of_each_k():
    assert M["blocks"]["v3_us_pca_K30"] == T1["blocks"]["v3_us_pca_K30"]
    assert M["blocks"]["v3_us_pca_K15"] == K15_VALUES
    assert spec(V3, "us_pca_longconv_perk_K30")["hyper"] == "us_pcaq_K30"
    assert spec(V3, "us_pca_longconv_perk_K15")["hyper"] == "us_pcaq_K15"


@pytest.mark.parametrize("K", [15, 30])
def test_the_baseline_is_thesis_v3s_row(K):
    s, twin = spec(M, f"us_pca_longconv_perk_K{K}"), spec(V3, f"us_pca_longconv_perk_K{K}")
    assert (s["runner"], s["config"], s["after"]) == (twin["runner"], twin["config"], twin["after"]) == \
           ("pca", "configs/us_pca_longconv.yaml", "pca_us")
    assert s["use"] == [f"v3_us_pca_K{K}"] and "set" not in s
    assert M["prep"]["pca_us"] == V3["prep"]["pca_us"]        # same stage one, built on the run machine
    assert BASE["factors"]["cov_window"] == BASE["factors"]["loading_window"] == 252


@pytest.mark.parametrize("L", WINDOWS)
def test_a_window_changes_the_stage_one_only(L):
    stage = yaml.safe_load((ROOT / f"configs/us_pca_stage1_cw{L}.yaml").read_text())
    assert stage["market"] == BASE["market"] and stage["data"] == BASE["data"]
    assert stage["sample"] == BASE["sample"]
    assert {k: v for k, v in stage["factors"].items() if k not in ("cov_window", "loading_window", "out_dir")} == \
           {k: v for k, v in BASE["factors"].items() if k not in ("cov_window", "loading_window", "out_dir")}
    assert stage["factors"]["cov_window"] == stage["factors"]["loading_window"] == L
    out = stage["factors"]["out_dir"]
    assert out == f"data/us/shared/pca_cw{L}" != BASE["factors"]["out_dir"]
    prep = M["prep"][f"pca_us_cw{L}"]
    assert prep["config"] == f"configs/us_pca_stage1_cw{L}.yaml" and prep["done"] == out + "/meta.json"
    block = M["blocks"][f"cw{L}"]
    assert block["factors.out_dir"] == out
    assert block["factors.cov_window"] == block["factors.loading_window"] == L
    assert set(block) - {"factors.out_dir", "factors.cov_window", "factors.loading_window"} == \
           ({"sample.data_start"} if L == 504 else set())
    for K in (15, 30):
        s = spec(M, f"us_pca_longconv_perk_K{K}_cw{L}")
        assert s["use"] == [f"v3_us_pca_K{K}", f"cw{L}"] and s["after"] == f"pca_us_cw{L}" and "set" not in s


@pytest.mark.parametrize("L,first", [(63, 1990), (126, 1990), (252, 1990), (504, 1991)])
def test_training_windows(L, first):
    """Data begin in January 1989, so a 504-day PCA has its first date at the end of 1990: only that window's 1998
    model trains on 7 years (1991-1997). Every later year, and every year of the other windows, trains on 8."""
    name = "us_pca_longconv_perk_K30" + ("" if L == 252 else f"_cw{L}")
    cfg = rm.resolve(spec(M, name), M)
    assert window_start(cfg, 1998) == pd.Timestamp(first, 1, 1)
    assert window_start(cfg, 1999) == pd.Timestamp(1991, 1, 1)
    assert window_start(cfg, 2021) == pd.Timestamp(2013, 1, 1)
