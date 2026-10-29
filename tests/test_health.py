"""src/health.py 검증 (작은 합성 데이터)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.health import fit_baseline, leak_index

COLS = ["a", "b"]
WORSE = {"a": 1, "b": 1}


def _daily() -> pd.DataFrame:
    """기준 6행(a·b 독립에 가까운 값) + 평가 3행. a·b 평균 0, 분산 1로 맞춘 기준."""
    a = np.array([1, -1, 1, -1, 0, 0], dtype=float)
    b = np.array([1, 1, -1, -1, 0, 0], dtype=float)
    base = pd.DataFrame({"a": a, "b": b})
    base = (base - base.mean()) / base.std(ddof=1)  # 평균 0, 표준편차 1
    new = pd.DataFrame({"a": [2.0, -2.0, 1.0], "b": [0.0, 0.0, -1.0]})
    df = pd.concat([base, new], ignore_index=True)
    df.index = pd.date_range("2020-01-01", periods=len(df), freq="D", name="day")
    return df


def _mask(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.arange(len(df)) < 6, index=df.index)


def test_fit_baseline_mean_cov():
    df = _daily()
    mu, cov = fit_baseline(df, COLS, _mask(df))
    assert np.allclose(mu, 0) and list(mu.index) == COLS
    assert np.allclose(np.diag(cov), 1) and np.isclose(cov.loc["a", "b"], 0)


def test_leak_index_columns_and_d2_is_squared_z_sum():
    df = _daily()
    out = leak_index(df, COLS, _mask(df), WORSE)
    assert list(out.columns) == ["D2", "D2_나쁜쪽", "방향점수", "p_나쁜쪽", "기여_a", "기여_b"]
    assert out.index.equals(df.index)
    assert np.isclose(out["D2"].iloc[6], 4.0)  # a=2, b=0 -> z^2 합
    assert np.isclose(out["D2"].iloc[8], 2.0)  # a=1, b=-1


def test_leak_index_better_direction_only():
    df = _daily()
    out = leak_index(df, COLS, _mask(df), WORSE)
    r = out.iloc[7]  # a=-2, b=0: 좋은 쪽 이탈
    assert np.isclose(r["D2"], 4.0) and r["D2_나쁜쪽"] == 0
    assert r["방향점수"] < 0
    assert np.isclose(out["D2_나쁜쪽"].iloc[8], 1.0)  # a=1만 나쁜 쪽 (b=-1은 좋은 쪽)


def test_leak_index_contributions_sum():
    df = _daily()
    df.loc[df.index[6], "b"] = 1.0
    out = leak_index(df, COLS, _mask(df), WORSE)
    assert np.allclose(out[["기여_a", "기여_b"]].sum(axis=1), out["D2_나쁜쪽"])


def test_leak_index_worse_sign_flip():
    df = _daily()
    out = leak_index(df, COLS, _mask(df), {"a": -1, "b": 1})
    assert np.isclose(out["D2_나쁜쪽"].iloc[7], 4.0)  # a=-2는 이제 나쁜 쪽
    assert out["D2_나쁜쪽"].iloc[6] == 0
    assert np.isclose(out["방향점수"].iloc[7], 1.0)  # (2/1 + 0)/2


def test_leak_index_nan_rows():
    df = _daily()
    df.loc[df.index[6], "a"] = np.nan
    out = leak_index(df, COLS, _mask(df), WORSE)
    assert out.iloc[6].isna().all()
    assert out.iloc[7].notna().all()
    df.loc[df.index[0], "b"] = np.nan  # 기준 행의 NaN은 적합에서 빠진다
    out2 = leak_index(df, COLS, _mask(df), WORSE)
    assert np.isfinite(out2["D2"].iloc[7])


def test_leak_index_missing_worse_key():
    df = _daily()
    try:
        leak_index(df, COLS, _mask(df), {"a": 1})
    except KeyError as e:
        assert "b" in str(e)
    else:
        raise AssertionError("KeyError가 나야 한다")


def test_leak_index_robust_runs():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(60, 2)), columns=COLS)
    out = leak_index(df, COLS, pd.Series(np.arange(60) < 40), WORSE, robust=True)
    assert np.isfinite(out.to_numpy()).all()


def test_leak_index_does_not_mutate_input():
    df = _daily()
    mask = _mask(df)
    before, mbefore = df.copy(), mask.copy()
    leak_index(df, COLS, mask, WORSE)
    pd.testing.assert_frame_equal(df, before)
    pd.testing.assert_series_equal(mask, mbefore)
