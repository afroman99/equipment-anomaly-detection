"""src/health.py 검증 (작은 합성 데이터)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.health import change_points, fit_baseline, leak_index, maintenance_effect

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


# ---- change_points / maintenance_effect ----
NOEXC = pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])})


def _series(vals, start="2020-03-01") -> pd.Series:
    return pd.Series(np.asarray(vals, dtype=float), index=pd.date_range(start, periods=len(vals), freq="D"))


def _noisy(n, level, seed, sd=0.1):
    return level + np.random.default_rng(seed).normal(0, sd, n)


def test_change_points_step():
    s = _series(np.r_[_noisy(40, 1.0, 1), _noisy(40, 2.0, 2)])
    out = change_points(s)
    assert len(out) == 2 and out.index.name == "구간"
    assert abs((out.loc[1, "시작"] - s.index[40]).days) <= 1
    assert out["일수"].sum() == 80
    assert out.loc[0, "끝"] < out.loc[1, "시작"]


def test_change_points_constant_one_segment_and_attrs():
    s = _series(_noisy(60, 1.0, 3))
    out = change_points(s)
    assert len(out) == 1 and out.loc[0, "일수"] == 60
    assert out.attrs["sigma"] > 0
    assert np.isclose(out.attrs["pen"], 2 * out.attrs["sigma"] ** 2 * np.log(60))
    out2 = change_points(s, pen_scale=2.0)
    assert np.isclose(out2.attrs["pen"], 2 * out.attrs["pen"])
    assert change_points(s, pen=5.0).attrs["pen"] == 5.0


def test_change_points_short_and_empty():
    assert len(change_points(_series([1.0, 2.0, 3.0]))) == 1
    assert len(change_points(_series([]))) == 0
    assert len(change_points(_series([np.nan] * 5))) == 0


def test_change_points_nan_dropped_and_input_unchanged():
    s = _series(np.r_[_noisy(30, 1.0, 4), _noisy(30, 3.0, 5)])
    s.iloc[10] = np.nan
    before = s.copy()
    out = change_points(s)
    assert out["일수"].sum() == 59
    pd.testing.assert_series_equal(s, before)


def test_effect_drop_and_rise():
    base_s = _series(_noisy(40, 2.0, 8, 0.05), start="2020-01-01")
    s = pd.concat([base_s, _series(np.r_[np.full(10, 2.0), np.full(10, 1.0)], start="2020-03-01")])
    mask = pd.Series(s.index < "2020-02-15", index=s.index)
    maint = pd.Series([pd.Timestamp("2020-03-11 08:00")])
    out, floor = maintenance_effect(s, maint, NOEXC, mask, n_boot=200)
    assert out.index.name == "정비" and list(out.index) == [1]
    assert out.loc[1, "판정"] == "효과 있음" and np.isclose(out.loc[1, "변화율"], -0.5)
    assert out.loc[1, "직전_일수"] == 7 and out.loc[1, "직후_일수"] == 7
    assert out.loc[1, "변화율_95%_하"] <= -0.5 <= out.loc[1, "변화율_95%_상"]
    assert out.loc[1, "하한"] == floor
    up = s.copy()
    up[up.index >= "2020-03-11"] = 4.0
    out2, _ = maintenance_effect(up, maint, NOEXC, mask, n_boot=200)
    assert out2.loc[1, "판정"] == "효과 없음" and out2.loc[1, "변화율"] > 0


def test_effect_too_few_days_and_windows_stop_at_neighbors():
    s = _series(np.r_[np.full(10, 2.0), np.full(10, 1.0)])
    mask = pd.Series(False, index=s.index)
    maint = pd.Index([pd.Timestamp("2020-03-06 10:00"), pd.Timestamp("2020-03-11 10:00")])
    out, floor = maintenance_effect(s, maint, NOEXC, mask, n_boot=50)
    assert np.isnan(floor)
    # 정비 1: 직전 5일(3/1~3/5), 직후 4일(3/7~3/10)
    assert out.loc[1, "직전_일수"] == 5 and out.loc[1, "직후_일수"] == 4
    assert out.loc[1, "직후_끝"] == pd.Timestamp("2020-03-10")
    # 정비 2: 직전은 3/7~3/10, 이전 정비일(3/6)을 넘지 않음
    assert out.loc[2, "직전_시작"] == pd.Timestamp("2020-03-07")
    assert out.loc[2, "직후_일수"] == 7
    maint2 = pd.Index([pd.Timestamp("2020-03-06 10:00"), pd.Timestamp("2020-03-09 10:00")])
    out2, _ = maintenance_effect(s, maint2, NOEXC, mask, n_boot=50)
    assert out2.loc[1, "판정"] == "효과 없음" or out2.loc[1, "판정"] == "판정 불가"
    assert out2.loc[2, "직전_일수"] == 2 and out2.loc[2, "판정"] == "판정 불가"
    assert np.isnan(out2.loc[2, "변화율"]) and np.isnan(out2.loc[2, "변화율_95%_하"])


def test_effect_excluded_days_skipped_and_maint_day_excluded():
    s = _series(np.arange(1.0, 21.0))  # 3/1=1 ... 3/20=20
    mask = pd.Series(False, index=s.index)
    exc = pd.DataFrame({"start": [pd.Timestamp("2020-03-08 05:00")], "end": [pd.Timestamp("2020-03-09 01:00")]})
    maint = pd.Index([pd.Timestamp("2020-03-10 12:00")])
    out, _ = maintenance_effect(s, maint, exc, mask, n_boot=50)
    # 직전: 3/8, 3/9 제외 → 3/1~3/7 (7일), 직후: 3/11~3/17
    assert out.loc[1, "직전_시작"] == pd.Timestamp("2020-03-01")
    assert out.loc[1, "직전_끝"] == pd.Timestamp("2020-03-07")
    assert out.loc[1, "직후_시작"] == pd.Timestamp("2020-03-11")
    assert out.loc[1, "직후_끝"] == pd.Timestamp("2020-03-17")
    assert np.isclose(out.loc[1, "변화율"], 14.0 / 4.0 - 1)


def test_effect_record_days_skip_nan():
    s = _series(np.arange(1.0, 21.0))
    s.iloc[[7, 8]] = np.nan  # 3/8, 3/9는 기록 없음
    mask = pd.Series(False, index=s.index)
    maint = pd.Index([pd.Timestamp("2020-03-12 12:00")])
    out, _ = maintenance_effect(s, maint, NOEXC, mask, n_boot=50)
    # 직전 7 판정일: 3/3~3/7, 3/10, 3/11 (기록 없는 3/8, 3/9는 세지 않음)
    assert out.loc[1, "직전_일수"] == 7 and out.loc[1, "직전_시작"] == pd.Timestamp("2020-03-03")


def test_effect_floor_known_base():
    # 기준 30일: 앞 절반 1.0, 뒤 절반 2.0 계단. window=3
    v = np.r_[np.full(15, 1.0), np.full(15, 2.0)]
    s = _series(v, start="2020-02-01")
    mask = pd.Series(True, index=s.index)
    maint = pd.Index([pd.Timestamp("2020-03-01 00:00")])
    _, floor = maintenance_effect(s, maint, NOEXC, mask, window=3, n_boot=10)
    rates = [np.median(v[i + 1 : i + 4]) / np.median(v[i - 3 : i]) - 1 for i in range(3, 27)]
    assert np.isclose(floor, np.percentile(rates, 2.5))
    assert np.isclose(floor, 0.0)  # 계단은 올라가기만 하므로 최솟값 0


def test_effect_inputs_not_mutated():
    s = _series(np.r_[np.full(10, 2.0), np.full(10, 1.0)])
    mask = pd.Series(s.index < "2020-03-05", index=s.index)
    maint = pd.Series([pd.Timestamp("2020-03-11 10:00")])
    exc = pd.DataFrame({"start": [pd.Timestamp("2020-03-02")], "end": [pd.Timestamp("2020-03-03")]})
    s0, m0, mt0, e0 = s.copy(), mask.copy(), maint.copy(), exc.copy()
    maintenance_effect(s, maint, exc, mask, n_boot=20)
    pd.testing.assert_series_equal(s, s0)
    pd.testing.assert_series_equal(mask, m0)
    pd.testing.assert_series_equal(maint, mt0)
    pd.testing.assert_frame_equal(exc, e0)
