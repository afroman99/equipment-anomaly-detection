"""src/preprocess.py 검증 (작은 합성 데이터)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocess import clean_metropt3

COLS = ["a", "b"]


def _df() -> pd.DataFrame:
    """20행, 10초 간격. 행 5~11은 a·b가 같은 7행 정지, 행 15만 COMP=0 단발."""
    n = 20
    a = np.arange(n, dtype=float)
    b = a * 2
    a[5:12] = a[5]
    b[5:12] = b[5]
    comp = np.ones(n, dtype=int)
    comp[15] = 0
    ts = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(n) * 10, unit="s")
    return pd.DataFrame({"timestamp": ts, "a": a, "b": b, "COMP": comp})


def _clean(df):
    return clean_metropt3(df, analog_cols=COLS, frozen_min_s=50)


def test_clean_drops_frozen_and_fixes_comp():
    out, rep = _clean(_df())
    assert len(out) == 14  # 정지 6행 제외(직전 실측 행 5는 유지)
    assert 5 in out["a"].values and not out["a"].duplicated().any()
    assert (out["COMP"] == 1).all()


def test_clean_report():
    out, rep = _clean(_df())
    assert rep.index.name == "항목"
    assert list(rep.index) == ["원본", "기록 정지 제외", "COMP 채터링 보정", "결과"]
    assert list(rep.columns) == ["행 수", "비율"]
    assert list(rep["행 수"]) == [20, 6, 1, 14]
    assert np.allclose(rep["비율"], [1, 0.3, 0.05, 0.7])


def test_clean_does_not_mutate_input():
    df = _df()
    before = df.copy()
    _clean(df)
    pd.testing.assert_frame_equal(df, before)


def test_clean_sorts_unsorted_input():
    df = _df().sample(frac=1, random_state=0)
    out, rep = _clean(df)
    assert out["timestamp"].is_monotonic_increasing
    ref, _ = _clean(_df())
    pd.testing.assert_frame_equal(out, ref)


def test_clean_index_is_range_index():
    out, _ = _clean(_df().sample(frac=1, random_state=1))
    assert isinstance(out.index, pd.RangeIndex)
    assert list(out.index) == list(range(len(out)))


def test_clean_empty():
    out, rep = _clean(_df().iloc[:0])
    assert len(out) == 0 and list(rep["행 수"]) == [0, 0, 0, 0]
