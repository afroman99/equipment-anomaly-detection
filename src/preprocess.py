"""MetroPT-3 데이터 로딩·정제 함수."""

from pathlib import Path

import pandas as pd

ANALOG_COLS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]
DIGITAL_COLS = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]

# 운영사 고장 보고서(공기 누설 4건). 평가에만 쓰고 지표 정의·임계값에는 쓰지 않는다.
FAILURES = pd.DataFrame(
    {
        "start": pd.to_datetime(
            [
                "2020-04-18 00:00",
                "2020-05-29 23:30",
                "2020-06-05 10:00",
                "2020-07-15 14:30",
            ]
        ),
        "end": pd.to_datetime(
            [
                "2020-04-18 23:59",
                "2020-05-30 06:00",
                "2020-06-07 14:30",
                "2020-07-15 19:00",
            ]
        ),
        # 2번 정비일은 원문 "30Apr 12:00"의 오기로 보고 5/30으로 둔다. 1번은 정비 기록 없음.
        "maintenance": pd.to_datetime(
            [None, "2020-05-30 12:00", "2020-06-08 16:00", "2020-07-16 00:00"]
        ),
    },
    index=pd.Index([1, 2, 3, 4], name="failure_id"),
)


# 이름 뜻: load(불러오기) + metropt3(데이터셋 이름) → 원본 CSV를 읽어 분석용 형태로 만든다
def load_metropt3(path: str | Path) -> pd.DataFrame:
    """원본 CSV를 읽어 timestamp 파싱, 이름 없는 인덱스 열 제거, 디지털 신호를 int8로 바꿔 반환."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.drop(columns=["Unnamed: 0"])
    df[DIGITAL_COLS] = df[DIGITAL_COLS].astype("int8")
    return df


# 이름 뜻: find(찾기) + gaps(공백) → 기록이 끊긴 시간 공백을 찾는다
def find_gaps(ts: pd.Series, min_gap_s: float = 60) -> pd.DataFrame:
    """연속된 두 기록 사이 간격이 min_gap_s초를 넘는 구간(결측 구간)을 시작·끝·길이(시간)로 반환."""
    ts = ts.sort_values().reset_index(drop=True)
    dt = ts.diff().dt.total_seconds()
    mask = dt > min_gap_s
    return pd.DataFrame(
        {
            "start": ts.shift()[mask].values,
            "end": ts[mask].values,
            "gap_h": dt[mask].values / 3600,
        }
    )


# 이름 뜻: gaps(공백) + in_window(창 안의) → 지정한 기간과 겹치는 시간 공백만 고른다
def gaps_in_window(
    gaps: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> pd.DataFrame:
    """find_gaps 결과 중 [start, end] 구간과 겹치는 결측 구간만 반환."""
    return gaps[
        (gaps["end"] >= pd.Timestamp(start)) & (gaps["start"] <= pd.Timestamp(end))
    ]
