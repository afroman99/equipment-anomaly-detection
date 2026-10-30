"""누설 상태 지수: 기준 구간 대비 방향 보정 마할라노비스 거리."""

import numpy as np
import pandas as pd
import ruptures as rpt
from scipy.stats import chi2
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 이름 뜻: fit(맞추다) + baseline(기준) → 기준 구간 행으로 평균 벡터와 공분산 행렬을 구한다
def fit_baseline(
    daily: pd.DataFrame,
    cols: list[str],
    base_mask: pd.Series,
    robust: bool = False,
    random_state: int = 0,
) -> tuple[pd.Series, pd.DataFrame]:
    """base_mask가 True이고 cols가 모두 NaN이 아닌 행으로 (μ, Σ)를 구한다.

    μ는 cols를 index로 하는 Series, Σ는 cols x cols DataFrame. daily는 바꾸지 않는다.
    robust=False: 표본 평균과 np.cov(ddof=1). robust=True: sklearn MinCovDet(random_state)의
    location_/covariance_. 기준 행이 cols 개수 + 1개 미만이면 ValueError.
    """
    x = daily.loc[np.asarray(base_mask, dtype=bool), cols].dropna()
    if len(x) < len(cols) + 1:
        raise ValueError(f"기준 행이 부족하다: {len(x)}행 (필요 {len(cols) + 1}행 이상)")
    v = x.to_numpy(dtype=float)
    if robust:
        mcd = MinCovDet(random_state=random_state).fit(v)
        mu, cov = mcd.location_, mcd.covariance_
    else:
        mu, cov = v.mean(axis=0), np.cov(v, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    return pd.Series(mu, index=cols), pd.DataFrame(cov, index=cols, columns=cols)


# 이름 뜻: leak(누설) + index(지수) → 기준 구간 대비 방향 보정 마할라노비스 거리와 기여도를 계산한다
def leak_index(
    daily: pd.DataFrame,
    cols: list[str],
    base_mask: pd.Series,
    worse: dict[str, int],
    robust: bool = False,
    random_state: int = 0,
) -> pd.DataFrame:
    """일별 지표 daily의 cols를 기준 구간(base_mask) 대비 누설 상태 지수로 바꾼다. daily는 바꾸지 않는다.

    worse[col] = +1(클수록 나쁨) / -1(작을수록 나쁨). cols에 없는 키가 있으면 KeyError(col 이름 포함).
    (μ, Σ)는 fit_baseline으로 구한다. 역행렬은 np.linalg.pinv(유사역행렬)를 써서
    Σ가 특이(예: 기준 구간에서 한 지표가 상수)해도 계산이 깨지지 않는다.
    d = x - μ, 방향 보정 e = d * 부호(양수 = 나쁜 쪽). 출력 컬럼(순서 고정):
    - D2 = dᵀ Σ⁻¹ d (양쪽 방향 마할라노비스 거리 제곱)
    - D2_나쁜쪽 = d_wᵀ Σ⁻¹ d_w. d_w는 e_i <= 0(좋은 쪽) 성분을 0으로 만든 d (나쁜 쪽 이탈만 반영)
    - 방향점수 = e_i / sqrt(Σ_ii)의 지표 평균 (양수 = 평균적으로 나쁜 쪽)
    - p_나쁜쪽 = D2_나쁜쪽의 카이제곱 생존함수(df = len(cols)). 근사 참고값일 뿐 검정 p값으로 쓰지 않는다.
      (일별 값의 자기상관, 비정규성, 한쪽 절단 때문에 분포 가정이 맞지 않는다)
    - 기여_{col} = d_w,i * (Σ⁻¹ d_w)_i. 합이 D2_나쁜쪽과 같고, 지표 간 상관 때문에 개별 값은 음수일 수 있다.
    cols에 NaN이 있는 행은 모든 출력이 NaN. 출력 index는 daily.index.
    """
    for c in cols:
        if c not in worse:
            raise KeyError(f"worse에 {c!r} 방향이 없다")
    mu, cov = fit_baseline(daily, cols, base_mask, robust, random_state)
    prec = np.linalg.pinv(cov.to_numpy())  # 유사역행렬
    sign = np.array([worse[c] for c in cols], dtype=float)
    sd = np.sqrt(np.diag(cov.to_numpy()))

    x = daily[cols].to_numpy(dtype=float)
    ok = ~np.isnan(x).any(axis=1)
    d = np.where(ok[:, None], x - mu.to_numpy(), 0.0)  # NaN 행은 0으로 두고 마지막에 NaN 처리
    e = d * sign
    d_w = np.where(e > 0, d, 0.0)
    pd_w = d_w @ prec  # (Σ⁻¹ d_w)ᵀ, Σ는 대칭
    contrib = d_w * pd_w
    d2 = np.einsum("ij,jk,ik->i", d, prec, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (e / sd).mean(axis=1)  # sd가 0인 지표는 inf/NaN이 된다
    d2_w = contrib.sum(axis=1)

    out = pd.DataFrame(
        {
            "D2": d2,
            "D2_나쁜쪽": d2_w,
            "방향점수": score,
            "p_나쁜쪽": chi2.sf(d2_w, df=len(cols)),
            **{f"기여_{c}": contrib[:, i] for i, c in enumerate(cols)},
        },
        index=daily.index,
    )
    out[~ok] = np.nan
    return out


# 이름 뜻: change(바뀜) + points(점) → 일별 시계열에서 수준이 바뀌는 날을 찾아 구간표로 돌려준다
def change_points(
    s: pd.Series,
    pen: float | None = None,
    pen_scale: float = 1.0,
    model: str = "l2",
    min_size: int = 5,
) -> pd.DataFrame:
    """일별 시계열 s(DatetimeIndex)를 ruptures.Pelt로 구간으로 나눠 구간표를 반환한다. s는 바꾸지 않는다.

    NaN은 먼저 버리고 index 순으로 정렬한다. 잡음 σ는 1차 차분에서 구한다:
    σ = 1.4826 * median(|diff - median(diff)|) / sqrt(2) (차분 분산 = 2σ²이므로 sqrt(2)로 나눈다).
    pen이 None이면 pen = pen_scale * 2 * σ² * log(n) (n = NaN 아닌 점 수).
    l2 비용에 대한 BIC형 벌점이다. 구간 하나를 더 만들 때 잔차제곱합이 이만큼 줄어야 한다.
    점이 2*min_size개 미만이면 나누지 않고 구간 하나(점이 없으면 빈 표)를 반환한다.
    출력 index "구간" = 0..k-1, 컬럼: 시작(첫 날), 끝(마지막 날), 일수(점 수), 중앙값, 평균.
    out.attrs["pen"], out.attrs["sigma"]에 쓴 벌점과 σ를 담는다 (σ를 못 구하면 NaN).
    """
    x = s.dropna().sort_index()
    n = len(x)
    v = x.to_numpy(dtype=float)
    dv = np.diff(v)
    sigma = 1.4826 * np.median(np.abs(dv - np.median(dv))) / np.sqrt(2) if len(dv) else np.nan
    if pen is None:
        pen = pen_scale * 2 * sigma**2 * np.log(n) if n > 1 else np.nan
    if n < 2 * min_size:
        ends = [n] if n else []
    else:
        algo = rpt.Pelt(model=model, min_size=min_size, jump=1).fit(v)
        ends = algo.predict(pen=pen)  # 각 구간의 끝 위치(제외), 마지막은 n
    starts = [0] + ends[:-1]
    rows = []
    for a, b in zip(starts, ends):
        seg = x.iloc[a:b]
        rows.append(
            {
                "시작": seg.index[0],
                "끝": seg.index[-1],
                "일수": len(seg),
                "중앙값": float(seg.median()),
                "평균": float(seg.mean()),
            }
        )
    out = pd.DataFrame(rows, columns=["시작", "끝", "일수", "중앙값", "평균"])
    out.index.name = "구간"
    out.attrs["pen"] = float(pen)
    out.attrs["sigma"] = float(sigma)
    return out


# 이름 뜻: maintenance(정비) + effect(효과) → 정비 전후 일별 지수 창을 비교해 변화율과 판정을 낸다
def maintenance_effect(
    s: pd.Series,
    maint: pd.Series | pd.Index,
    exclude: pd.DataFrame,
    base_mask: pd.Series,
    window: int = 7,
    min_days: int = 4,
    n_boot: int = 2000,
    random_state: int = 0,
) -> tuple[pd.DataFrame, float]:
    """정비 시각마다 직전·직후 판정일 창의 중앙값을 비교한 표와 자연 변동 하한을 반환한다. 입력은 바꾸지 않는다.

    docs/01_문제정의.md 1.5 'C의 설계'에 미리 적은 규칙을 따른다.
    - 판정일 = s가 NaN이 아닌 날. 정비 당일(floor("D"))은 직전·직후 창 어디에도 넣지 않는다.
    - exclude(start, end 컬럼)의 [start.floor("D"), end.floor("D")]에 걸친 날은 뺀다.
    - 직전 창 = 정비일 앞 판정일 중 뒤에서 window개, 이전 정비일 뒤로만. 직후 창 = 정비일 뒤 앞에서 window개,
      다음 정비일 앞으로만. 경계를 넘어 찾지 않고 있는 만큼만 센다.
    - 변화율 = median(직후) / median(직전) - 1. 신뢰구간 = 직전·직후를 따로 복원추출(n_boot회)한
      변화율의 2.5, 97.5 분위수.
    - 하한: base_mask가 True인 판정일만 이어 붙여, 각 날 d의 앞 window개와 뒤 window개(d 제외)가
      모두 있는 d의 변화율 2.5% 분위수. 그런 d가 없으면 NaN.
    - 판정: 창 하나라도 min_days 미만이면 "판정 불가"(변화율·신뢰구간 NaN).
      변화율 < 0 이고 변화율 < 하한이면 "효과 있음", 그 밖은 "효과 없음".
    출력 index "정비" = 1..K. 두 번째 반환값은 하한(float).
    """
    x = s.dropna()
    bm = pd.Series(np.asarray(base_mask, dtype=bool), index=s.index)
    base = x[bm.loc[x.index]]

    # 하한: 기준 판정일 각각의 전후 window일 변화율 분포의 2.5% 분위수
    bv = base.to_numpy(dtype=float)
    rates = [
        np.median(bv[i + 1 : i + 1 + window]) / np.median(bv[i - window : i]) - 1
        for i in range(window, len(bv) - window)
    ]
    floor = float(np.percentile(rates, 2.5)) if rates else float("nan")

    # 고장 보고 기간에 걸친 날은 판정일에서 뺀다
    days = x.index.floor("D")
    keep = np.ones(len(x), dtype=bool)
    for st, en in zip(exclude["start"], exclude["end"]):
        keep &= ~((days >= st.floor("D")) & (days <= en.floor("D")))
    xv = x[keep]
    xd = xv.index.floor("D")

    mt = pd.DatetimeIndex(maint).sort_values()
    md = mt.floor("D")
    rng = np.random.default_rng(random_state)
    rows = []
    for k, m in enumerate(md):
        lo = md[k - 1] if k > 0 else None
        hi = md[k + 1] if k + 1 < len(md) else None
        pre_m = xd < m
        if lo is not None:
            pre_m &= xd > lo
        post_m = xd > m
        if hi is not None:
            post_m &= xd < hi
        pre = xv[pre_m].iloc[-window:]
        post = xv[post_m].iloc[:window]
        pre_med = float(pre.median()) if len(pre) else float("nan")
        post_med = float(post.median()) if len(post) else float("nan")
        ok = len(pre) >= min_days and len(post) >= min_days
        if ok:
            rate = post_med / pre_med - 1
            pv, qv = pre.to_numpy(dtype=float), post.to_numpy(dtype=float)
            boot = np.array(
                [
                    np.median(rng.choice(qv, len(qv))) / np.median(rng.choice(pv, len(pv))) - 1
                    for _ in range(n_boot)
                ]
            )
            lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5])
            verdict = "효과 있음" if rate < 0 and rate < floor else "효과 없음"
        else:
            rate = lo_ci = hi_ci = float("nan")
            verdict = "판정 불가"
        rows.append(
            {
                "정비_시각": mt[k],
                "직전_시작": pre.index[0] if len(pre) else pd.NaT,
                "직전_끝": pre.index[-1] if len(pre) else pd.NaT,
                "직전_일수": len(pre),
                "직전_중앙값": pre_med,
                "직후_시작": post.index[0] if len(post) else pd.NaT,
                "직후_끝": post.index[-1] if len(post) else pd.NaT,
                "직후_일수": len(post),
                "직후_중앙값": post_med,
                "변화율": rate,
                "변화율_95%_하": lo_ci,
                "변화율_95%_상": hi_ci,
                "하한": floor,
                "판정": verdict,
            }
        )
    cols = ["정비_시각", "직전_시작", "직전_끝", "직전_일수", "직전_중앙값", "직후_시작", "직후_끝",
            "직후_일수", "직후_중앙값", "변화율", "변화율_95%_하", "변화율_95%_상", "하한", "판정"]
    out = pd.DataFrame(rows, columns=cols)
    out.index = pd.RangeIndex(1, len(out) + 1, name="정비")
    return out, floor


# 이름 뜻: cycle(주기) + anomaly(이상) + scores(점수들) → 주기 표 각 행의 이상 점수를 교차 적합으로 계산한다
def cycle_anomaly_scores(
    ct: pd.DataFrame,
    feature_cols: list[str],
    train_fold: pd.Series,
    model: str = "iforest",
    random_state: int = 42,
) -> pd.DataFrame:
    """주기 표 ct(행 = 주기)의 feature_cols로 주기별 이상 점수(클수록 이상)를 구한다. 입력은 바꾸지 않는다.

    train_fold: ct와 같은 길이의 Series. 학습 주기는 fold 번호(0, 1, ...), 학습에 안 쓰는 주기는 NaN.
    전처리: SimpleImputer(median, add_indicator=True) -> StandardScaler (학습 fold에만 맞춘다).
    - model="iforest": IsolationForest(300그루). 점수 = -score_samples.
    - model="autoencoder": 전처리 후 Z를 MLPRegressor((6,3,6), tanh, early stopping)로 Z -> Z 학습.
      점수 = 재구성 오차 제곱의 Z 전체 컬럼 평균(표준화 공간, 결측 표시 컬럼 포함).
      추가 컬럼 "오차_{col}" = feature_cols 각각의 재구성 오차 제곱 (모두 결측인 컬럼은 NaN).
    교차 적합: fold k 주기는 fold k를 뺀 학습 주기로 학습한 모델이 점수를 매긴다.
    NaN 주기는 fold별 모델 점수의 평균. fold가 1개뿐이면 ValueError.
    feature_cols가 ct에 없으면 KeyError. feature_cols가 모두 NaN인 행은 모든 출력이 NaN.
    출력 index = ct.index, 컬럼: "점수" (+ autoencoder면 "오차_{col}"들).
    """
    missing = [c for c in feature_cols if c not in ct.columns]
    if missing:
        raise KeyError(f"ct에 없는 피처: {missing}")
    if model not in ("iforest", "autoencoder"):
        raise ValueError(f"model은 'iforest' 또는 'autoencoder'여야 한다: {model!r}")
    if len(train_fold) != len(ct):
        raise ValueError(f"train_fold 길이 {len(train_fold)} != ct 길이 {len(ct)}")

    fold = train_fold.to_numpy(dtype=float)
    fold_ids = np.unique(fold[~np.isnan(fold)])
    if len(fold_ids) < 2:
        raise ValueError(f"교차 적합에는 fold가 2개 이상 필요하다: {len(fold_ids)}개")

    x = ct[feature_cols].to_numpy(dtype=float)
    nf = len(feature_cols)
    ncol = 1 + (nf if model == "autoencoder" else 0)

    def _score_with(train_x: np.ndarray) -> np.ndarray:
        """train_x로 모델을 맞추고 x 전체의 (행 수, ncol) 점수 행렬을 반환한다."""
        pre = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        if model == "iforest":
            pipe = Pipeline(
                [*pre.steps, ("model", IsolationForest(n_estimators=300, random_state=random_state))]
            )
            pipe.fit(train_x)
            return (-pipe.score_samples(x))[:, None]
        z_train = pre.fit_transform(train_x)
        ae = MLPRegressor(
            hidden_layer_sizes=(6, 3, 6),
            activation="tanh",
            early_stopping=True,
            max_iter=2000,
            random_state=random_state,
        ).fit(z_train, z_train)
        z = pre.transform(x)
        err = (z - ae.predict(z)) ** 2
        # 전부 결측인 피처는 imputer가 버리므로 남은 피처만 앞쪽 컬럼에 대응한다 (그 뒤는 결측 표시 컬럼)
        kept = ~np.isnan(pre.named_steps["imputer"].statistics_)
        per_feat = np.full((len(x), nf), np.nan)
        per_feat[:, kept] = err[:, : kept.sum()]
        return np.column_stack([err.mean(axis=1), per_feat])

    out = np.full((len(x), ncol), np.nan)
    acc = np.zeros((len(x), ncol))
    unused = np.isnan(fold)
    for k in fold_ids:
        res = _score_with(x[(fold != k) & ~unused])
        own = fold == k
        out[own] = res[own]
        acc[unused] += res[unused]
    out[unused] = acc[unused] / len(fold_ids)
    out[np.isnan(x).all(axis=1)] = np.nan

    cols = ["점수"] + ([f"오차_{c}" for c in feature_cols] if model == "autoencoder" else [])
    return pd.DataFrame(out, index=ct.index, columns=cols)


# 이름 뜻: grade(등급) + segments(구간들) → 구간 중앙값으로 등급을 붙이고 날마다 그 날의 등급을 돌려준다
def grade_segments(
    seg: pd.DataFrame,
    s: pd.Series,
    t_normal: float,
    t_maint: float,
) -> tuple[pd.DataFrame, pd.Series]:
    """change_points 결과 seg에 "등급" 컬럼을 붙이고 s의 날별 등급을 반환한다. 입력은 바꾸지 않는다.

    중앙값 <= t_normal → "정상", <= t_maint → "주의", 그 밖 → "정비 필요".
    두 번째 반환: s의 NaN 아닌 날(index 이름 유지)마다 그 날이 속한 구간(시작 <= 날 <= 끝)의 등급
    (object Series). 어느 구간에도 안 속하면 None.
    """
    graded = seg.copy()
    graded["등급"] = np.select(
        [graded["중앙값"] <= t_normal, graded["중앙값"] <= t_maint], ["정상", "주의"], "정비 필요"
    )
    days = s.dropna().index
    g_day = pd.Series([None] * len(days), index=days, dtype=object)
    for _, r in graded.iterrows():
        g_day[(days >= r["시작"]) & (days <= r["끝"])] = r["등급"]
    return graded, g_day
