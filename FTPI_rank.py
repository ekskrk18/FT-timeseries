import re
from pathlib import Path
import numpy as np
import pandas as pd

# =========================
# USER SETTINGS
# =========================
SMAP_DIR = Path(
    r"E:\20260206\00 KONKUK\02 Papers\01 SCIE\26th F-T Damage (Timeseries)\python\output_smap_l4_sm_temp_100d_to_10d_2perday"
)
SMAP_PATTERN = "event_*_SMAP_L4_SPL4SMGP*.csv"

OUT_DIR = Path(
    r"E:\20260206\00 KONKUK\02 Papers\01 SCIE\26th F-T Damage (Timeseries)\python\ftpi_peak_ranks_36cases"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 36 cases = 2(SM) × 3(window) × 6(layer)
I_WINDOWS = [30, 60, 90]
LAYERS = [1, 2, 3, 4, 5, 6]

# 사고 전 peak 구간 (days)
PRE_PEAK_DAYS = 7

# FT-Shock 결합 방식: "weighted_sum" 또는 "product"
FTSHOCK_MODE = "weighted_sum"

# optional: surface_temp smoothing before 0°C crossings
SMOOTH_TEMP_FOR_FTSHOCK = False
SMOOTH_SPAN = 3


# =========================
# helpers
# =========================
def infer_event_id_from_filename(p: Path) -> int:
    m = re.search(r"event_(\d+)", p.name)
    if not m:
        raise ValueError(f"이벤트 id 파싱 실패: {p.name}")
    return int(m.group(1))


def to_kst_naive(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Seoul").tz_localize(None)
    return ts


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu = np.nanmean(s.values)
    sd = np.nanstd(s.values)
    if not np.isfinite(sd) or sd == 0:
        return s * 0.0
    return (s - mu) / sd


def estimate_dt_hours(df: pd.DataFrame) -> float:
    dt = df["date"].diff().dt.total_seconds() / 3600.0
    dt_hours = float(np.nanmedian(dt.values))
    if not np.isfinite(dt_hours) or dt_hours <= 0:
        dt_hours = 12.0  # SMAP 2/day fallback
    return dt_hours


def rolling_days(series: pd.Series, days: int, dt_hours: float):
    n = int(round(days * 24.0 / dt_hours))
    n = max(n, 2)
    return series.rolling(window=n, min_periods=max(2, n // 3))


def load_smap_event_csv(path: Path) -> tuple[int, pd.Timestamp, pd.DataFrame]:
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = {
        "datetime_kst",
        "event_time_kst",
        "sm_surface",
        "sm_rootzone",
        "surface_temp",
        "soil_temp_layer1",
        "soil_temp_layer2",
        "soil_temp_layer3",
        "soil_temp_layer4",
        "soil_temp_layer5",
        "soil_temp_layer6",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}에 필요한 컬럼이 없습니다. 누락: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["datetime_kst"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    event_time = pd.to_datetime(df["event_time_kst"].iloc[0], errors="coerce")
    if pd.isna(event_time):
        raise ValueError(f"{path.name}: event_time_kst 파싱 실패")
    event_time = to_kst_naive(event_time)

    # K -> °C
    for c in ["surface_temp"] + [f"soil_temp_layer{k}" for k in range(1, 7)]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c + "_C"] = df[c] - 273.15

    # SM numeric
    df["sm_surface"] = pd.to_numeric(df["sm_surface"], errors="coerce")
    df["sm_rootzone"] = pd.to_numeric(df["sm_rootzone"], errors="coerce")

    # TS base: surface - layer_j
    for j in LAYERS:
        df[f"TSbase_L{j}"] = df["surface_temp_C"] - df[f"soil_temp_layer{j}_C"]

    eid = int(df["event_id"].iloc[0]) if "event_id" in df.columns else infer_event_id_from_filename(path)
    return eid, event_time, df


def compute_ftshock(df: pd.DataFrame, i_days: int, dt_hours: float) -> pd.Series:
    """
    FT-Shock_i:
      - cycle_count: 0°C 교차 횟수
      - amplitude: 교차 시 |ΔT|
      - thawing_rate: 음->양 전환 시 ΔT/dt
    i-day rolling sum을 만들고, 결합(weighted_sum or product)
    """
    t = df["surface_temp_C"].copy()
    if SMOOTH_TEMP_FOR_FTSHOCK:
        t = t.rolling(SMOOTH_SPAN, min_periods=1).mean()

    t_prev = t.shift(1)

    cross_up = (t_prev <= 0) & (t > 0)
    cross_dn = (t_prev >= 0) & (t < 0)
    cross_any = cross_up | cross_dn

    cycle = cross_any.astype(float)

    amp = (t - t_prev).abs().where(cross_any, 0.0)

    thaw_rate = ((t - t_prev) / dt_hours).where(cross_up, 0.0)

    r_cycle = rolling_days(cycle, i_days, dt_hours).sum()
    r_amp = rolling_days(amp, i_days, dt_hours).sum()
    r_thaw = rolling_days(thaw_rate, i_days, dt_hours).sum()

    if FTSHOCK_MODE == "product":
        eps = 1e-6
        raw = (r_cycle + eps) * (r_amp + eps) * (r_thaw + eps)
    else:
        raw = zscore(r_cycle) + zscore(r_amp) + zscore(r_thaw)

    return raw


def compute_ftpi_36cases(df: pd.DataFrame) -> pd.DataFrame:
    """
    columns: date + FTPI__SM(Surface/RootZone)__W(30/60/90)__L1..L6  (36개)
    """
    dt_hours = estimate_dt_hours(df)
    out = pd.DataFrame({"date": df["date"]})

    for sm_tag, sm_col in [("SurfaceSM", "sm_surface"), ("RootZoneSM", "sm_rootzone")]:
        for w in I_WINDOWS:
            sm_i = rolling_days(df[sm_col], w, dt_hours).mean()
            ftshock_i = compute_ftshock(df, w, dt_hours)

            # component-wise standardization
            sm_z = zscore(sm_i)
            t_z = zscore(ftshock_i)

            for j in LAYERS:
                ts_i_j = rolling_days(df[f"TSbase_L{j}"], w, dt_hours).mean()
                ts_z = zscore(ts_i_j)

                ftpi = (sm_z + ts_z + t_z) / 3.0
                col = f"FTPI__{sm_tag}__W{w:02d}__L{j}"
                out[col] = ftpi

    return out


def rank_by_pre7d_peak(eid: int, event_time: pd.Timestamp, ftpi_wide: pd.DataFrame) -> pd.DataFrame:
    """
    사고시점 이전 PRE_PEAK_DAYS 구간에서 각 case별 peak(max) 구하고 rank 산정
    기본 구간: [event_time - 7d, event_time)  (event_time 포함 X)
    """
    # time window
    end = pd.Timestamp(event_time)  # naive KST
    start = end - pd.Timedelta(days=PRE_PEAK_DAYS)

    # ftpi_wide['date'] might be tz-naive already; make sure
    t = pd.to_datetime(ftpi_wide["date"], errors="coerce")
    t = t.apply(to_kst_naive)
    ftpi_wide = ftpi_wide.copy()
    ftpi_wide["date_kst"] = t

    mask = (ftpi_wide["date_kst"] >= start) & (ftpi_wide["date_kst"] < end)
    sub = ftpi_wide.loc[mask].copy()

    case_cols = [c for c in ftpi_wide.columns if c.startswith("FTPI__")]

    rows = []
    for c in case_cols:
        peak = pd.to_numeric(sub[c], errors="coerce").max()
        rows.append({"event_id": eid, "case": c, "peak_pre7d": peak})

    res = pd.DataFrame(rows)

    # rank: 큰 peak가 1
    res["rank"] = res["peak_pre7d"].rank(ascending=False, method="min")

    # 정렬
    res = res.sort_values(["rank", "case"]).reset_index(drop=True)

    # 메타 정보
    res["window_start_kst"] = start
    res["window_end_kst"] = end  # end is event_time
    return res


# =========================
# main
# =========================
def main():
    files = sorted(SMAP_DIR.glob(SMAP_PATTERN))
    if not files:
        raise FileNotFoundError(f"SMAP 파일을 찾지 못했습니다: {SMAP_DIR} / pattern={SMAP_PATTERN}")

    all_events = []

    for p in files:
        eid, event_time, df = load_smap_event_csv(p)

        ftpi_wide = compute_ftpi_36cases(df)
        rank_df = rank_by_pre7d_peak(eid, event_time, ftpi_wide)

        out_csv = OUT_DIR / f"event_{eid:02d}_FTPI_36cases_rank_by_pre{PRE_PEAK_DAYS}d_peak.csv"
        rank_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[OK] saved: {out_csv}")

        all_events.append(rank_df)

    # combined
    combined = pd.concat(all_events, ignore_index=True)
    combined_out = OUT_DIR / f"ALL_events_FTPI_36cases_rank_by_pre{PRE_PEAK_DAYS}d_peak.csv"
    combined.to_csv(combined_out, index=False, encoding="utf-8-sig")
    print(f"[DONE] saved combined: {combined_out}")


if __name__ == "__main__":
    main()