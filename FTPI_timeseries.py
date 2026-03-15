import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# USER SETTINGS
# =========================
SMAP_DIR = Path(
    r"E:\20260206\00 KONKUK\02 Papers\01 SCIE\26th F-T Damage (Timeseries)\python\output_smap_l4_sm_temp_100d_to_10d_2perday"
)
SMAP_PATTERN = "event_*_SMAP_L4_SPL4SMGP*.csv"

OUT_DIR = Path(
    r"E:\20260206\00 KONKUK\02 Papers\01 SCIE\26th F-T Damage (Timeseries)\python\plots_ftpi_12cases_representative"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 대표 조합
SM_GROUPS = [("SurfaceSM", "sm_surface"), ("RootZoneSM", "sm_rootzone")]
DEPTHS = [(1, "L1"), (3, "L3")]  # surface - layer1, surface - layer3
I_WINDOWS = [30, 60, 90]

# FT-Shock 정의 옵션
FTSHOCK_MODE = "weighted_sum"  # "weighted_sum" or "product"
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
        "soil_temp_layer3",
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

    df["date_plot"] = df["date"].apply(to_kst_naive)

    # K -> °C
    for c in ["surface_temp", "soil_temp_layer1", "soil_temp_layer3"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c + "_C"] = df[c] - 273.15

    # SM numeric
    df["sm_surface"] = pd.to_numeric(df["sm_surface"], errors="coerce")
    df["sm_rootzone"] = pd.to_numeric(df["sm_rootzone"], errors="coerce")

    # TS bases: surface - layer1/3
    df["TSbase_L1"] = df["surface_temp_C"] - df["soil_temp_layer1_C"]
    df["TSbase_L3"] = df["surface_temp_C"] - df["soil_temp_layer3_C"]

    eid = int(df["event_id"].iloc[0]) if "event_id" in df.columns else infer_event_id_from_filename(path)
    return eid, event_time, df


def compute_ftshock(df: pd.DataFrame, i_days: int, dt_hours: float) -> pd.Series:
    """
    FT-Shock_i:
      - cycle_count: 0°C 교차 횟수
      - amplitude: 교차 시 |ΔT|
      - thawing_rate: 음->양 전환 시 ΔT/dt
    i-day rolling sum -> 결합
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


def compute_ftpi_12cases(df: pd.DataFrame) -> pd.DataFrame:
    """
    12 cases = 2(SM) × 2(depth: L1/L3) × 3(window:30/60/90)
    columns: date_plot + FTPI__<SM>__<Depth>__Wxx
    """
    dt_hours = estimate_dt_hours(df)
    out = pd.DataFrame({"date_plot": df["date_plot"]})

    for sm_tag, sm_col in SM_GROUPS:
        for depth_num, depth_tag in DEPTHS:
            ts_base_col = f"TSbase_{depth_tag}"

            for w in I_WINDOWS:
                sm_i = rolling_days(df[sm_col], w, dt_hours).mean()
                ts_i = rolling_days(df[ts_base_col], w, dt_hours).mean()
                ftshock_i = compute_ftshock(df, w, dt_hours)

                # component-wise standardization
                sm_z = zscore(sm_i)
                ts_z = zscore(ts_i)
                t_z = zscore(ftshock_i)

                ftpi = (sm_z + ts_z + t_z) / 3.0

                col = f"FTPI__{sm_tag}__{depth_tag}__W{w:02d}"
                out[col] = ftpi

    return out


def plot_ftpi_event(eid: int, event_time: pd.Timestamp, ftpi_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(16, 7), constrained_layout=True)

    case_cols = [c for c in ftpi_df.columns if c.startswith("FTPI__")]
    for c in case_cols:
        ax.plot(ftpi_df["date_plot"], ftpi_df[c], linewidth=1.3, label=c)

    ax.axvline(event_time, color="red", linestyle="--", linewidth=1.6)

    ax.set_title(f"Freeze–thaw event {eid}: FTPI time series (12 representative cases, KST)")
    ax.set_xlabel("Datetime (KST)")
    ax.set_ylabel("FTPI (standardized)")
    ax.grid(True, alpha=0.3)

    # legend outside (겹침 방지)
    ax.legend(
        loc="upper left",
        fontsize=8,
        ncol=1,
    )

    out_png = OUT_DIR / f"event_{eid:02d}_FTPI_12cases_timeseries.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[OK] saved: {out_png}")


# =========================
# main
# =========================
def main():
    files = sorted(SMAP_DIR.glob(SMAP_PATTERN))
    if not files:
        raise FileNotFoundError(f"SMAP 파일을 찾지 못했습니다: {SMAP_DIR} / pattern={SMAP_PATTERN}")

    for p in files:
        eid, event_time, df = load_smap_event_csv(p)
        ftpi_df = compute_ftpi_12cases(df)
        plot_ftpi_event(eid, event_time, ftpi_df)

    print("[DONE] FTPI 12-case time series plots generated.")


if __name__ == "__main__":
    main()