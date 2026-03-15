import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# USER SETTINGS
# =========================================================
BASE_DIR = Path(r"E:\20260206\00 KONKUK\02 Papers\01 SCIE\26th F-T Damage (Timeseries)\python")

SMAP_DIR = BASE_DIR / "output_smap_l4_sm_temp_100d_to_10d_2perday"
OUT_DIR = BASE_DIR / "ftpi_metrics_outputs_fixed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_FTPI_TIMESERIES_CSV = True
FTPI_TS_DIR = OUT_DIR / "ftpi_timeseries_36cases"
FTPI_TS_DIR.mkdir(parents=True, exist_ok=True)

# 36 cases
W_WINDOWS = [30, 60, 90]
LAYERS = [1, 2, 3, 4, 5, 6]
SM_TYPES = ["SurfaceSM", "RootZoneSM"]

# metrics settings
PRE_DAYS = 7
THR = 0.9

# lead time settings
LEAD_LOOKBACK_DAYS = 91
CONSEC_DAYS = 3

# FT-shock settings
FTSHOCK_MODE = "weighted_sum"   # "weighted_sum" or "product"
SMOOTH_TEMP_FOR_FTSHOCK = False
SMOOTH_SPAN = 3

# plotting
FIG_DPI = 200


# =========================================================
# Helpers
# =========================================================
def parse_event_id_from_filename(p: Path) -> int | None:
    m = re.search(r"event[_\-]?0*(\d+)", p.stem, re.IGNORECASE)
    return int(m.group(1)) if m else None


def to_kst_naive(ts) -> pd.Timestamp:
    t = pd.to_datetime(ts, errors="coerce")
    if pd.isna(t):
        return pd.NaT
    if getattr(t, "tzinfo", None) is not None and t.tzinfo is not None:
        try:
            t = t.tz_convert("Asia/Seoul").tz_localize(None)
        except Exception:
            t = t.tz_localize(None)
    return pd.Timestamp(t)


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu = np.nanmean(s.values)
    sd = np.nanstd(s.values)
    if not np.isfinite(sd) or sd == 0:
        return s * 0.0
    return (s - mu) / sd


def maybe_k_to_c(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    med = np.nanmedian(x.values)
    if np.isfinite(med) and med > 150:
        return x - 273.15
    return x


def estimate_dt_hours(dt_series: pd.Series) -> float:
    dt = dt_series.diff().dt.total_seconds() / 3600.0
    dt_hours = float(np.nanmedian(dt.values))
    if not np.isfinite(dt_hours) or dt_hours <= 0:
        dt_hours = 12.0
    return dt_hours


def rolling_days(series: pd.Series, days: int, dt_hours: float):
    n = int(round(days * 24.0 / dt_hours))
    n = max(n, 2)
    return series.rolling(window=n, min_periods=max(2, n // 3))


def make_case_order() -> list[str]:
    cols = []
    for w in W_WINDOWS:
        for sm in SM_TYPES:
            for j in LAYERS:
                cols.append(f"FTPI__{sm}__L{j}__W{w}")
    return cols


# =========================================================
# Load SMAP event csv
# =========================================================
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
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["datetime_kst"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df["date"] = df["date"].apply(to_kst_naive)

    event_time = pd.to_datetime(df["event_time_kst"].iloc[0], errors="coerce")
    if pd.isna(event_time):
        raise ValueError(f"{path.name}: event_time_kst parse failed")
    event_time = to_kst_naive(event_time)

    df["sm_surface"] = pd.to_numeric(df["sm_surface"], errors="coerce")
    df["sm_rootzone"] = pd.to_numeric(df["sm_rootzone"], errors="coerce")

    df["surface_temp_C"] = maybe_k_to_c(df["surface_temp"])
    for j in LAYERS:
        df[f"soil_temp_layer{j}_C"] = maybe_k_to_c(df[f"soil_temp_layer{j}"])
        df[f"TSbase_L{j}"] = df["surface_temp_C"] - df[f"soil_temp_layer{j}_C"]

    eid = None
    if "event_id" in df.columns:
        try:
            eid = int(pd.to_numeric(df["event_id"].iloc[0], errors="coerce"))
        except Exception:
            eid = None
    if eid is None:
        eid = parse_event_id_from_filename(path)
    if eid is None:
        raise ValueError(f"Cannot infer event id from {path.name}")

    return eid, event_time, df


# =========================================================
# FT-shock (same logic as FTPI_rank.py)
# =========================================================
def compute_ftshock(df: pd.DataFrame, i_days: int, dt_hours: float) -> pd.Series:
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


# =========================================================
# FTPI 36 cases (same as FTPI_rank.py)
# =========================================================
def compute_ftpi_36cases(df: pd.DataFrame) -> pd.DataFrame:
    dt_hours = estimate_dt_hours(df["date"])

    out = pd.DataFrame({"datetime_kst": df["date"]})

    for sm_type, sm_col in [("SurfaceSM", "sm_surface"), ("RootZoneSM", "sm_rootzone")]:
        for w in W_WINDOWS:
            sm_i = rolling_days(df[sm_col], w, dt_hours).mean()
            ftshock_i = compute_ftshock(df, w, dt_hours)

            sm_z = zscore(sm_i)
            t_z = zscore(ftshock_i)

            for j in LAYERS:
                ts_i_j = rolling_days(df[f"TSbase_L{j}"], w, dt_hours).mean()
                ts_z = zscore(ts_i_j)

                ftpi = (sm_z + ts_z + t_z) / 3.0
                out[f"FTPI__{sm_type}__L{j}__W{w}"] = ftpi

    return out


# =========================================================
# Metric functions
# =========================================================
def pre_window_mask(dt: pd.Series, event_time: pd.Timestamp, days: int) -> pd.Series:
    start = event_time - pd.Timedelta(days=days)
    end = event_time
    return (dt >= start) & (dt < end)


def compute_auc_above_thr(dt: np.ndarray, y: np.ndarray, thr: float) -> float:
    if len(y) < 2:
        return np.nan

    ex = np.maximum(y - thr, 0.0)

    if np.issubdtype(dt.dtype, np.datetime64):
        t_days = (dt - dt[0]) / np.timedelta64(1, "D")
        return float(np.trapz(ex, t_days))
    return np.nan


def compute_slope(dt: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 2:
        return np.nan

    if np.issubdtype(dt.dtype, np.datetime64):
        x = (dt - dt[0]) / np.timedelta64(1, "D")
    else:
        return np.nan

    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return np.nan

    coef = np.polyfit(x[m], y[m], 1)
    return float(coef[0])


def compute_lead_time_nearest(dt: np.ndarray,
                              y: np.ndarray,
                              event_time: pd.Timestamp,
                              thr: float,
                              lookback_days: int,
                              consec_days: int) -> float:
    """
    Nearest valid lead time:
    사고 전 lookback 구간에서 threshold 이상이 consec_days 연속 유지된 run들 중
    '사고시점에 가장 가까운 마지막 run의 시작 시점'을 사용.
    """
    if len(y) == 0:
        return np.nan

    start = event_time - pd.Timedelta(days=lookback_days)
    end = event_time

    m = (dt >= np.datetime64(start)) & (dt < np.datetime64(end)) & np.isfinite(y)
    dt2 = dt[m]
    y2 = y[m]

    if len(y2) == 0:
        return np.nan

    if len(dt2) >= 2:
        dt_step_days = float((dt2[1] - dt2[0]) / np.timedelta64(1, "D"))
        if not np.isfinite(dt_step_days) or dt_step_days <= 0:
            dt_step_days = 0.5
    else:
        dt_step_days = 0.5

    need_steps = int(np.ceil(consec_days / dt_step_days))
    above = y2 >= thr

    runs = []
    run_start = None
    run_len = 0

    for i, flag in enumerate(above):
        if flag:
            if run_start is None:
                run_start = i
            run_len += 1
        else:
            if run_start is not None and run_len >= need_steps:
                runs.append((run_start, i - 1))
            run_start = None
            run_len = 0

    if run_start is not None and run_len >= need_steps:
        runs.append((run_start, len(above) - 1))

    if not runs:
        return np.nan

    # 사고시점에 가장 가까운 마지막 유효 run 선택
    last_run_start, last_run_end = runs[-1]
    first_time_of_last_run = pd.Timestamp(dt2[last_run_start])

    return float((event_time - first_time_of_last_run) / pd.Timedelta(days=1))


# =========================================================
# Plotting
# =========================================================
def plot_boxplot(metric_df: pd.DataFrame, metric_name: str, out_png: Path):
    order = make_case_order()
    data = [metric_df[c].dropna().values for c in order]

    plt.figure(figsize=(22, 6))
    plt.boxplot(data, showfliers=True)
    plt.xticks(
        range(1, len(order) + 1),
        [c.replace("FTPI__", "").replace("__", "_") for c in order],
        rotation=60,
        ha="right",
        fontsize=9
    )
    plt.ylabel(metric_name)
    plt.title(metric_name)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=FIG_DPI)
    plt.close()
    print(f"[OK] saved: {out_png}")


def plot_heatmap_panels(mean_series: pd.Series, metric_name: str, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    vmin = np.nanmin(mean_series.values)
    vmax = np.nanmax(mean_series.values)

    sm_order = ["SurfaceSM", "RootZoneSM"]

    for ax, sm in zip(axes, sm_order):
        mat = np.full((len(W_WINDOWS), len(LAYERS)), np.nan)

        for yi, w in enumerate(W_WINDOWS):
            for xi, j in enumerate(LAYERS):
                col = f"FTPI__{sm}__L{j}__W{w}"
                mat[yi, xi] = mean_series.get(col, np.nan)

        cmap = plt.cm.viridis.copy()
        cmap.set_bad(color="lightgray")

        im = ax.imshow(mat, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(f"{metric_name} mean ({sm})")
        ax.set_xticks(range(len(LAYERS)))
        ax.set_xticklabels([f"L{j}" for j in LAYERS])
        ax.set_yticks(range(len(W_WINDOWS)))
        ax.set_yticklabels([f"W{w}" for w in W_WINDOWS])
        ax.set_xlabel("Layer")
        ax.set_ylabel("Window (days)")

        for yi in range(mat.shape[0]):
            for xi in range(mat.shape[1]):
                val = mat[yi, xi]
                if np.isfinite(val):
                    ax.text(xi, yi, f"{val:.2f}", ha="center", va="center", fontsize=9)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9)
    cbar.set_label(metric_name)
    fig.savefig(out_png, dpi=FIG_DPI)
    plt.close(fig)
    print(f"[OK] saved: {out_png}")


# =========================================================
# Main
# =========================================================
def main():
    smap_files = sorted(SMAP_DIR.glob("*.csv"))
    if not smap_files:
        raise FileNotFoundError(f"No SMAP csv files found in {SMAP_DIR}")

    order = make_case_order()
    auc_df = pd.DataFrame(columns=order)
    slope_df = pd.DataFrame(columns=order)
    lead_df = pd.DataFrame(columns=order)

    for p in smap_files:
        eid, event_time, raw = load_smap_event_csv(p)

        ft = compute_ftpi_36cases(raw)

        if SAVE_FTPI_TIMESERIES_CSV:
            out_ts = FTPI_TS_DIR / f"event_{eid:02d}_ftpi_36cases_timeseries.csv"
            ft.to_csv(out_ts, index=False, encoding="utf-8-sig")
            print(f"[OK] saved FTPI timeseries: {out_ts}")

        dt = pd.to_datetime(ft["datetime_kst"], errors="coerce")
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_localize(None)

        event_time = pd.Timestamp(event_time)
        if event_time.tzinfo is not None:
            event_time = event_time.tz_localize(None)

        dt64 = dt.values.astype("datetime64[ns]")
        pre_m = pre_window_mask(dt, event_time, PRE_DAYS).values

        auc_row = {}
        slope_row = {}
        lead_row = {}

        for col in order:
            y = pd.to_numeric(ft[col], errors="coerce").values

            y_pre = y[pre_m]
            dt_pre = dt64[pre_m]

            auc_row[col] = compute_auc_above_thr(dt_pre, y_pre, THR)
            slope_row[col] = compute_slope(dt_pre, y_pre)
            lead_row[col] = compute_lead_time_nearest(
                dt64, y, event_time, THR, LEAD_LOOKBACK_DAYS, CONSEC_DAYS
            )

        auc_df.loc[eid] = auc_row
        slope_df.loc[eid] = slope_row
        lead_df.loc[eid] = lead_row

    # save metrics
    auc_csv = OUT_DIR / "metric_auc_above_0p9_pre7d.csv"
    slope_csv = OUT_DIR / "metric_slope_pre7d.csv"
    lead_csv = OUT_DIR / "metric_lead_time_nearest_thr0p9_consec3d_lookback91d.csv"

    auc_df.to_csv(auc_csv, encoding="utf-8-sig")
    slope_df.to_csv(slope_csv, encoding="utf-8-sig")
    lead_df.to_csv(lead_csv, encoding="utf-8-sig")

    print(f"[OK] saved: {auc_csv}")
    print(f"[OK] saved: {slope_csv}")
    print(f"[OK] saved: {lead_csv}")

    # boxplots
    plot_boxplot(auc_df, f"AUC exceedance > {THR} (pre {PRE_DAYS}d)", OUT_DIR / "boxplot_auc_exceed_pre7d.png")
    plot_boxplot(slope_df, f"Slope (pre {PRE_DAYS}d)", OUT_DIR / "boxplot_slope_pre7d.png")
    plot_boxplot(
        lead_df,
        f"Lead time nearest valid crossing (thr={THR}, consec={CONSEC_DAYS}d, lookback={LEAD_LOOKBACK_DAYS}d)",
        OUT_DIR / "boxplot_lead_time_nearest_thr0p9.png"
    )

    # heatmaps
    plot_heatmap_panels(
        auc_df.mean(axis=0, skipna=True),
        f"AUC exceedance > {THR} (pre {PRE_DAYS}d)",
        OUT_DIR / "heatmap_panels_auc_exceed_pre7d.png"
    )
    plot_heatmap_panels(
        slope_df.mean(axis=0, skipna=True),
        f"Slope (pre {PRE_DAYS}d)",
        OUT_DIR / "heatmap_panels_slope_pre7d.png"
    )
    plot_heatmap_panels(
        lead_df.mean(axis=0, skipna=True),
        f"Lead time nearest valid crossing (thr={THR})",
        OUT_DIR / "heatmap_panels_lead_time_nearest_thr0p9.png"
    )

    print("[DONE] all metrics + plots generated.")


if __name__ == "__main__":
    main()