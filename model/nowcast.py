"""강수 초단기 보정: 지금 내리는 비를 앞 1~3시간 예보에 섞는다.

    섞인 값 = w·(지금 관측) + (1−w)·(예보),  w = exp(−h/τ),  h = 관측 시각부터 몇 시간 뒤인지

τ(관측을 얼마나 오래 믿을지)는 과거 자료로 맞춘다:
ASOS 시간 강수와 D0 다모델 예보로 '관측 h시간 뒤 비가 1mm 이상 올지'의 Brier 점수가 가장 낮은 τ를 고른다.
맞춘 값이 없으면 τ = 1.5시간(미조정)을 쓴다.

한계: 비구름이 다가오는 것(아직 안 내리는 비)은 못 잡는다. 그건 레이더가 있어야 한다.

사용법: python -m model.nowcast      # τ 맞추기 → reports/nowcast_params.json, nowcast_latest.md
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TAU = 1.5
RADAR_TAU = 2.0          # 레이더 외삽을 얼마나 오래 믿을지 (미조정 기본값; data/radar 기록이 쌓이면 맞춘다)
HOURS = (1, 2, 3)
TAUS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
ASOS_TO_AWS = {"busan": 159, "ulsan": 152, "changwon": 155}


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def tune(data: Path) -> dict:
    from model.features import OM_MODELS, training_table
    df = training_table(data)
    d0 = df[df["lead"] == "D0"].copy()
    n = d0[[f"f_p_{m}" for m in OM_MODELS]].notna().sum(axis=1).replace(0, np.nan)
    d0["p_ens"] = (d0["p_n1"] / n).fillna(0)
    obs = df[["station", "valid", "obs_p"]].drop_duplicates(["station", "valid"])
    rows, best = [], None
    for tau in TAUS:
        tot = 0.0
        for h in HOURS:
            lag = obs.assign(valid=obs["valid"] + pd.Timedelta(hours=h)).rename(columns={"obs_p": "obs_lag"})
            m = d0.merge(lag, on=["station", "valid"], how="inner")
            y = (m["obs_p"] >= 1).astype(float).to_numpy()
            o = (m["obs_lag"] >= 1).astype(float).to_numpy()
            w = np.exp(-h / tau)
            b = brier(w * o + (1 - w) * m["p_ens"].to_numpy(), y)
            tot += b
            rows.append({"tau": tau, "h": h, "n": len(m), "brier_blend": b,
                         "brier_model": brier(m["p_ens"].to_numpy(), y), "brier_persist": brier(o, y),
                         "events": int(y.sum())})
        if best is None or tot < best[1]:
            best = (tau, tot)
    return {"tau_h": best[0], "tuned_at": datetime.now().isoformat(timespec="minutes"), "table": rows}


def render(p: dict) -> str:
    t = pd.DataFrame(p["table"])
    t = t[t["tau"] == p["tau_h"]]
    out = [f"# 강수 초단기 보정 ({p['tuned_at']})\n\n",
           f"고른 τ = {p['tau_h']}시간. 관측 반영 비중은 1시간 뒤 {np.exp(-1 / p['tau_h']):.0%}, "
           f"2시간 뒤 {np.exp(-2 / p['tau_h']):.0%}, 3시간 뒤 {np.exp(-3 / p['tau_h']):.0%}.\n\n",
           "Brier 점수(낮을수록 좋음), 시간당 1mm 이상 여부 기준.\n\n",
           "| 몇 시간 뒤 | 사례 | 예보만 | 관측 그대로 | 섞음 |\n|---|---|---|---|---|\n"]
    for _, r in t.iterrows():
        out.append(f"| {int(r['h'])} | {int(r['events'])} | {r['brier_model']:.3f} | {r['brier_persist']:.3f} | "
                   f"**{r['brier_blend']:.3f}** |\n")
    return "".join(out)


def load_params(root: Path) -> dict:
    f = root / "reports" / "nowcast_params.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"tau_h": DEFAULT_TAU, "tuned_at": None}


def apply_rain(df: pd.DataFrame, data: Path, now: pd.Timestamp, tau: float) -> pd.DataFrame:
    """최신 AWS 1시간 강수(관측소 자리)를 앞 3시간 예보에 섞는다. 관측이 2시간보다 오래됐으면 안 섞는다."""
    df = df.copy()
    df["강수_관측반영"] = 0.0
    files = sorted((data / "aws").glob("*.csv*"))[-2:]
    if not files:
        return df
    aws = pd.concat([pd.read_csv(f) for f in files])
    rn = next((c for c in ["RN-60M", "RN_60M", "RN60"] if c in aws.columns), None)
    if rn is None:
        return df
    aws["valid"] = pd.to_datetime(aws["tm"])
    for st, stn in ASOS_TO_AWS.items():
        o = aws[(aws["STN"] == stn) & aws[rn].notna()].sort_values("valid")
        if o.empty:
            continue
        t_obs, r_obs = o["valid"].iloc[-1], max(0.0, float(o[rn].iloc[-1]))
        if now - t_obs > pd.Timedelta(hours=2):
            continue
        sel = (df["station"] == st) & (df["valid"] > t_obs) & (df["valid"] <= t_obs + pd.Timedelta(hours=3))
        h = (df.loc[sel, "valid"] - t_obs).dt.total_seconds() / 3600
        w = np.exp(-h / tau)
        for col, val in [("P1", float(r_obs >= 1)), ("P10", float(r_obs >= 10)), ("P30", float(r_obs >= 30)),
                         ("강수_중앙", r_obs)]:
            if col in df:
                df.loc[sel, col] = w * val + (1 - w) * df.loc[sel, col].fillna(0)
        if "강수_q90" in df:
            df.loc[sel, "강수_q90"] = np.maximum(w * r_obs * 1.5 + (1 - w) * df.loc[sel, "강수_q90"].fillna(0),
                                                df.loc[sel, "강수_중앙"])
        if "P10" in df:
            prev = df.loc[sel, "P10_경보"].fillna(False).astype(bool) if "P10_경보" in df else False
            df.loc[sel, "P10_경보"] = prev | (df.loc[sel, "P10"] >= 0.5)
        df.loc[sel, "강수_관측반영"] = w
    return df


def apply_radar(df: pd.DataFrame, data: Path, now: pd.Timestamp, tau: float = RADAR_TAU) -> tuple[pd.DataFrame, bool]:
    """레이더 외삽(앞 3시간)을 섞는다. 레이더 장면이 40분보다 오래됐으면 안 쓴다."""
    f = data / "radar" / "nowcast_latest.csv"
    df = df.reset_index(drop=True).copy()
    df["레이더반영"] = 0.0
    if not f.exists():
        return df, False
    r = pd.read_csv(f, parse_dates=["valid"])
    if r.empty or now - pd.Timestamp(r["radar_tm"].iloc[0]) > pd.Timedelta(minutes=40):
        return df, False
    t0 = pd.Timestamp(r["radar_tm"].iloc[0])
    m = df[["station", "valid"]].merge(r, on=["station", "valid"], how="left")
    assert len(m) == len(df), "레이더 예측에 같은 지점·시각이 두 번 있음"
    ok = m["radar_p1"].notna().to_numpy()
    if not ok.any():
        return df, False
    h = ((m["valid"] - t0).dt.total_seconds() / 3600).to_numpy()
    w = np.where(ok, np.exp(-np.clip(h - 0.5, 0, None) / tau), 0.0)    # 시간 중앙 기준
    for col, src in [("P1", "radar_p1"), ("P10", "radar_p10"), ("강수_중앙", "radar_amt")]:
        if col in df:
            df[col] = np.where(ok, w * m[src].fillna(0).to_numpy() + (1 - w) * df[col].fillna(0).to_numpy(), df[col].to_numpy())
    if "강수_q90" in df:
        df["강수_q90"] = np.where(ok, np.maximum(w * m["radar_amt"].fillna(0).to_numpy() * 1.8
                                                + (1 - w) * df["강수_q90"].fillna(0).to_numpy(),
                                                df["강수_중앙"].to_numpy()), df["강수_q90"].to_numpy())
    if "P10" in df:
        prev = df["P10_경보"].fillna(False).astype(bool) if "P10_경보" in df else False
        df["P10_경보"] = np.asarray(prev) | (ok & (df["P10"].to_numpy() >= 0.5))
    df["레이더반영"] = w
    return df, True


def apply_all(df: pd.DataFrame, data: Path, now: pd.Timestamp, root: Path) -> pd.DataFrame:
    """레이더가 있으면 레이더, 없으면 AWS 지속성으로 앞 몇 시간 강수를 고친다 (둘을 겹쳐 쓰지 않는다)."""
    df, used = apply_radar(df, data, now)
    if not used:
        df = apply_rain(df, data, now, load_params(root)["tau_h"])
    else:
        df["강수_관측반영"] = 0.0
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    a = ap.parse_args(argv)
    p = tune(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "nowcast_params.json").write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "nowcast_latest.md").write_text(render(p), encoding="utf-8")
    print(f"τ = {p['tau_h']}시간 → {a.out / 'nowcast_latest.md'}")


if __name__ == "__main__":
    main()
