"""기상청 예보가 얼마나 늦게, 얼마나 흔들리며 고쳐지는지 잰다.

1) 최초 포착 리드: 실제 호우(시간당 10mm 이상 또는 6시간 30mm 이상)가 온 시각에 대해,
   기상청이 '임계값의 절반 이상'을 처음 예보한 발표가 몇 시간 전이었는지.
   한 번도 못 잡았으면 '끝내 놓침'으로 센다.
2) 갈팡질팡 정도: 같은 대상 시각에 대한 연속 발표 사이 강수 예보 변화의 평균 절댓값,
   그리고 비/무강수 판단이 뒤집힌 횟수.

하루 8회 발표를 모두 모아야 의미가 있다 (kma-extra 워크플로).

사용법: python -m verify.revisions
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from verify.baseline import load_kma_raw, load_obs

ROOT = Path(__file__).resolve().parent.parent


def events(obs: pd.DataFrame) -> pd.DataFrame:
    o = obs.sort_values(["station", "valid"]).copy()
    o["p6"] = o.groupby("station")["obs_p"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    hourly = o[o["obs_p"] >= 10].assign(kind="시간당10mm", thr=10.0, val=lambda d: d["obs_p"])
    sixh = o[o["p6"] >= 30].assign(kind="6시간30mm", thr=30.0, val=lambda d: d["p6"])
    return pd.concat([hourly, sixh])[["station", "valid", "kind", "thr", "val"]]


def first_catch(kma: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    k = kma.sort_values(["station", "valid", "issued"]).copy()
    k["p6"] = np.nan
    # 6시간 사례는 같은 발표 안에서 직전 6시간 예보 합으로 비교
    k["p6"] = k.groupby(["station", "issued"])["f_p"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    rows = []
    for _, e in ev.iterrows():
        g = k[(k["station"] == e["station"]) & (k["valid"] == e["valid"])]
        col = "f_p" if e["kind"] == "시간당10mm" else "p6"
        hit = g[g[col] >= e["thr"] / 2]
        rows.append({**e.to_dict(), "runs": len(g),
                     "first_lead_h": hit["lead_h"].max() if len(hit) else np.nan,
                     "max_fc": g[col].max() if len(g) else np.nan})
    return pd.DataFrame(rows)


def flipflop(kma: pd.DataFrame) -> pd.DataFrame:
    k = kma.sort_values(["station", "valid", "issued"]).copy()
    g = k.groupby(["station", "valid"])
    k["d"] = g["f_p"].diff().abs()
    wet = k["f_p"] >= 0.5
    k["flip"] = wet.ne(wet.groupby([k["station"], k["valid"]]).shift()) & g["f_p"].cumcount().gt(0)
    k["month"] = k["valid"].dt.to_period("M").astype(str)
    return k.groupby(["station", "month"]).agg(
        runs=("issued", "nunique"), mean_change_mm=("d", "mean"),
        flips_per_valid=("flip", lambda s: s.sum() / max(1, k.loc[s.index, "valid"].nunique()))).reset_index()


def render(fc: pd.DataFrame, ff: pd.DataFrame) -> str:
    out = [f"# 기상청 예보 수정 분석 ({datetime.now():%Y-%m-%d %H:%M})\n\n"]
    if fc.empty:
        out.append("관측된 호우 사례 없음 (또는 해당 시각 기상청 예보 미수집).\n")
    else:
        fc = fc[fc["runs"] > 0]
        for kind, g in fc.groupby("kind"):
            caught = g["first_lead_h"].notna()
            out.append(f"## {kind} 사례 {len(g)}건\n\n"
                       f"- 끝내 놓침: {int((~caught).sum())}건 ({(~caught).mean():.0%})\n"
                       f"- 처음 잡은 시점 중앙값: {g.loc[caught, 'first_lead_h'].median():.0f}시간 전\n"
                       f"- 6시간 전까지 못 잡은 비율: {(g['first_lead_h'].fillna(0) < 6).mean():.0%}\n"
                       + ("\n표본 20건 미만 — 경향만 참고.\n" if len(g) < 20 else "") + "\n")
    if not ff.empty:
        out.append("## 같은 시각 예보의 흔들림\n\n| 지점 | 월 | 발표 수 | 발표 간 평균 변화(mm) | 대상 시각당 비/무강수 뒤집힘 |\n"
                   "|---|---|---|---|---|\n")
        for _, r in ff.iterrows():
            out.append(f"| {r['station']} | {r['month']} | {r['runs']} | {r['mean_change_mm']:.2f} | "
                       f"{r['flips_per_valid']:.2f} |\n")
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    a = ap.parse_args(argv)
    kma = load_kma_raw(a.data)
    obs = load_obs(a.data)
    if kma.empty or obs.empty:
        print("자료 없음")
        return
    kma = kma.dropna(subset=["f_p"])
    fc = first_catch(kma, events(obs[obs["valid"] >= kma["valid"].min()]))
    ff = flipflop(kma)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "revisions_latest.md").write_text(render(fc, ff), encoding="utf-8")
    if not fc.empty:
        fc.to_csv(a.out / "revisions_events.csv", index=False)
    print(f"→ {a.out / 'revisions_latest.md'}")


if __name__ == "__main__":
    main()
