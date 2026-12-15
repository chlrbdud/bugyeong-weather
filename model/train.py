"""2단계 보정 모델 학습과 평가.

리드 구간(D0·D1·D2)마다 따로 학습한다.
  - 기온: 관측 기온을 직접 맞추는 회귀
  - 강수 초과 확률: P(≥0.1), P(≥1), P(≥10), P(≥30 mm/h). 양성 사례가 너무 적으면 건너뛴다.
  - 강수 분위수: 중앙값(q50)과 상위 10%(q90). '20~80mm' 같은 범위 대신 '보통 이만큼, 많으면 이만큼'을 낸다.

평가는 반드시 시간순으로 자른 시험 구간에서, 같은 행에 대한 원본 모델·기상청과 같은 지표로 비교한다.

사용법:
    python -m model.train
    python -m model.train --test-start 2026-06-01
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from model.features import SOURCES, feature_columns, training_table
from verify.baseline import contingency

ROOT = Path(__file__).resolve().parent.parent
PROB_THR = [0.1, 1.0, 10.0, 30.0]
MIN_POS = 30          # 학습 구간 양성 사례가 이보다 적으면 그 임계값은 학습하지 않는다
MIN_EVENTS = 20


def hgb_reg(**kw):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=0, **kw)


def hgb_clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)


def best_threshold(prob: np.ndarray, y: np.ndarray) -> float:
    """검증 구간에서 CSI가 가장 높은 확률 문턱. 호우 경보를 낼지 말지 정하는 값."""
    best, best_csi = 0.5, -1.0
    for t in np.arange(0.05, 0.95, 0.025):
        f = prob >= t
        hit, miss, fa = (f & y).sum(), (~f & y).sum(), (f & ~y).sum()
        csi = hit / (hit + miss + fa) if hit + miss + fa else 0
        if csi > best_csi:
            best, best_csi = t, csi
    return float(best)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit_lead(df: pd.DataFrame, lead: str, test_start: pd.Timestamp, outdir: Path) -> dict:
    d = df[df["lead"] == lead]
    feats = feature_columns(d)
    tr, te = d[d["valid"] < test_start], d[d["valid"] >= test_start]
    if len(tr) < 500 or len(te) < 100:
        return {"lead": lead, "skipped": f"자료 부족 (학습 {len(tr)}, 시험 {len(te)})"}
    # 학습 구간에 값이 거의 없는 열(아직 수집 전인 변수 등)은 뺀다
    feats = [c for c in feats if tr[c].notna().mean() > 0.05 and tr[c].nunique() > 1]
    # 학습 구간 마지막 20%는 확률 문턱을 고르는 검증용
    cut = tr["valid"].quantile(0.8)
    fit, val = tr[tr["valid"] < cut], tr[tr["valid"] >= cut]
    res = {"lead": lead, "n_train": len(tr), "n_test": len(te),
           "train_range": f"{tr['valid'].min():%Y-%m-%d}~{tr['valid'].max():%Y-%m-%d}",
           "test_range": f"{te['valid'].min():%Y-%m-%d}~{te['valid'].max():%Y-%m-%d}"}
    bundle = {"features": feats, "lead": lead}

    # 기온
    ok = tr["obs_t"].notna()
    m_t = hgb_reg().fit(tr.loc[ok, feats], tr.loc[ok, "obs_t"])
    bundle["temp"] = m_t
    tt = te[te["obs_t"].notna()]
    pred = m_t.predict(tt[feats])
    rows = [{"source": "보정모델", "MAE": np.abs(pred - tt["obs_t"]).mean(), "n": len(tt)}]
    for s in SOURCES + ["t_mean"]:
        col = s if s == "t_mean" else f"f_t_{s}"
        x = tt[[col, "obs_t"]].dropna()
        if len(x):
            rows.append({"source": "다모델 평균" if s == "t_mean" else s,
                         "MAE": (x[col] - x["obs_t"]).abs().mean(), "n": len(x)})
    res["temp"] = rows

    # 강수 초과 확률
    res["prob"], bundle["prob"] = [], {}
    for thr in PROB_THR:
        y_fit, y_val, y_te = fit["obs_p"] >= thr, val["obs_p"] >= thr, te["obs_p"] >= thr
        if y_fit.sum() < MIN_POS or y_val.sum() < 5:
            res["prob"].append({"thr": thr, "skipped": f"양성 부족 ({int(y_fit.sum())}건)"})
            continue
        clf = hgb_clf().fit(fit[feats], y_fit)
        cut_p = best_threshold(clf.predict_proba(val[feats])[:, 1], y_val.to_numpy())
        clf = hgb_clf().fit(tr[feats], tr["obs_p"] >= thr)       # 문턱 고른 뒤 전체 학습 구간으로 재학습
        p_te = clf.predict_proba(te[feats])[:, 1]
        clim = float((tr["obs_p"] >= thr).mean())
        c_model = contingency(pd.Series((p_te >= cut_p).astype(float)),
                              pd.Series(y_te.to_numpy().astype(float)), 0.5)
        row = {"thr": thr, "events": int(y_te.sum()), "cut": cut_p,
               "BSS": 1 - brier(p_te, y_te.to_numpy()) / brier(np.full(len(te), clim), y_te.to_numpy()),
               "CSI_model": c_model["CSI"], "POD_model": c_model["POD"], "FAR_model": c_model["FAR"]}
        for s in SOURCES:
            x = te[[f"f_p_{s}", "obs_p"]].dropna()
            if len(x):
                row[f"CSI_{s}"] = contingency(x[f"f_p_{s}"], x["obs_p"], thr)["CSI"]
                row[f"n_{s}"] = len(x)
        res["prob"].append(row)
        bundle["prob"][thr] = {"model": clf, "cut": cut_p}

    # 강수 분위수 (비가 온다고 본 경우의 양을 다루기 위해 전체 행으로 학습)
    bundle["q"] = {}
    for q in (0.5, 0.9):
        bundle["q"][q] = hgb_reg(loss="quantile", quantile=q).fit(tr[feats], tr["obs_p"])
    q90 = bundle["q"][0.9].predict(te[feats])
    wet = te["obs_p"] >= 0.1
    heavy = te["obs_p"] >= 10
    res["quant"] = {
        "q90_coverage_wet": float((te.loc[wet, "obs_p"] <= q90[wet.to_numpy()]).mean()) if wet.any() else None,
        "heavy_cases": int(heavy.sum()),
        "heavy_ratio_q90": float(np.median(q90[heavy.to_numpy()] / te.loc[heavy, "obs_p"])) if heavy.any() else None,
        "heavy_ratio_raw": {s: float(np.median(te.loc[heavy, f"f_p_{s}"].dropna() /
                                               te.loc[heavy & te[f"f_p_{s}"].notna(), "obs_p"]))
                            for s in SOURCES if (heavy & te[f"f_p_{s}"].notna()).any()},
    }

    # 레짐별 (≥1mm 확률 모델)
    if 1.0 in bundle["prob"]:
        p1 = bundle["prob"][1.0]
        te2 = te.assign(fy=p1["model"].predict_proba(te[feats])[:, 1] >= p1["cut"])
        reg_rows = []
        for reg, g in te2.groupby("regime"):
            c = contingency(g["fy"].astype(float), (g["obs_p"] >= 1).astype(float), 0.5)
            r = {"regime": reg, "events": c["events"], "CSI_model": c["CSI"]}
            x = g[["f_p_ECMWF", "obs_p"]].dropna()
            if len(x):
                r["CSI_ECMWF"] = contingency(x["f_p_ECMWF"], x["obs_p"], 1.0)["CSI"]
            reg_rows.append(r)
        res["regime"] = reg_rows

    outdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, outdir / f"{lead}.joblib", compress=3)
    return res


def f2(x, n=None):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    s = f"{x:.2f}"
    return s + "*" if n is not None and n < MIN_EVENTS else s


def render(results: list[dict], test_start) -> str:
    out = [f"# 보정 모델 평가 ({datetime.now():%Y-%m-%d %H:%M})\n\n",
           f"시험 구간 시작: {test_start:%Y-%m-%d}. 시험 구간은 학습에 한 번도 쓰지 않았다. "
           f"`*`는 사례 {MIN_EVENTS}건 미만.\n"]
    for r in results:
        out.append(f"\n## {r['lead']}\n")
        if "skipped" in r:
            out.append(f"{r['skipped']}\n")
            continue
        out.append(f"학습 {r['train_range']} ({r['n_train']}행), 시험 {r['test_range']} ({r['n_test']}행)\n\n")
        out.append("**기온 MAE (낮을수록 좋음)**\n\n| 출처 | MAE | n |\n|---|---|---|\n")
        for x in sorted(r["temp"], key=lambda x: x["MAE"]):
            out.append(f"| {x['source']} | {x['MAE']:.2f} | {x['n']} |\n")
        out.append("\n**강수 (CSI, 높을수록 좋음). BSS > 0이면 기후값보다 나은 확률.**\n\n"
                   "| 임계 | 사례 | 보정 CSI | POD | FAR | BSS | " + " | ".join(f"{s} CSI" for s in SOURCES) + " |\n"
                   "|---|---|---|---|---|---|" + "---|" * len(SOURCES) + "\n")
        for x in r["prob"]:
            if "skipped" in x:
                out.append(f"| ≥{x['thr']} | {x['skipped']} |" + " |" * (4 + len(SOURCES)) + "\n")
                continue
            n = x["events"]
            raw = " | ".join(f2(x.get(f"CSI_{s}"), n) for s in SOURCES)
            out.append(f"| ≥{x['thr']} | {n} | {f2(x['CSI_model'], n)} | {f2(x['POD_model'], n)} | "
                       f"{f2(x['FAR_model'], n)} | {f2(x['BSS'])} | {raw} |\n")
        q = r["quant"]
        out.append(f"\n**극한 꼬리**: 시험 구간 시간당 10mm 이상 {q['heavy_cases']}건. "
                   f"보정모델 q90/관측 중앙값 {f2(q['heavy_ratio_q90'], q['heavy_cases'])}, "
                   + ", ".join(f"{s} {f2(v, q['heavy_cases'])}" for s, v in q["heavy_ratio_raw"].items())
                   + f". 비 온 시간의 q90 포함률 {f2(q['q90_coverage_wet'])} (0.90 근처면 정상).\n")
        if r.get("regime"):
            out.append("\n**레짐별 ≥1mm CSI**\n\n| 레짐 | 사례 | 보정 | ECMWF |\n|---|---|---|---|\n")
            for x in r["regime"]:
                out.append(f"| {x['regime']} | {x['events']} | {f2(x['CSI_model'], x['events'])} | "
                           f"{f2(x.get('CSI_ECMWF'), x['events'])} |\n")
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--test-start", help="시험 구간 시작일. 없으면 마지막 20%")
    a = ap.parse_args(argv)

    df = training_table(a.data)
    test_start = (pd.Timestamp(a.test_start) if a.test_start
                  else df["valid"].quantile(0.8).normalize())
    results = [fit_lead(df, lead, test_start, a.models) for lead in sorted(df["lead"].unique())]
    a.out.mkdir(parents=True, exist_ok=True)
    a.models.mkdir(parents=True, exist_ok=True)   # 모든 lead가 '자료 부족'이면 모델 파일이 안 생겨 폴더도 없다
    (a.out / "model_latest.md").write_text(render(results, test_start), encoding="utf-8")
    (a.out / "model_scores.json").write_text(json.dumps(
        {"test_start": str(test_start.date()), "results": results}, ensure_ascii=False,
        default=lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)),
        encoding="utf-8")
    (a.models / "meta.json").write_text(json.dumps(
        {"trained_at": datetime.now().isoformat(timespec="minutes"), "test_start": str(test_start.date()),
         "leads": [r["lead"] for r in results if "skipped" not in r]}, ensure_ascii=False, indent=1))
    print(f"학습 {len(df)}행 → {a.out / 'model_latest.md'}")


if __name__ == "__main__":
    main()
