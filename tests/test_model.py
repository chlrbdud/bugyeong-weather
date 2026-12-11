"""가짜 자료로 학습·예측·수정속도 분석이 끝까지 도는지, 보정이 실제로 원본보다 나은지 확인."""
import numpy as np
import pandas as pd

from model import features, predict, train
from verify import revisions

MODELS = {"ecmwf_ifs025": 0.5, "gfs_seamless": 0.7, "jma_seamless": 0.6, "icon_seamless": 0.4}


def make_data(root, start="2024-01-01", end="2024-12-31 23:00"):
    rng = np.random.default_rng(1)
    hours = pd.date_range(start, end, freq="h")
    n = len(hours)
    for st in ["busan", "ulsan"]:
        wd = rng.choice([180, 90, 320], n)
        # 남풍일 때 비가 더 세다 (보정 모델이 배워야 할 지역 특성)
        rain = np.where(rng.random(n) < 0.12, rng.gamma(1.0, 4.0, n) * np.where(wd == 180, 3, 1), 0)
        ta = 15 + 10 * np.sin(2 * np.pi * (hours.dayofyear - 100) / 365) + rng.normal(0, 1.5, n)
        obs = pd.DataFrame({"station": st, "tm": hours.strftime("%Y-%m-%d %H:%M"), "ta": ta,
                            "rn": np.where(rain > 0, rain.round(1), np.nan), "wd": wd, "ws": 3.0})
        d = root / "asos" / st
        d.mkdir(parents=True)
        obs.to_csv(d / "all.csv", index=False)
        om = {"station": st, "time": hours.strftime("%Y-%m-%dT%H:%M")}
        ex = {"station": st, "time": hours.strftime("%Y-%m-%dT%H:%M")}
        for m, scale in MODELS.items():
            for day in ("", "_previous_day1", "_previous_day2"):
                noise = 1 + len(day) / 20
                om[f"temperature_2m{day}_{m}"] = ta + 2 + rng.normal(0, noise, n)   # 2도 따뜻하게 편향
                om[f"precipitation{day}_{m}"] = (rain * scale + rng.normal(0, 0.3 * noise, n)).clip(0)
                om[f"wind_direction_10m{day}_{m}"] = wd
                ex[f"cape{day}_{m}"] = rain * 50 + rng.normal(0, 20, n)
        d = root / "openmeteo_prev" / st
        d.mkdir(parents=True)
        pd.DataFrame(om).to_csv(d / "x.csv.gz", index=False)
        d = root / "openmeteo_prev_extra" / st
        d.mkdir(parents=True)
        pd.DataFrame(ex).to_csv(d / "x.csv", index=False)


def add_kma_runs(root, day="2024-12-20"):
    """같은 날 3번 발표. 호우(관측 시각)를 마지막 발표에서야 잡는 상황."""
    obs = pd.read_csv(root / "asos" / "busan" / "all.csv")
    obs["tm"] = pd.to_datetime(obs["tm"])
    target = pd.Timestamp(day) + pd.Timedelta(hours=40)
    i = obs.index[obs["tm"] == target][0]
    obs.loc[i, "rn"] = 25.0
    obs["tm"] = obs["tm"].dt.strftime("%Y-%m-%d %H:%M")
    obs.to_csv(root / "asos" / "busan" / "all.csv", index=False)
    d = root / "kma_forecast" / day[:4]
    d.mkdir(parents=True, exist_ok=True)
    for base, catch in [("0500", False), ("1100", False), ("1700", True)]:
        rows = []
        issued = pd.Timestamp(day + " " + base[:2] + ":00")
        for h in range(1, 60):
            t = issued + pd.Timedelta(hours=h)
            pcp = "15.0mm" if (t == target and catch) else "강수없음"
            for cat, v in [("TMP", "10"), ("PCP", pcp)]:
                rows.append({"station": "busan", "baseDate": day.replace("-", ""), "baseTime": base,
                             "category": cat, "fcstDate": t.strftime("%Y%m%d"),
                             "fcstTime": t.strftime("%H%M"), "fcstValue": v})
        pd.DataFrame(rows).to_csv(d / f"{day.replace('-', '')}_{base}.csv.gz", index=False)


def test_features_shape(tmp_path):
    make_data(tmp_path / "data", end="2024-02-01")
    df = features.training_table(tmp_path / "data")
    assert set(df["lead"]) == {"D0", "D1", "D2"}
    for c in ("p_mean", "p_std", "v_mean", "cape_max", "f_t_ECMWF", "doy_s"):
        assert c in df.columns
    assert df["cape_max"].notna().mean() > 0.9


def test_train_beats_raw(tmp_path):
    make_data(tmp_path / "data")
    train.main(["--data", str(tmp_path / "data"), "--models", str(tmp_path / "m"),
                "--out", str(tmp_path / "rep"), "--test-start", "2024-10-01"])
    md = (tmp_path / "rep" / "model_latest.md").read_text(encoding="utf-8")
    assert "보정모델" in md and "BSS" in md
    import json
    sc = json.loads((tmp_path / "rep" / "model_scores.json").read_text(encoding="utf-8"))
    d1 = next(r for r in sc["results"] if r["lead"] == "D1")
    p1 = next(p for p in d1["prob"] if p.get("thr") == 1.0)
    assert p1["CSI_model"] is not None and p1["CSI_model"] > 0.3
    df = features.training_table(tmp_path / "data")
    te = df[(df["lead"] == "D1") & (df["valid"] >= "2024-10-01")]
    import joblib
    b = joblib.load(tmp_path / "m" / "D1.joblib")
    mae_model = np.abs(b["temp"].predict(te[b["features"]]) - te["obs_t"]).mean()
    mae_raw = (te["f_t_ECMWF"] - te["obs_t"]).abs().mean()
    assert mae_model < mae_raw * 0.6        # 2도 편향을 걷어내야 함


def test_predict_and_revisions(tmp_path):
    data = tmp_path / "data"
    make_data(data, end="2024-12-31 23:00")
    train.main(["--data", str(data), "--models", str(tmp_path / "m"), "--out", str(tmp_path / "rep"),
                "--test-start", "2024-10-01"])
    # 실시간 스냅샷: 지금 시각 기준으로 만든다
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).floor("h")
    hrs = pd.date_range(now, periods=72, freq="h")
    snap = []
    for st in ["busan", "ulsan"]:
        r = {"station": st, "fetched_kst": now.strftime("%Y%m%d_%H%M"), "time": hrs.strftime("%Y-%m-%dT%H:%M")}
        for m in MODELS:
            r[f"temperature_2m_{m}"] = 12.0
            r[f"precipitation_{m}"] = np.r_[np.zeros(10), np.full(5, 8.0), np.zeros(57)]
            r[f"wind_direction_10m_{m}"] = 180
        snap.append(pd.DataFrame(r))
    d = data / "openmeteo_snapshot" / str(now.year)
    d.mkdir(parents=True)
    pd.concat(snap).to_csv(d / f"{now:%Y%m%d_%H%M}.csv", index=False)
    predict.main(["--data", str(data), "--models", str(tmp_path / "m"), "--out", str(tmp_path / "fc")])
    out = pd.read_csv(tmp_path / "fc" / "latest.csv")
    assert len(out) > 40 and out["P1"].between(0, 1).all()
    wet = out[out["valid"].str[:13] == hrs[11].strftime("%Y-%m-%d %H")]
    dry = out[out["valid"].str[:13] == hrs[30].strftime("%Y-%m-%d %H")]
    assert wet["P1"].mean() > dry["P1"].mean()

    add_kma_runs(data)
    revisions.main(["--data", str(data), "--out", str(tmp_path / "rep")])
    ev = pd.read_csv(tmp_path / "rep" / "revisions_events.csv")
    row = ev[(ev["kind"] == "시간당10mm") & (ev["val"] == 25.0)].iloc[0]
    assert row["first_lead_h"] == 23          # 17시 발표에서야 잡음 → 다음날 16시까지 23시간
    md = (tmp_path / "rep" / "revisions_latest.md").read_text(encoding="utf-8")
    assert "뒤집힘" in md
