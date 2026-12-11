"""가짜 자료로 검증 파이프라인이 끝까지 도는지, 지표가 손계산과 맞는지 확인."""
import numpy as np
import pandas as pd

from verify import baseline as b


def make_data(root):
    rng = np.random.default_rng(0)
    hours = pd.date_range("2024-07-01 01:00", "2024-08-31 23:00", freq="h")
    for st in ["busan", "ulsan"]:
        rain = np.where(rng.random(len(hours)) < 0.1, rng.gamma(1.0, 6.0, len(hours)), 0)
        rain[100:106] = [20, 40, 35, 10, 5, 2]          # 호우 사례
        obs = pd.DataFrame({"station": st, "tm": hours.strftime("%Y-%m-%d %H:%M"),
                            "ta": 25 + rng.normal(0, 2, len(hours)),
                            "rn": np.where(rain > 0, rain.round(1), np.nan),
                            "wd": rng.choice([180, 90, 320], len(hours)), "ws": 3.0})
        d = root / "asos" / st
        d.mkdir(parents=True)
        obs.to_csv(d / "2024-07.csv", index=False)
        # ECMWF: 관측에 잡음을 얹고 호우는 절반으로 과소예측
        f = rain * 0.5 + rng.normal(0, 0.3, len(hours)).clip(0)
        om = pd.DataFrame({"station": st, "time": hours.strftime("%Y-%m-%dT%H:%M"),
                           "temperature_2m_ecmwf_ifs025": obs["ta"] + 1,
                           "precipitation_ecmwf_ifs025": f,
                           "temperature_2m_previous_day1_ecmwf_ifs025": obs["ta"] + 1.5,
                           "precipitation_previous_day1_ecmwf_ifs025": np.roll(f, 1),
                           "wind_direction_10m_previous_day1_ecmwf_ifs025": 200})
        d = root / "openmeteo_prev" / st
        d.mkdir(parents=True)
        om.to_csv(d / "x.csv", index=False)
    # 기상청: 2024-08-01 05시 발표분 하나
    rows = []
    for st in ["busan", "ulsan"]:
        for h in range(6, 30):
            t = pd.Timestamp("2024-08-01 00:00") + pd.Timedelta(hours=h)
            for cat, val in [("TMP", "26"), ("PCP", "1.0~2.9mm" if h % 5 == 0 else "강수없음")]:
                rows.append({"station": st, "baseDate": "20240801", "baseTime": "0500",
                             "category": cat, "fcstDate": t.strftime("%Y%m%d"),
                             "fcstTime": t.strftime("%H%M"), "fcstValue": val, "nx": 1, "ny": 1})
    d = root / "kma_forecast" / "2024"
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(d / "20240801_0500.csv", index=False)


def test_pcp_parse():
    assert b.parse_kma_pcp("강수없음") == 0
    assert b.parse_kma_pcp("1mm 미만") == 0.5
    assert b.parse_kma_pcp("30.0~50.0mm") == 40
    assert b.parse_kma_pcp("50.0mm 이상") == 50
    assert b.parse_kma_pcp("2.0mm") == 2


def test_contingency():
    f = pd.Series([0, 2, 2, 0]); o = pd.Series([2, 2, 0, 0])
    c = b.contingency(f, o, 1)
    assert (c["hit"], c["miss"], c["fa"]) == (1, 1, 1)
    assert abs(c["CSI"] - 1 / 3) < 1e-9 and c["ACC"] == 0.5


def test_tolerant_csi_forgives_one_hour_shift():
    t = pd.date_range("2024-01-01", periods=5, freq="h")
    g = pd.DataFrame({"valid": t, "f_p": [0, 0, 5, 0, 0], "obs_p": [0, 5, 0, 0, 0]})
    assert b.tolerant_csi(g, 1) == (1, 0, 0)
    assert b.contingency(g["f_p"], g["obs_p"], 1)["CSI"] == 0


def test_end_to_end(tmp_path):
    make_data(tmp_path / "data")
    b.main(["--data", str(tmp_path / "data"), "--out", str(tmp_path / "rep")])
    md = (tmp_path / "rep" / "latest.md").read_text(encoding="utf-8")
    assert "ECMWF" in md and "KMA" in md and "남풍계" in md
    tail = pd.read_csv(tmp_path / "rep" / "verify_tail.csv")
    d0 = tail[(tail.source == "ECMWF") & (tail.lead == "D0")].iloc[0]
    assert d0["median_ratio"] < 0.7     # 절반 과소예측이 잡혀야 함
