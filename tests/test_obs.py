"""API허브 텍스트 해석, 조석 응답 해석, 숨은 호우 집계, 만조 표시를 가짜 응답으로 확인."""
import pandas as pd
import pytest

from collectors import kma_hub, tide
from model import predict
from verify import spatial

AWS_TXT = """#START7777
#--------------------------------------------------------------------------------------------------
#  YYMMDDHHMI, STN, WD1, WS1, WDS, WSS, WD10, WS10, TA, RE, RN-15m, RN-60m, RN-12H, RN-DAY, HM, PA, PS, TD,
#        KST,  ID,deg, m/s, deg, m/s, deg, m/s,  C,  ,  mm,  mm,  mm,  mm,  %, hPa, hPa,  C,
202407150300, 159, 200, 3.1, 210, 4.0, 205, 3.0, 24.1, 1, 5.0, 12.5, 30.0, 40.0, 95, 1002.1, 1005.0, 23.0,=
202407150300, 902, 180, 2.0, 190, 3.0, 185, 2.5, 23.9, 1, 8.0, 22.0, 50.0, 60.0, 97, -99.0, 1004.0, 23.1,=
202407150300, 108, 90, 1.0, 95, 1.5, 92, 1.2, 25.0, 0, 0.0, 0.0, 0.0, 0.0, 70, 1000.0, 1003.0, 19.0,=
#7777END
"""

BUOY_TXT = """#START7777
# TM            STN    WD   WS   GST  PA      HM   TA    TW    WH_MAX WH_SIG WH_AVE WP   WO
202407150300  22104   200  8.1  10.2 1001.5  95   24.0  25.1  3.2    2.1    1.5    7.0  190
202407150300  22189   190  6.0  -99.0 1002.0 90   23.5  24.0  2.0    1.4    1.0    6.0  180
#7777END
"""

STN_TXT = """#START7777
# STN  LON       LAT      STN_SP  HT   STN_KO
  159  129.0320  35.1047  ASOS    69.6 부산
  902  129.1000  35.2000  AWS     10.0 기장 일광
  108  126.9658  37.5714  ASOS    85.8 서울
#7777END
"""


def test_parse_aws():
    df = kma_hub.parse_text(AWS_TXT)
    assert len(df) == 3 and "RN-60M" in df.columns
    assert df.loc[df["STN"] == 902, "RN-60M"].iloc[0] == 22.0
    assert pd.isna(df.loc[df["STN"] == 902, "PA"].iloc[0])        # -99.0 → 결측
    assert df["tm"].iloc[0] == pd.Timestamp("2024-07-15 03:00")


def test_parse_buoy_whitespace():
    df = kma_hub.parse_text(BUOY_TXT)
    assert list(df["STN"]) == [22104, 22189] and df["WH_SIG"].iloc[0] == 2.1


def test_parse_failure_is_loud():
    with pytest.raises(kma_hub.ParseError):
        kma_hub.parse_text("# 이상한 머리줄\n202407150300 1 2 3\n")


def test_empty_ok():
    assert kma_hub.parse_text("#START7777\n#7777END\n").empty


def test_collect_filters_to_bbox(tmp_path, monkeypatch):
    monkeypatch.setattr(kma_hub, "DATA", tmp_path)
    monkeypatch.setenv("KMA_APIHUB_KEY", "x")

    def fake(url, params, **kw):
        return {kma_hub.AWS_URL: AWS_TXT, kma_hub.BUOY_URL: BUOY_TXT, kma_hub.STN_URL: STN_TXT}[url]
    monkeypatch.setattr(kma_hub, "get_text", fake)
    kma_hub.collect([pd.Timestamp("2024-07-15 03:00").to_pydatetime()])
    aws = pd.read_csv(tmp_path / "aws" / "2024-07.csv.gz")
    assert set(aws["STN"]) == {159, 902}                    # 서울(108) 제외
    assert len(pd.read_csv(tmp_path / "buoy" / "2024-07.csv.gz")) == 2
    # 이미 있는 시각은 다시 부르지 않는다
    calls = kma_hub.collect([pd.Timestamp("2024-07-15 03:00").to_pydatetime()])
    assert calls == 0


def test_tide_normalize():
    js = {"header": {"resultCode": "00"}, "body": {"items": {"item": [
        {"obsvtrNm": "부산", "lat": 35.09, "lot": 129.03, "predcDt": "2024-07-15 04:12",
         "extrSe": "고조", "predcTdlvVl": 120},
        {"obsvtrNm": "부산", "lat": 35.09, "lot": 129.03, "predcDt": "2024-07-15 10:30",
         "extrSe": "저조", "predcTdlvVl": 15}]}}}
    df = tide.normalize(tide.items(js), "busan")
    assert list(df["kind"]) == ["high", "low"] and list(df["level_cm"]) == [120, 15]


def test_hidden_heavy_and_tide_flag(tmp_path):
    aws = pd.DataFrame({"valid": pd.to_datetime(["2024-07-15 03:00"] * 2), "STN": [159, 902],
                        "rn60": [0.0, 22.0]})
    obs = pd.DataFrame({"valid": pd.to_datetime(["2024-07-15 03:00"] * 3), "obs_p": [0, 0.5, 0]})
    m = spatial.hidden_heavy(aws, obs)
    assert bool(m["hidden"].iloc[0])

    (tmp_path / "tide").mkdir()
    pd.DataFrame({"station": ["busan"], "tm": ["2024-07-15 04:12"], "kind": ["high"],
                  "level_cm": [120]}).to_csv(tmp_path / "tide" / "2024-07.csv", index=False)
    fc = pd.DataFrame({"station": ["busan", "busan"], "valid": pd.to_datetime(["2024-07-15 03:00",
                                                                               "2024-07-15 09:00"]),
                       "강수_q90": [15.0, 15.0], "P1": [0.8, 0.8]})
    out = predict.add_tide(fc, tmp_path)
    assert list(out["만조겹침"]) == [True, False]


def test_site_build(tmp_path):
    from web import build
    root = tmp_path
    (root / "forecasts").mkdir()
    pd.DataFrame({"station": ["busan", "busan"], "valid": ["2024-07-15 03:00", "2024-07-15 04:00"],
                  "기온": [24.0, 23.5], "P1": [0.7, float("nan")], "P10": [0.6, 0.1], "P10_경보": [True, False],
                  "강수_중앙": [3.0, 0.0], "강수_q90": [15.0, 1.0], "만조겹침": [True, False],
                  "모드": ["보정모델"] * 2}).to_csv(root / "forecasts" / "latest.csv", index=False)
    (root / "reports").mkdir()
    (root / "reports" / "spatial_latest.md").write_text("# 제목\n\n| a | b |\n|---|---|\n| 1 | <x> |\n",
                                                        encoding="utf-8")
    out = build.build(root, tmp_path / "docs")
    html = out.read_text(encoding="utf-8")
    assert "/*__DATA__*/null" not in html and "NaN" not in html.split("const D =")[1][:5000]
    assert "&lt;x&gt;" in html and "부산" in html
