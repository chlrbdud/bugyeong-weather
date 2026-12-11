"""2026-12-11 probe 로그에서 가져온 실제 응답 모양."""
import pandas as pd

from collectors import kma_hub as K
from collectors import tide as T

AWS = """#START7777
#  RN-60m : 60분 누적 강수량 (mm)
# YYMMDDHHMI   STN    WD1    WS1    WDS    WSS   WD10   WS10     TA     RE RN-15m RN-60m RN-12H RN-DAY     HM     PA     PS     TD
#        KST    ID    deg    m/s    deg    m/s    deg    m/s      C      1     mm     mm     mm     mm      %    hPa    hPa     C
202612111500,42,346.2,3.8,341.5,4.9,325.6,3.8,7.8,-99.9,0.0,0.0,0.5,3.6,84.8,1026.4,1026.7,5.4,=
202612111500,43,329.2,5.5,328.8,6.9,329.0,4.7,9.9,-99.9,0.0,0.0,0.0,0.0,74.0,1026.0,1026.1,5.5,=
#7777END"""

BUOY = """#START7777
#  1. TM      : 관측시간 (KST)
#  2. STN     : BUOY 지점 ID
#  3. WD1     : 센서1의 풍향 (degree)
#  4. WS1     : 센서1의 풍속 (m/s)
#  5. WS1_GST : 센서1의 GUST 풍속 (m/s)
#  6. WD2     : 센서2의 풍향 (degree)
#  7. WS2     : 센서2의 풍속 (m/s)
#  8. WS2_GST : 센서2의 GUST 풍속 (m/s)
#  9. PA      : 해면기압 (hPa)
# 10. HM      : 상대습도 (%)
# 11. TA      : 기온 (C)
# 12. TW      : 해수면 온도 (C)
# 13. WH_MAX  : 최대파고 (m)
# 14. WH_SIG  : 유의파고 (m)
# 15. WH_AVE  : 평균파고 (m)
# 16. WP      : 파주기 (sec)
# 17. WO      : 파향 (degree)
#234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123
202612111500 22104 300 5.1 7.0 -99 -99 -99 1026.1 70 9.1 15.2 1.8 1.1 0.8 6.0 20
#7777END"""

TIDE = [{'obsvtrNm': '부산', 'lot': 129.03527, 'lat': 35.09638, 'predcDt': '2026-12-11 03:02', 'predcTdlvVl': 16.0, 'extrSe': '2'},
        {'obsvtrNm': '부산', 'lot': 129.03527, 'lat': 35.09638, 'predcDt': '2026-12-11 09:39', 'predcTdlvVl': 113.0, 'extrSe': '1'},
        {'obsvtrNm': '부산', 'lot': 129.03527, 'lat': 35.09638, 'predcDt': '2026-12-11 15:43', 'predcTdlvVl': 16.0, 'extrSe': '4'},
        {'obsvtrNm': '부산', 'lot': 129.03527, 'lat': 35.09638, 'predcDt': '2026-12-11 21:37', 'predcTdlvVl': 101.0, 'extrSe': '3'}]


def test_aws_real():
    d = K.parse_text(AWS)
    assert list(d["STN"]) == [42, 43] and "RN-60M" in d and d["TA"].iloc[1] == 9.9
    assert d["RE"].isna().all() and d["tm"].iloc[0] == pd.Timestamp("2026-12-11 15:00")


def test_buoy_numbered_header():
    d = K.parse_text(BUOY)
    assert d["STN"].iloc[0] == 22104 and d["WH_SIG"].iloc[0] == 1.1 and pd.isna(d["WD2"].iloc[0])


def test_buoy_duplicate_header_line():
    # 2026-12-11 probe #5 실제 응답: 번호 설명 뒤에 이름이 겹치는 열 이름 줄이 붙어 옴
    text = BUOY.replace("#7777END", "") .replace(
        "202612111500", "# YYMMDDHHMI STN WD1 WS1 WS1 WD2 WS2 WS2 PA HM TA TW WH WH WH WP WO\n"
        "# KST ID deg m/s GST deg m/s GST hPa % C C MAX SIG AVE sec deg\n202612111500") + "#7777END"
    d = K.parse_text(text)
    assert d["STN"].iloc[0] == 22104 and d["WH_SIG"].iloc[0] == 1.1 and d["WS1_GST"].iloc[0] == 7.0


def test_tide_extrse():
    t = T.normalize(TIDE, "busan")
    assert list(t["kind"]) == ["low", "high", "low", "high"] and t["level_cm"].max() == 113


def test_station_403_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "DATA", tmp_path)
    def deny(*a, **k):
        raise SystemExit("API허브 인증 실패 403")
    monkeypatch.setattr(K, "get_text", deny)
    assert K.aws_stations() is None


STN = """#START7777
# STN_ID : 지점번호
# LON : 경도(degree) / LAT : 위도(degree)
# STN_ID          LON          LAT STN_SP     HT
#    ID       degree       degree   code      m
   904  129.03000000  35.10000000   1    10.0
   905  126.50000000  37.50000000   1    20.0
#7777END"""


def test_station_stn_id_header():
    d = K.parse_text_station(STN)
    assert list(d["STN"]) == [904, 905] and d["LAT"].iloc[0] == 35.1


def test_truncated_response_is_error():
    import pytest
    with pytest.raises(K.ParseError):
        K.parse_text("#START7777\n")


def test_truncated_response_is_retried(monkeypatch):
    calls = []
    def fake(url, params):
        calls.append(1)
        return AWS.replace("#7777END", "") if len(calls) == 1 else AWS
    monkeypatch.setattr(K, "get_text", fake)
    monkeypatch.setattr(K.time, "sleep", lambda s: None)
    d = K._get_parsed("aws", "u", {})
    assert len(calls) == 2 and list(d["STN"]) == [42, 43]
