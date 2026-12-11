import gzip
import json

import numpy as np
import pandas as pd

from alerts import telegram
from collectors import radar as R
from model import nowcast


def fake_bin(dbz_fn):
    hdr = bytearray(1024)
    hdr[20:24] = np.array([R.NX, R.NY], "<i2").tobytes()
    z = np.full((R.NY, R.NX), -20000, "<i2")
    z = dbz_fn(z)
    return gzip.compress(bytes(hdr) + z.tobytes())


def test_decode_and_rain():
    def f(z):
        x, y = R.lcc(35.10, 129.03)              # 부산 둘레에 40dBZ
        i, j = int(x) - 1, int(y) - 1
        z[j - 10:j + 10, i - 10:i + 10] = 4000
        z[:5, :5] = -30000
        return z
    z = R.decode(fake_bin(f))
    r = R.to_rain(z)
    x, y = R.lcc(35.10, 129.03)
    assert 10 < r[int(y) - 1, int(x) - 1] < 15     # 40dBZ ≈ 11.5mm/h
    assert np.isnan(r[0, 0]) and r[100, 100] == 0


def test_motion_and_extrapolate():
    H, W = 126, 130
    yy, xx = np.mgrid[0:H, 0:W]
    blob = lambda cy, cx: 25 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 40)
    prev, cur = blob(52, 40), blob(52, 50)        # 20분에 동쪽 10칸 = 60km/h
    dx, dy = R.motion(prev, cur)
    assert (dx, dy) == (10, 0)
    cells = {"busan": (52.0, 65.0)}               # 비구름 동쪽 15칸(30km)
    t0 = pd.Timestamp("2026-07-01 12:05")
    nc = R.extrapolate(cur, cells, dx / 20, dy / 20, t0)
    assert list(nc["valid"]) == [pd.Timestamp("2026-07-01 13:00"), pd.Timestamp("2026-07-01 14:00"),
                                 pd.Timestamp("2026-07-01 15:00")]
    assert nc["radar_amt"].iloc[0] > 5             # 30분 안에 도착
    assert nc["radar_amt"].iloc[1] < nc["radar_amt"].iloc[0]   # 지나간 뒤 약해짐
    assert np.isnan(nc["radar_amt"].iloc[2])                   # 상류가 영역 밖이면 모른다고 냄 → 레이더 미반영


def fc_frame(now):
    v = pd.date_range(now.ceil("h"), periods=6, freq="h")
    df = pd.DataFrame({"station": "busan", "valid": v, "P1": 0.1, "P10": 0.0, "P30": 0.0,
                       "강수_중앙": 0.0, "강수_q90": 0.5, "P10_경보": False, "기온": 20.0})
    return df


def test_apply_radar_blend(tmp_path):
    now = pd.Timestamp("2026-07-01 12:20")
    d = tmp_path / "radar"
    d.mkdir()
    pd.DataFrame({"station": "busan", "valid": pd.date_range("2026-07-01 13:00", periods=3, freq="h"),
                  "radar_amt": [20, 8, 1], "radar_p1": [1.0, 0.9, 0.3], "radar_p10": [0.8, 0.2, 0.0],
                  "radar_tm": "2026-07-01 12:05"}).to_csv(d / "nowcast_latest.csv", index=False)
    out, used = nowcast.apply_radar(fc_frame(now), tmp_path, now)
    assert used
    first = out.iloc[0]
    assert first["P10"] > 0.5 and bool(first["P10_경보"]) and first["강수_q90"] >= first["강수_중앙"] > 10
    assert out.iloc[5]["레이더반영"] == 0 and out.iloc[5]["P10"] == 0
    # 오래된 레이더는 안 씀
    out2, used2 = nowcast.apply_radar(fc_frame(now), tmp_path, now + pd.Timedelta(hours=1))
    assert not used2 and out2["P10"].max() == 0


def test_telegram_alerts_dedupe(tmp_path):
    now = pd.Timestamp("2026-07-01 12:20")
    (tmp_path / "forecasts").mkdir()
    fc = fc_frame(now)
    fc.loc[1:2, "P10_경보"] = True
    fc.loc[1:2, "P10"] = 0.7
    fc["만조겹침"] = False
    fc.to_csv(tmp_path / "forecasts" / "latest.csv", index=False)
    (tmp_path / "data" / "aws").mkdir(parents=True)
    pd.DataFrame({"tm": ["202607011200", "202607011200"], "STN": [904, 905], "RN-60m": [35.5, 3.0]}) \
        .to_csv(tmp_path / "data" / "aws" / "2026-07.csv.gz", index=False)
    sent = []
    msgs = telegram.run(tmp_path, now=now, sender=sent.append)
    assert len(sent) == 1 and len(msgs) == 2
    assert "실측" in sent[0] and "904" in sent[0] and "시간당 10mm" in sent[0]
    assert sent[0].index("실측") < sent[0].index("시간당 10mm")     # 급한 것 먼저
    telegram.run(tmp_path, now=now + pd.Timedelta(minutes=20), sender=sent.append)
    assert len(sent) == 1                                          # 6시간 안엔 다시 안 보냄
    st = json.loads((tmp_path / "data" / "alerts_state.json").read_text())
    assert len(st) == 2
