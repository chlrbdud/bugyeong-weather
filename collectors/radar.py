"""레이더 초단기 강수 예측 (외삽 방식).

1. 기상청 API허브에서 HSR 레이더 합성(5분 간격, 500m 격자) 최신 장면과 20분 전 장면을 받는다.
2. 부울경 주변만 잘라 2km 격자로 줄이고 반사도(dBZ)를 강우강도(mm/h)로 바꾼다 (Z = 200·R^1.6).
3. 두 장면을 위상상관으로 맞대 비구름 전체의 이동 방향·속도를 구한다.
4. 지금 비 분포를 그 속도로 밀어 앞 3시간 각 지점의 시간 강수량과 P(≥1), P(≥10)을 낸다.
   시간이 갈수록 위치 오차가 커지니 지점 주변 반경을 넓혀 비율로 확률을 낸다.

비구름이 생기고 사라지는 것(발달·소멸)은 못 다룬다. 레이더 외삽은 보통 2~3시간까지만 쓸 만하다.

자료 형식: 머리 1024바이트 + int16 × 2305 × 2881 (값/100 = dBZ, 왼쪽 아래부터).
           람베르트 정각원추(기준 38°N 126°E, 기준격자 1121,1681, 500m).

출력:
  data/radar/nowcast_latest.csv      지점별 앞 3시간 레이더 예측
  data/radar/YYYY-MM.csv.gz          지점별 현재 강우강도·이동벡터 기록 (나중에 τ 맞추기용)
  forecasts/radar.png, radar.json    웹페이지 지도 겹치기용 현재 강우 영상

사용법: python -m collectors.radar  [--probe]
환경변수: KMA_APIHUB_KEY
"""
import argparse
import gzip
import io
import json
import math
import zipfile
from datetime import timedelta

import numpy as np
import pandas as pd

from collectors.common import DATA, ROOT, STATIONS, now_kst


# API허브 레이더 합성 파일 (명세서 확인: typ04, cmp=hsr — 2026-12-11 저장소 커밋 0faa464)
RADAR_URL = "https://apihub.kma.go.kr/api/typ04/url/rdr_cmp_file.php"
NX, NY, HEADER = 2305, 2881, 1024
BOX = {"lat": (34.2, 36.4), "lon": (127.6, 130.4)}   # 부울경 + 상류(남서쪽) 여유
COARSE = 4                                           # 500m × 4 = 2km
LAG_MIN = 20


# ---------------------------------------------------------------- 좌표
def lcc(lat, lon, grid_km=0.5, xo=1121.0, yo=1681.0):
    """위경도 → 레이더 격자 (1부터 세는 실수 좌표). 기상청 동네예보 격자와 같은 식, 격자 간격만 다름."""
    RE, SLAT1, SLAT2, OLON, OLAT = 6371.00877, 30.0, 60.0, 126.0, 38.0
    D = math.pi / 180.0
    re = RE / grid_km
    s1, s2, olon, olat = SLAT1 * D, SLAT2 * D, OLON * D, OLAT * D
    sn = math.log(math.cos(s1) / math.cos(s2)) / math.log(math.tan(math.pi / 4 + s2 / 2) / math.tan(math.pi / 4 + s1 / 2))
    sf = math.tan(math.pi / 4 + s1 / 2) ** sn * math.cos(s1) / sn
    ro = re * sf / math.tan(math.pi / 4 + olat / 2) ** sn
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    ra = re * sf / np.tan(np.pi / 4 + lat * D / 2) ** sn
    th = (lon * D - olon) * sn
    return ra * np.sin(th) + xo, ro - ra * np.cos(th) + yo


def crop_bounds():
    xs, ys = lcc([BOX["lat"][0], BOX["lat"][0], BOX["lat"][1], BOX["lat"][1]],
                 [BOX["lon"][0], BOX["lon"][1], BOX["lon"][0], BOX["lon"][1]])
    i0, i1 = int(xs.min()) - 1, int(xs.max()) + 1
    j0, j1 = int(ys.min()) - 1, int(ys.max()) + 1
    i0, j0 = i0 - i0 % COARSE, j0 - j0 % COARSE
    i1, j1 = i1 + (-i1) % COARSE, j1 + (-j1) % COARSE
    return max(i0, 0), min(i1, NX), max(j0, 0), min(j1, NY)


# ---------------------------------------------------------------- 읽기
def decode(raw: bytes) -> np.ndarray:
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read(z.namelist()[0])
    if len(raw) < HEADER + NX * NY * 2:
        raise ValueError(f"레이더 파일 크기 이상: {len(raw)}바이트 (응답 앞부분: {raw[:200]!r})")
    nx, ny = np.frombuffer(raw[20:24], "<i2")
    if (nx, ny) != (NX, NY):
        raise ValueError(f"머리 정보의 격자 수가 예상과 다름: {nx}×{ny}")
    z = np.frombuffer(raw[HEADER:HEADER + NX * NY * 2], "<i2").reshape(NY, NX)   # 행 0 = 남쪽
    return z


def to_rain(z: np.ndarray) -> np.ndarray:
    """int16 → 강우강도 mm/h. 관측 밖·무자료는 NaN, 최소값(-20000)은 0."""
    z = z.astype(np.float32)
    nan = z <= -25000
    dbz = z / 100.0
    r = np.where(dbz < 10, 0.0, (10 ** (dbz / 10) / 200.0) ** (1 / 1.6))   # 10dBZ 미만은 무강수로
    r = np.minimum(r, 150.0)
    r[nan] = np.nan
    return r


def crop_coarse(r: np.ndarray, b) -> np.ndarray:
    i0, i1, j0, j1 = b
    c = r[j0:j1, i0:i1]
    h, w = c.shape[0] // COARSE, c.shape[1] // COARSE
    c = c[:h * COARSE, :w * COARSE].reshape(h, COARSE, w, COARSE)
    return np.nanmean(c, axis=(1, 3))


def fetch(tm) -> np.ndarray:
    import requests
    from collectors.kma_hub import hub_key as key
    r = requests.get(RADAR_URL, params={"tm": tm.strftime("%Y%m%d%H%M"), "data": "bin", "cmp": "hsr",
                                        "authKey": key()}, timeout=(10, 60))
    r.raise_for_status()
    return decode(r.content)


def latest_pair(now):
    """가장 최근 장면과 LAG_MIN분 전 장면. 자료가 늦게 올라오니 10분 전부터 거슬러 찾는다."""
    t = now - timedelta(minutes=now.minute % 5 + 10)
    last = None
    for k in range(3):
        tk = t - timedelta(minutes=5 * k)
        try:
            a = fetch(tk)
            b = fetch(tk - timedelta(minutes=LAG_MIN))
            return tk, a, b
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"레이더 장면을 못 받음: {last}")


# ---------------------------------------------------------------- 이동·외삽
def motion(prev: np.ndarray, cur: np.ndarray, max_shift: int = 15) -> tuple[float, float]:
    """위상상관으로 prev→cur 이동량(격자칸, 동쪽·북쪽 +). 비가 거의 없으면 (0, 0)."""
    a, b = np.nan_to_num(prev), np.nan_to_num(cur)
    if (a > 0.5).mean() < 0.01 or (b > 0.5).mean() < 0.01:
        return 0.0, 0.0
    a, b = np.log1p(a), np.log1p(b)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fft2(a * win) * np.conj(np.fft.fft2(b * win))
    c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    c = np.fft.fftshift(c)
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    sub = c[cy - max_shift:cy + max_shift + 1, cx - max_shift:cx + max_shift + 1]
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
    # fft 정의상 a가 b에서 (dy,dx)만큼 떨어진 위치 → b(현재)는 a 대비 −(dy,dx) 이동
    return float(-(dx - max_shift)), float(-(dy - max_shift))


def station_cells(b):
    i0, _, j0, _ = b
    out = {}
    for key, s in STATIONS.items():
        x, y = lcc(s["lat"], s["lon"])
        out[key] = ((float(y) - 1 - j0) / COARSE, (float(x) - 1 - i0) / COARSE)   # (행, 열)
    return out


def extrapolate(cur: np.ndarray, cells: dict, u: float, v: float, t0, hours: int = 3) -> pd.DataFrame:
    """u, v = 2km 격자칸/분. 10분 간격으로 지점 상류를 거슬러 표본을 뽑아 시간별로 합친다."""
    rows = []
    H, W = cur.shape
    yy, xx = np.mgrid[0:H, 0:W]
    first = (t0 + timedelta(hours=1)).replace(minute=0)      # 다음 정시부터 시간 단위로 낸다
    for st, (r0, c0) in cells.items():
        for k in range(hours):
            hs, he = first + timedelta(hours=k - 1), first + timedelta(hours=k)
            amt, p1, p10, ok = 0.0, [], [], True
            for m in range(10, 61, 10):
                t = hs + timedelta(minutes=m)
                lead = (t - t0).total_seconds() / 60
                if lead <= 0:
                    continue
                rad = (3.0 + 0.15 * lead) / 2.0                 # km → 2km 칸, 시간 지날수록 넓게
                rr, cc = r0 - v * lead, c0 - u * lead
                m_ = (yy - rr) ** 2 + (xx - cc) ** 2 <= rad ** 2
                vals = cur[m_]
                vals = vals[~np.isnan(vals)]
                if len(vals) < 3:
                    ok = False
                    break
                amt += vals.mean() * 10 / 60
                p1.append((vals >= 1).mean())
                p10.append((vals >= 10).mean())
            rows.append({"station": st, "valid": he, "radar_amt": amt if ok and p1 else np.nan,
                         "radar_p1": float(np.mean(p1)) if ok and p1 else np.nan,
                         "radar_p10": float(np.mean(p10)) if ok and p10 else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 지도 영상
def overlay(r_full: np.ndarray, out_dir, tm, u_kmh, v_kmh):
    from PIL import Image
    lats = np.linspace(BOX["lat"][1], BOX["lat"][0], 440)
    lons = np.linspace(BOX["lon"][0], BOX["lon"][1], 420)
    LON, LAT = np.meshgrid(lons, lats)
    x, y = lcc(LAT, LON)
    i = np.clip(np.round(x - 1).astype(int), 0, NX - 1)
    j = np.clip(np.round(y - 1).astype(int), 0, NY - 1)
    r = r_full[j, i]
    rgba = np.zeros(r.shape + (4,), np.uint8)
    levels = [(0.1, (160, 210, 255, 120)), (1, (80, 160, 255, 160)), (5, (40, 200, 80, 180)),
              (10, (250, 210, 40, 200)), (20, (250, 120, 30, 210)), (30, (220, 30, 30, 220)),
              (50, (160, 30, 160, 230))]
    for thr, col in levels:
        rgba[np.nan_to_num(r) >= thr] = col
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_dir / "radar.png", optimize=True)
    (out_dir / "radar.json").write_text(json.dumps({
        "time": tm.strftime("%Y-%m-%d %H:%M"), "bounds": [[BOX["lat"][0], BOX["lon"][0]], [BOX["lat"][1], BOX["lon"][1]]],
        "move_kmh": round(math.hypot(u_kmh, v_kmh), 1),
        "move_to_deg": round((math.degrees(math.atan2(u_kmh, v_kmh)) + 360) % 360)}, ensure_ascii=False))


def run(now=None, out_forecasts=None):
    now = now or now_kst().replace(tzinfo=None, second=0, microsecond=0)
    tm, a, b = latest_pair(now)
    rf_cur, rf_prev = to_rain(a), to_rain(b)
    bnd = crop_bounds()
    cur, prev = crop_coarse(rf_cur, bnd), crop_coarse(rf_prev, bnd)
    dx, dy = motion(prev, cur)
    u, v = dx / LAG_MIN, dy / LAG_MIN                         # 칸/분
    cells = station_cells(bnd)
    nc = extrapolate(cur, cells, u, v, tm)
    nc["radar_tm"] = tm.strftime("%Y-%m-%d %H:%M")
    d = DATA / "radar"
    d.mkdir(parents=True, exist_ok=True)
    nc.to_csv(d / "nowcast_latest.csv", index=False, float_format="%.3f")
    # 기록
    rec = []
    for st, (r0, c0) in cells.items():
        H, W = cur.shape
        yy, xx = np.mgrid[0:H, 0:W]
        near = cur[((yy - r0) ** 2 + (xx - c0) ** 2) <= 1.5 ** 2]
        wide = cur[((yy - r0) ** 2 + (xx - c0) ** 2) <= 25 ** 2]
        rec.append({"tm": tm.strftime("%Y-%m-%d %H:%M"), "station": st, "rate_now": np.nanmean(near),
                    "wet_frac_50km": float(np.nanmean(wide >= 1)), "u_kmh": u * 2 * 60, "v_kmh": v * 2 * 60})
    rec = pd.DataFrame(rec)
    f = d / f"{tm:%Y-%m}.csv.gz"
    if f.exists():
        rec = pd.concat([pd.read_csv(f), rec]).drop_duplicates(["tm", "station"], keep="last")
    rec.to_csv(f, index=False, float_format="%.3f")
    overlay(rf_cur, out_forecasts or (ROOT / "forecasts"), tm, u * 2 * 60, v * 2 * 60)
    print(f"[RADAR] {tm:%Y-%m-%d %H:%M} 이동 {math.hypot(u, v) * 120:.0f}km/h, "
          f"부울경 50km 안 비 면적 {rec['wet_frac_50km'].mean():.0%}")
    return nc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args(argv)
    if a.probe:
        import requests
        from collectors.kma_hub import hub_key as key
        t = now_kst().replace(tzinfo=None) - timedelta(minutes=15)
        t = t - timedelta(minutes=t.minute % 5)
        r = requests.get(RADAR_URL, params={"tm": t.strftime("%Y%m%d%H%M"), "data": "bin", "cmp": "hsr",
                                            "authKey": key()}, timeout=120)
        print(r.status_code, r.headers.get("content-type"), len(r.content), r.content[:120])
        z = decode(r.content)
        print("격자", z.shape, "값 범위", int(z.min()), int(z.max()))
        return
    run()


if __name__ == "__main__":
    main()
