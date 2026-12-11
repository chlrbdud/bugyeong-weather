"""국립해양조사원 조석예보(고·저조) 수집. '호우 + 만조' 침수 위험 표시용.

조석은 천문 계산이라 날씨 모델의 입력이 아니라, 보정 예보 옆에 '만조 겹침' 경고를 붙이는 데만 쓴다.

호출 주소와 지점 코드는 공개 페이지에 명시돼 있지 않아 아래 상수로 빼 뒀다.
네가 성공한 호출의 주소(키 빼고)와 다르면 TIDE_HILO_URL만 고치면 된다.
응답 필드 이름은 자동으로 찾는다(시각처럼 생긴 값 + 고/저 구분 + 조위).

사용법:
    python -m collectors.tide            # 오늘부터 3일
    python -m collectors.tide probe      # 응답 원문 일부 출력
환경변수: KMA_SERVICE_KEY (공공데이터포털 키, 기존 것)
"""
import sys
from datetime import timedelta

import pandas as pd

from collectors.common import DATA, get_json, now_kst, service_key

# 확인 필요: 네가 호출에 성공한 주소로 맞출 것
TIDE_HILO_URL = "https://apis.data.go.kr/1192136/tideFcstHghLw/GetTideFcstHghLwApiService"

# 국립해양조사원 조석예보 지점 코드 (2026-12-11 응답의 obsvtrNm으로 확인).
# 창원은 마산 관측소(DT_0062)를 쓴다. DT_0029는 거제도라 창원 대신 쓰면 안 된다.
TIDE_STATIONS = {"busan": "DT_0005", "ulsan": "DT_0020", "changwon": "DT_0062"}


def items(js: dict) -> list[dict]:
    """공공데이터포털 응답 구조가 서비스마다 달라 items 목록을 찾아 내려간다."""
    stack = [js]
    while stack:
        x = stack.pop()
        if isinstance(x, list) and x and isinstance(x[0], dict):
            return x
        if isinstance(x, dict):
            for k in ("item", "items", "body", "response", "data", "result"):
                if k in x:
                    v = x[k]
                    if isinstance(v, dict) and "item" not in v and k == "item":
                        return [v]
                    stack.append(v)
    return []


def normalize(rows: list[dict], station: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    tcol = hcol = kcol = None
    for c in df.columns:
        s = df[c].astype(str)
        if tcol is None and s.str.match(r"^\d{4}-?\d{2}-?\d{2}[ T]?\d{2}:?\d{2}").mean() > 0.8:
            tcol = c
        elif kcol is None and s.str.contains("고|저|High|Low|HIGH|LOW").mean() > 0.8:
            kcol = c
    for c in df.columns:
        if c in (tcol, kcol):
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        # 조위(cm)는 하루 안에서도 수십 cm 이상 오르내린다. 위경도는 값이 변하지 않아 걸러진다.
        if v.notna().mean() > 0.8 and (v.max() - v.min()) > 20:
            hcol = c
            break
    if tcol is None or (kcol is None and hcol is None):
        raise RuntimeError(f"조석 응답 필드 해석 실패: {list(df.columns)} / 첫 행 {rows[0]}")
    level = pd.to_numeric(df[hcol], errors="coerce") if hcol else None
    if kcol is not None:
        kind = df[kcol].astype(str).map(lambda s: "high" if ("고" in s or "H" in s.upper()) else "low")
    else:
        # 국립해양조사원 extrSe: 1·3 = 고조, 2·4 = 저조 (2026-12-11 부산 응답으로 확인: 1→113cm, 2→16cm)
        # 코드 뜻이 바뀌어도 틀리지 않게 조위로 한 번 더 확인하고, 어긋나면 조위 기준을 쓴다.
        by_level = (level > level.median()).map({True: "high", False: "low"})
        code = pd.to_numeric(df.get("extrSe"), errors="coerce") if "extrSe" in df else None
        if code is not None and code.notna().all():
            by_code = (code % 2 == 1).map({True: "high", False: "low"})
            kind = by_code if (by_code == by_level).mean() >= 0.75 else by_level
        else:
            kind = by_level
    out = pd.DataFrame({"station": station,
                        "tm": pd.to_datetime(df[tcol].astype(str).str.replace("T", " "), errors="coerce"),
                        "kind": kind,
                        "level_cm": level if level is not None else pd.NA})
    return out.dropna(subset=["tm"])


def fetch(code: str, day: str) -> list[dict]:
    js = get_json(TIDE_HILO_URL, {"serviceKey": service_key(), "type": "json", "obsCode": code,
                                  "reqDate": day, "pageNo": 1, "numOfRows": 50})
    return items(js)


def main(argv):
    today = now_kst().date()
    if argv and argv[0] == "probe":
        for st, code in TIDE_STATIONS.items():
            rows = fetch(code, today.strftime("%Y%m%d"))
            print(st, code, "→", rows[0].get("obsvtrNm") if rows else "응답 없음", f"({len(rows)}건)")
            if rows:
                print(normalize(rows, st).to_string(index=False))
        return
    frames = []
    for st, code in TIDE_STATIONS.items():
        for d in range(3):
            day = (today + timedelta(days=d)).strftime("%Y%m%d")
            try:
                frames.append(normalize(fetch(code, day), st))
            except Exception as e:  # noqa: BLE001
                print(f"[TIDE] {st} {code} {day} 실패: {e}")
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise SystemExit("조석 자료 없음 — 주소·지점코드 확인 필요 (python -m collectors.tide probe)")
    df = pd.concat(frames)
    out = DATA / "tide" / f"{today:%Y-%m}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df["tm"] = df["tm"].dt.strftime("%Y-%m-%d %H:%M")
    if out.exists():
        df = pd.concat([pd.read_csv(out), df])
    df.drop_duplicates(["station", "tm"], keep="last").sort_values(["station", "tm"]).to_csv(out, index=False)
    print(f"[TIDE] {len(df)}행")


if __name__ == "__main__":
    main(sys.argv[1:])
