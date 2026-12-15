#!/usr/bin/env bash
# 수집 실행의 자료 커밋·푸시를 충돌 없이 끝낸다.
#
# 왜 필요한가: 실행은 큐에서 기다릴 수 있고(같은 concurrency 그룹), 시작할 때 체크아웃하는
# 커밋은 '실행이 만들어진 시점'의 main이다. 그사이 다른 실행이 같은 자료 파일
# (data/radar/YYYY-MM.csv.gz, nowcast_latest.csv 같은 gzip·csv)을 밀어 넣으면
# git pull --rebase 는 그 파일에서 충돌해 실행이 실패한다 (run 49476152552, 2026-12-15 15:06 KST).
#
# 그래서 다시 붙이려 들지 않고, 최신 main으로 옮긴 뒤 이번 실행의 산출물을 그 위에서
# 다시 만든다. 수집기는 기존 파일에 이어 쓰므로(radar는 (tm, station) 기준으로 합친다)
# 다른 실행이 넣은 행을 잃지 않는다. 푸시도 몇 번 다시 시도한다.
#
# 사용법: commit_data.sh "<커밋 메시지 앞부분>" <올릴 경로> [<경로> ...]
#   REBUILD 환경변수: 최신 main으로 옮긴 뒤 다시 돌릴 명령 (없으면 산출물을 버리고 끝낸다)
#   TRIES 환경변수:   시도 횟수 (기본 4)
set -uo pipefail

PREFIX="${1:?커밋 메시지 앞부분이 필요하다}"
shift
REBUILD="${REBUILD:-}"
TRIES="${TRIES:-4}"

git config user.name "collector-bot"
git config user.email "actions@users.noreply.github.com"

rebuild() {
  if [ -z "$REBUILD" ]; then
    echo "::warning::최신 main으로 옮겼고 다시 만들 명령이 없다 — 이번 산출물은 버린다"
    return 1
  fi
  echo "다시 만들기: $REBUILD"
  bash -c "$REBUILD" || { echo "::warning::다시 만들기 실패 — 이번 산출물은 버린다"; return 1; }
}

for try in $(seq 1 "$TRIES"); do
  if ! git fetch --quiet origin main; then
    echo "fetch 실패 (try $try)"; sleep $((try * 5)); continue
  fi

  if [ "$(git rev-parse HEAD)" != "$(git rev-parse FETCH_HEAD)" ]; then
    echo "main이 앞서 있음: $(git rev-parse --short HEAD) → $(git rev-parse --short FETCH_HEAD) (try $try)"
    git reset --hard --quiet FETCH_HEAD
    rebuild || { echo "커밋할 자료 없음"; exit 0; }
  fi

  for p in "$@"; do
    if [ -e "$p" ]; then git add -A -- "$p" || true; fi
  done
  if git diff --cached --quiet; then
    echo "커밋할 자료 없음"
    exit 0
  fi
  git commit --quiet -m "$PREFIX $(TZ=Asia/Seoul date +'%Y-%m-%d %H:%M') KST" || true

  if git push --quiet origin HEAD:main; then
    echo "푸시 완료 (try $try)"
    exit 0
  fi
  echo "푸시 실패 (try $try)"; sleep $((try * 5))
done

echo "::error::커밋·푸시를 ${TRIES}번 시도해도 실패"
exit 1
