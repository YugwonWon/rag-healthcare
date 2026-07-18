#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────
# 데모 워치독 — 공개 URL 헬스를 주기 점검하고, 끊기면 체인을 따라 자동 복구.
#   백엔드(app) 다운/행 → 네이티브 uvicorn(launchd) 재기동
#   백엔드 정상인데 공개 URL만 실패 → Tailscale Funnel 재활성화
#   STT/TTS 사이드카 다운 → launchd kickstart
# launchd(com.healthcare-rag.watchdog)에서 60초 간격으로 실행. 정상이면 즉시 종료.
#
# 2026-07: Docker → 네이티브(호스트 uvicorn) 전환. Docker VM 멈춤 실패모드를
# 없애기 위해 앱을 launchd(com.healthcare-rag.native)로 직접 관리한다. 따라서
# 워치독의 백엔드 복구도 `docker compose up`이 아니라 launchd kickstart로 바뀜.
# 공개 노출 체인: Tailscale Funnel → nginx(:8080) → uvicorn(:8000).
# ──────────────────────────────────────────────────────────────────────────
export PATH="/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"

PUBLIC_URL="https://yugwon-macmini.tail7f37ba.ts.net/health"   # Tailscale Funnel
LOCAL_URL="http://localhost:8000/health"
LOG="/Users/yugwon/Projects/rag-healthcare/logs/watchdog.log"
TS="/usr/local/bin/tailscale"
UID_NUM="$(id -u)"
NATIVE_SVC="gui/${UID_NUM}/com.healthcare-rag.native"

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# 공개 URL 200 이면 모든 게 정상 — 빠르게 종료 (대부분의 호출이 여기서 끝남)
code=$(curl -s -m 8 -H "ngrok-skip-browser-warning: true" -o /dev/null -w '%{http_code}' "$PUBLIC_URL" 2>/dev/null)
[ "$code" = "200" ] && exit 0

log "⚠️ 공개 URL 비정상(code=$code) — 복구 점검 시작"

# 1) 로컬 백엔드(8000) 점검 → 네이티브 uvicorn(launchd) 재기동
if ! curl -s -m 5 -o /dev/null "$LOCAL_URL" 2>/dev/null; then
  log "  백엔드(8000) 무응답 → 네이티브 uvicorn 재기동(launchd kickstart)"
  launchctl kickstart -k "$NATIVE_SVC" 2>> "$LOG"
  # KURE 임베딩 로딩 포함 기동에 ~20초 → 넉넉히 대기
  for i in $(seq 1 40); do curl -s -m 4 -o /dev/null "$LOCAL_URL" 2>/dev/null && { log "  백엔드 복구됨(${i}x3s)"; break; }; sleep 3; done
fi

# 2) 로컬은 정상인데 공개 URL 실패 → Tailscale Funnel 재활성화 (nginx가 :8080)
if curl -s -m 5 -o /dev/null "$LOCAL_URL" 2>/dev/null; then
  pcode=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$PUBLIC_URL" 2>/dev/null)
  if [ "$pcode" != "200" ]; then
    log "  백엔드 정상이나 공개 URL 실패(code=$pcode) → Tailscale Funnel 재활성화"
    "$TS" funnel --bg 8080 >> "$LOG" 2>&1
  fi
fi

# 3) 사이드카(STT/TTS) 점검 → launchd kickstart
if ! curl -s -m 3 -o /dev/null http://localhost:8181/health 2>/dev/null; then
  log "  TTS(8181) 무응답 → melo-sidecar 재시작"
  launchctl kickstart -k "gui/${UID_NUM}/com.healthcare-rag.melo-sidecar" 2>> "$LOG"
fi
if ! curl -s -m 3 -o /dev/null http://localhost:8182/health 2>/dev/null; then
  log "  STT(8182) 무응답 → stt-sidecar 재시작"
  launchctl kickstart -k "gui/${UID_NUM}/com.healthcare-rag.stt-sidecar" 2>> "$LOG"
fi

# 최종 상태 한 줄
final=$(curl -s -m 8 -H "ngrok-skip-browser-warning: true" -o /dev/null -w '%{http_code}' "$PUBLIC_URL" 2>/dev/null)
log "복구 점검 완료 — 공개 URL code=$final"
