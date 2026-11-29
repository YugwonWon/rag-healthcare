#!/bin/bash
# =====================================================
# 네이티브 FastAPI 실행 래퍼 (launchd가 이 스크립트를 KeepAlive로 관리)
# Docker 없이 uvicorn을 호스트에서 직접 실행한다.
#  - .env.local 로드(KURE 임베딩·Gemma 모델·DB·컬렉션 등)
#  - EMBEDDING_DEVICE=mps 강제(Metal 가속; Docker의 CPU 제약이 사라짐)
#  - Ollama/사이드카(MeloTTS·STT)는 이미 호스트 네이티브라 localhost로 접근
#  - 공개 노출은 nginx(:8080) → :8000 → Tailscale Funnel 체인(이 스크립트 밖)
# uvicorn을 exec(foreground)로 실행해야 launchd가 프로세스를 추적/재기동한다.
# =====================================================
set -a
cd "$(dirname "$0")/.." || exit 1
[ -f .env.local ] && source .env.local
set +a

# Docker에서만 CPU였고, 네이티브는 Metal(MPS) 사용 → 임베딩 속도 향상
export EMBEDDING_DEVICE=mps

exec .venv/bin/uvicorn app.main:app \
    --host 127.0.0.1 \
    --port "${API_PORT:-8000}"
