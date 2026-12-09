#!/bin/bash
# STT 사이드카 실행 (호스트 MLX, Metal GPU).
# 메인 앱은 settings.STT_SIDECAR_URL(기본 http://127.0.0.1:8182/transcribe)로 호출.
# 모델은 STT_MLX_REPO로 고른다. 환경변수가 없으면 .env.local의 STT_MLX_REPO 줄을 따르고, 그 줄도
# 없으면 Whisper turbo다. Cohere Transcribe 저장소면 .venv-stt-cohere(mlx-audio)로 띄운다.
# 사전: ./scripts/setup_stt_sidecar.sh (Cohere는 ./scripts/setup_stt_sidecar.sh cohere)

set -e

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${STT_MLX_REPO:-}" ] && [ -f "$PROJECT/.env.local" ]; then
    STT_MLX_REPO="$(sed -n 's/^STT_MLX_REPO=//p' "$PROJECT/.env.local" | tail -n 1 | tr -d '"')"
fi
export STT_MLX_REPO="${STT_MLX_REPO:-mlx-community/whisper-large-v3-turbo}"
case "$STT_MLX_REPO" in
    *cohere*) VENV="${STT_VENV:-$PROJECT/.venv-stt-cohere}"; SETUP="./scripts/setup_stt_sidecar.sh cohere" ;;
    *)        VENV="${STT_VENV:-$PROJECT/.venv-stt}";        SETUP="./scripts/setup_stt_sidecar.sh" ;;
esac
export STT_PORT="${STT_PORT:-8182}"
export STT_LANGUAGE="${STT_LANGUAGE:-ko}"

if [ ! -x "$VENV/bin/python" ]; then
    echo "❌ $VENV 가 없습니다. 먼저 $SETUP 를 실행하세요."
    exit 1
fi

echo "▶ STT 사이드카 시작: http://127.0.0.1:${STT_PORT} (mlx=${STT_MLX_REPO})"
exec "$VENV/bin/python" "$PROJECT/scripts/stt_sidecar_server.py"
