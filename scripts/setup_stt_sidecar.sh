#!/bin/bash
# STT 사이드카용 격리 venv 구성 (호스트 mlx-whisper, Apple Silicon Metal GPU).
# 컨테이너 CPU(faster-whisper)보다 훨씬 빠른 STT. melo 사이드카와 동일한 구조.
#
# 사용: ./scripts/setup_stt_sidecar.sh [venv경로]          mlx-whisper (기본: <repo>/.venv-stt)
#       ./scripts/setup_stt_sidecar.sh cohere [venv경로]   Cohere Transcribe 2.0 nano (기본: <repo>/.venv-stt-cohere)

set -e

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
PY311="$(command -v python3.11 || echo /opt/homebrew/bin/python3.11)"
# mlx-audio의 Cohere Transcribe 2 지원은 2026-12-07 main에만 있어(PyPI 미배포) 벤치한 커밋으로 고정한다.
MLX_AUDIO_COMMIT=602f00a469c025b8f48d6d95565f593aa49e12b6
COHERE_REPO=mlx-community/cohere-transcribe-2.0-nano-8bit
if [ "$1" = "cohere" ]; then
    VENV="${2:-$PROJECT/.venv-stt-cohere}"
else
    VENV="${1:-$PROJECT/.venv-stt}"
fi

echo "▶ Python: $PY311 ($($PY311 --version 2>&1))"
echo "▶ venv 생성: $VENV"
"$PY311" -m venv "$VENV"
PIP="$VENV/bin/pip"
"$PIP" install -q -U pip wheel setuptools
if [ "$1" = "cohere" ]; then
    echo "▶ mlx-audio(${MLX_AUDIO_COMMIT:0:7}) + 서버 의존성 설치"
    "$PIP" install "mlx-audio @ https://github.com/Blaizzy/mlx-audio/archive/${MLX_AUDIO_COMMIT}.zip" \
        fastapi "uvicorn[standard]" python-multipart numpy
    # 첫 기동 때 내려받으면 그동안 /health가 응답하지 않아 워치독이 사이드카를 재시작해 버린다.
    echo "▶ 모델 미리 받기: $COHERE_REPO"
    "$VENV/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('$COHERE_REPO')"
    echo "   전환: .env.local에 STT_MLX_REPO=$COHERE_REPO 를 넣고 사이드카를 재시작한다."
else
    echo "▶ mlx-whisper + 서버 의존성 설치"
    "$PIP" install mlx-whisper fastapi "uvicorn[standard]" python-multipart numpy
fi

echo "✅ 완료: $VENV"
echo "   실행: ./scripts/run_stt_sidecar.sh"
