"""STT 사이드카 서버 (별도 .venv-stt에서 실행되는 standalone 스크립트).

호스트 네이티브로 실행돼 Apple Silicon Metal GPU(mlx-whisper)를 사용한다.
컨테이너 CPU(faster-whisper) 대비 훨씬 빠르다. 모델을 1회 로드(warm)하고 메인 앱이
HTTP로 POST /transcribe 호출한다. 메인 앱 패키지(app.*)를 import하지 않는다.

입력 오디오는 WAV로 가정하고 stdlib(wave/audioop)로 16kHz mono float32 변환 → ffmpeg 불필요.
실행: scripts/run_stt_sidecar.sh  (또는 .venv-stt/bin/python scripts/stt_sidecar_server.py)
환경변수: STT_PORT(8182), STT_MLX_REPO, STT_LANGUAGE(ko)

STT_MLX_REPO가 Cohere Transcribe 저장소면 Whisper 대신 mlx-audio로 그 모델을 돌린다
(.venv-stt-cohere, 어느 venv로 띄울지는 run_stt_sidecar.sh가 고른다).
"""

import audioop
import io
import os
import re
import threading
import wave
from typing import Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile

MODEL_REPO = os.getenv("STT_MLX_REPO", "mlx-community/whisper-large-v3-turbo")
LANGUAGE = os.getenv("STT_LANGUAGE", "ko")
PORT = int(os.getenv("STT_PORT", "8182"))
# 긴 발화 안정화: 한 번에 처리할 오디오 최대 길이(초). 어르신이 쉼 없이 길게
# 말씀하시면 Whisper 환각·지연이 급증하므로 앞부분만 받아 처리한다.
MAX_AUDIO_SEC = float(os.getenv("STT_MAX_AUDIO_SEC", "30"))
# 2026-12 FLEURS 한국어 벤치에서 Cohere Transcribe 2.0 nano는 Whisper turbo와 정확도가 비슷하면서
# 3초 발화 지연 841→48ms, 메모리 2.4→0.7GB였고, 무음·잡음에 '감사합니다.' 같은 헛출력을 내지 않았다.
COHERE = "cohere" in MODEL_REPO.lower()

app = FastAPI(title="STT sidecar (mlx-whisper)")
_loaded = False
_cohere_model = None
_cohere_lock = threading.Lock()  # 같은 MLX 모델을 여러 요청 스레드가 동시에 돌리지 않게 한다


def _collapse_repeats(text: str) -> str:
    """Whisper 환각으로 같은 토막이 반복되는 것을 접어준다.

    예) "처음엔 처음엔 처음엔 ... 처음" → "처음엔". 무음/잡음 구간에서
    동일 단어·구가 수십 번 반복 생성되는 알려진 현상을 후처리로 제거한다.
    """
    if not text:
        return text
    # 1) 공백 기준 연속 동일 토큰 축약 ("처음엔 처음엔 처음엔" → "처음엔")
    tokens = text.split()
    deduped: list[str] = []
    for tok in tokens:
        if deduped and deduped[-1] == tok:
            continue
        deduped.append(tok)
    out = " ".join(deduped)
    # 2) 동일 구(2~10자)가 3회 이상 연속 반복되면 1회로 ("아이고아이고아이고" 류)
    out = re.sub(r"(.{2,10}?)\1{2,}", r"\1", out)
    # 3) 같은 글자 4회 이상 연속 → 1회 ("아아아아아" → "아")
    out = re.sub(r"(.)\1{3,}", r"\1", out)
    return out.strip()


def _decode_wav_to_f32_16k(data: bytes) -> "np.ndarray":
    """WAV 바이트 → 16kHz mono float32 (ffmpeg 없이 stdlib로)."""
    with wave.open(io.BytesIO(data), "rb") as w:
        ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if sw != 2:  # 16-bit PCM으로 정규화
        frames = audioop.lin2lin(frames, sw, 2)
        sw = 2
    if ch == 2:  # 모노로
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    if sr != 16000:  # 16kHz로 리샘플
        frames, _ = audioop.ratecv(frames, 2, 1, sr, 16000, None)
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    # 긴 발화 안정화: 최대 길이를 초과하면 앞부분만 사용
    max_samples = int(MAX_AUDIO_SEC * 16000)
    if max_samples and arr.shape[0] > max_samples:
        print(
            f"[stt-sidecar] 오디오 {arr.shape[0]/16000:.1f}s → "
            f"{MAX_AUDIO_SEC:.0f}s로 절단(환각·지연 방지)",
            flush=True,
        )
        arr = arr[:max_samples]
    return arr


def _cohere_transcribe(arr: "np.ndarray", language: str) -> str:
    """Cohere Transcribe(mlx-audio)로 전사한다. 모델은 첫 호출에 한 번 올린다."""
    global _cohere_model
    with _cohere_lock:
        if _cohere_model is None:
            import mlx.core as mx
            from mlx_audio.stt import load
            # 입력 길이가 제각각이면 MLX 버퍼 캐시가 수 GB까지 불어난다
            # (벤치: 최대 6.9GB → 상한 256MB에서 1.0GB, 지연·정확도는 그대로).
            mx.set_cache_limit(256 * 2**20)
            _cohere_model = load(MODEL_REPO)
        # clean: '어', '음' 같은 군말과 되풀이를 뺀다(Whisper 출력에 가깝고 LLM 입력에 알맞다).
        result = _cohere_model.generate(arr, language=language, transcript_mode="clean", sample_rate=16000)
        return result.text or ""


def _warm():
    global _loaded
    print(f"[stt-sidecar] 모델 로딩: {MODEL_REPO}", flush=True)
    if COHERE:
        _cohere_transcribe(np.zeros(16000, dtype=np.float32), LANGUAGE)
    else:
        import mlx_whisper
        mlx_whisper.transcribe(
            np.zeros(16000, dtype=np.float32), path_or_hf_repo=MODEL_REPO, language=LANGUAGE
        )
    _loaded = True
    print("[stt-sidecar] 모델 준비 완료", flush=True)


@app.on_event("startup")
def _startup():
    try:
        _warm()
    except Exception as e:  # noqa: BLE001
        print(f"[stt-sidecar] warmup 실패(첫 요청 시 재시도): {e}", flush=True)


@app.get("/health")
def health():
    return {"ok": True, "loaded": _loaded, "repo": MODEL_REPO}


@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...), language: Optional[str] = Form(None)):
    data = audio.file.read()
    arr = _decode_wav_to_f32_16k(data)
    if COHERE:
        return {"text": _collapse_repeats(_cohere_transcribe(arr, language or LANGUAGE).strip())}
    import mlx_whisper
    # 환각(반복) 억제 디코딩 옵션:
    #  - condition_on_previous_text=False: 직전 생성 텍스트를 다음 윈도우 컨텍스트로
    #    되먹이지 않음 → "처음엔 처음엔 ..." 식 반복 루프의 핵심 원인 차단.
    #  - no_speech_threshold/logprob/compression: 무음·저신뢰 구간을 묵음 처리.
    #  - temperature 폴백: 디코딩 실패 시 점진적으로 온도를 올려 재시도.
    result = mlx_whisper.transcribe(
        arr,
        path_or_hf_repo=MODEL_REPO,
        language=language or LANGUAGE,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        temperature=(0.0, 0.2, 0.4, 0.6),
    )
    text = _collapse_repeats((result.get("text") or "").strip())
    return {"text": text}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)
