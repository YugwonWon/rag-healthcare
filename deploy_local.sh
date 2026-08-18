#!/bin/bash
# =====================================================
# 맥미니 로컬 배포 스크립트
# Cloud Run 대체 → Mac Mini M4 상시 서버
# =====================================================
# 사전 요구사항:
#   1. Ollama 설치 (brew install ollama)
#   2. kanana-counseling 모델 등록 (ollama list로 확인)
#   3. .env.local 파일 설정 (Cloud SQL 접속 정보)
#   4. Cloud SQL Auth Proxy 설치 (선택: 보안 연결)
#   5. Tailscale Funnel 켜기 (tailscale funnel --bg 8000)
#
# 사용법:
#   ./deploy_local.sh              # 전체 시작
#   ./deploy_local.sh --stop       # 전체 중지
#   ./deploy_local.sh --status     # 상태 확인
#   ./deploy_local.sh --restart    # 재시작
# =====================================================

set -e

# 색상 출력
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PID_DIR="$SCRIPT_DIR/.pids"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$PID_DIR" "$LOG_DIR"

# .env.local 로드 (.env.local 우선, 없으면 .env)
ENV_FILE=".env.local"
if [ ! -f "$ENV_FILE" ]; then
    ENV_FILE=".env"
fi
if [ -f "$ENV_FILE" ]; then
    export $(grep -v '^#' "$ENV_FILE" | grep -v '^\s*$' | xargs)
fi

OLLAMA_MODEL="${OLLAMA_MODEL:-kanana-counseling}"
API_PORT="${API_PORT:-8000}"

# 임베딩 모델 캐시는 저장소 안에 둔다. 홈의 ~/.cache/huggingface는 macOS 권한
# (전체 디스크 접근)에 걸려 읽지 못하는 경우가 있고, 그때 서버는 모델을 새로
# 받으려다 기동 단계에서 죽는다. 이미 떠 있던 프로세스가 포트를 잡고 있으면
# 재시작이 성공한 것처럼 보여 원인을 찾기 어렵다.
export HF_HOME="${HF_HOME:-$SCRIPT_DIR/.hf_cache}"

# ── 함수 정의 ──

status_check() {
    echo -e "${BLUE}═══ 서비스 상태 ═══${NC}"

    # Ollama
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        MODEL_COUNT=$(curl -s http://localhost:11434/api/tags | python3 -c "import sys,json; print(len(json.load(sys.stdin).get('models',[])))" 2>/dev/null || echo "?")
        echo -e "  Ollama:    ${GREEN}● 실행 중${NC} (모델 ${MODEL_COUNT}개)"
    else
        echo -e "  Ollama:    ${RED}○ 중지${NC}"
    fi

    # FastAPI
    if curl -s "http://localhost:${API_PORT}/health" > /dev/null 2>&1; then
        DOC_COUNT=$(curl -s "http://localhost:${API_PORT}/health" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('stats',{}).get('documents','?'))" 2>/dev/null || echo "?")
        echo -e "  FastAPI:   ${GREEN}● 실행 중${NC} (포트 ${API_PORT}, 문서 ${DOC_COUNT}개)"
    else
        echo -e "  FastAPI:   ${RED}○ 중지${NC}"
    fi

    # 공개 터널 (Tailscale Funnel)
    if command -v tailscale &> /dev/null && tailscale funnel status 2>/dev/null | grep -q "127.0.0.1:${API_PORT}"; then
        TS_URL=$(tailscale funnel status 2>/dev/null | grep -oE 'https://[A-Za-z0-9.-]+\.ts\.net' | head -1)
        echo -e "  터널:      ${GREEN}● 동작 중${NC} (${TS_URL:-?})"
    else
        echo -e "  터널:      ${RED}○ 없음${NC} (외부 접근 불가)"
    fi

    # Cloud SQL Proxy
    if pgrep -f "cloud-sql-proxy\|cloud_sql_proxy" > /dev/null 2>&1; then
        echo -e "  SQL Proxy: ${GREEN}● 실행 중${NC}"
    else
        echo -e "  SQL Proxy: ${YELLOW}○ 미사용${NC} (직접 TCP 연결)"
    fi

    echo ""
}

stop_all() {
    echo -e "${YELLOW}🛑 서비스 중지 중...${NC}"

    # FastAPI
    if [ -f "$PID_DIR/fastapi.pid" ]; then
        kill "$(cat "$PID_DIR/fastapi.pid")" 2>/dev/null && echo "  FastAPI 중지됨" || true
        rm -f "$PID_DIR/fastapi.pid"
    fi
    # uvicorn 프로세스 정리
    pkill -f "uvicorn app.main:app" 2>/dev/null || true

    # Cloud SQL Proxy
    if [ -f "$PID_DIR/sqlproxy.pid" ]; then
        kill "$(cat "$PID_DIR/sqlproxy.pid")" 2>/dev/null && echo "  SQL Proxy 중지됨" || true
        rm -f "$PID_DIR/sqlproxy.pid"
    fi

    echo -e "${GREEN}✅ 모든 서비스 중지 완료${NC}"
}

start_all() {
    echo -e "${GREEN}🚀 맥미니 로컬 서버 시작${NC}"
    echo "  환경: Mac Mini M4 ($(sysctl -n hw.ncpu) cores, $(sysctl -n hw.memsize | awk '{printf "%.0f", $0/1073741824}')GB RAM)"
    echo "  모델: ${OLLAMA_MODEL}"
    echo "  포트: ${API_PORT}"
    echo ""

    # ── 1. Ollama 확인 ──
    echo -e "${YELLOW}[1/4] Ollama 확인...${NC}"
    if ! command -v ollama &> /dev/null; then
        echo -e "${RED}❌ Ollama가 설치되지 않았습니다. brew install ollama${NC}"
        exit 1
    fi

    # Ollama 서버가 안 돌고 있으면 시작
    if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo "  Ollama 서버 시작 중..."
        ollama serve > "$LOG_DIR/ollama.log" 2>&1 &
        for i in $(seq 1 15); do
            if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
                break
            fi
            sleep 1
        done
    fi

    # 모델 확인
    if ollama list 2>/dev/null | grep -q "${OLLAMA_MODEL}"; then
        echo -e "  ${GREEN}✅ ${OLLAMA_MODEL} 모델 준비됨${NC}"
    else
        echo -e "  ${RED}❌ ${OLLAMA_MODEL} 모델이 없습니다.${NC}"
        echo "  ollama create ${OLLAMA_MODEL} -f models/Modelfile.${OLLAMA_MODEL}"
        exit 1
    fi

    # 워밍업 (Metal GPU 활용)
    echo "  모델 워밍업 중 (Metal GPU)..."
    curl -s http://localhost:11434/api/generate \
        -d "{\"model\": \"${OLLAMA_MODEL}\", \"prompt\": \"안녕\", \"stream\": false}" > /dev/null 2>&1 || true
    echo -e "  ${GREEN}✅ 워밍업 완료${NC}"

    # ── 2. Cloud SQL Proxy (선택) ──
    echo -e "\n${YELLOW}[2/4] 데이터베이스 연결...${NC}"
    if [ -n "$CLOUD_SQL_INSTANCE" ] && command -v cloud-sql-proxy &> /dev/null; then
        echo "  Cloud SQL Auth Proxy 시작..."
        cloud-sql-proxy "$CLOUD_SQL_INSTANCE" \
            --port "${DB_PROXY_PORT:-5432}" \
            > "$LOG_DIR/sqlproxy.log" 2>&1 &
        echo $! > "$PID_DIR/sqlproxy.pid"
        sleep 2
        echo -e "  ${GREEN}✅ Cloud SQL Proxy 시작됨 (localhost:${DB_PROXY_PORT:-5432})${NC}"
    elif [ -n "$DATABASE_URL" ]; then
        echo -e "  ${GREEN}✅ 직접 TCP 연결 사용${NC}"
    else
        echo -e "  ${YELLOW}⚠️ DB 미설정 (로컬 ChromaDB 사용)${NC}"
    fi

    # ── 3. FastAPI 서버 ──
    echo -e "\n${YELLOW}[3/4] FastAPI 서버 시작...${NC}"

    # 가상환경 활성화
    if [ -d "venv" ]; then
        source venv/bin/activate
    elif [ -d ".venv" ]; then
        source .venv/bin/activate
    fi

    # 이 기기에서 앱을 launchd가 관리하고 있으면 여기서 손을 뗀다.
    #
    # 섞으면 이렇게 된다. 아래 정리 단계가 launchd의 자식을 죽이면 KeepAlive가
    # 즉시 새로 띄우고, 그사이 이 스크립트도 nohup으로 하나를 띄운다. 둘 중
    # 하나만 포트를 잡으므로 나머지 하나는 기동→바인드 실패→종료를 영원히
    # 반복한다. 헬스체크는 살아 있는 쪽이 200을 주니 겉으로는 멀쩡해 보인다.
    # (2026-08-17~19에 실제로 이 일이 있었고 하루 5,565회까지 재기동했다.)
    NATIVE_SVC="gui/$(id -u)/com.healthcare-rag.native"
    if launchctl print "$NATIVE_SVC" >/dev/null 2>&1; then
        echo -e "  ${YELLOW}이 기기의 앱은 launchd가 관리합니다(com.healthcare-rag.native).${NC}"
        echo -e "  ${YELLOW}이 스크립트로 또 띄우면 두 인스턴스가 포트를 두고 다툽니다.${NC}"
        echo -e "\n  재시작:  ${GREEN}launchctl kickstart -k $NATIVE_SVC${NC}"
        echo -e "  로그:    logs/native.log"
        echo -e "  상태:    ./deploy_local.sh --status\n"
        exit 1
    fi

    # 기존 프로세스 정리
    pkill -f "uvicorn app.main:app" 2>/dev/null || true
    lsof -ti:"$API_PORT" 2>/dev/null | xargs kill -9 2>/dev/null || true
    sleep 1

    # 포트가 여전히 잡혀 있으면 여기서 멈춘다. 그대로 진행하면 새 프로세스는
    # 바인드에 실패해 죽는데, 헬스체크는 살아 있는 옛 프로세스에 응답해 배포가
    # 성공한 것처럼 보인다. 옛 코드가 계속 돌고 있는 줄 모르게 되는 함정이다.
    if lsof -nP -iTCP:"$API_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        echo -e "  ${RED}✗ 포트 $API_PORT 가 이미 사용 중이라 중단합니다.${NC}"
        lsof -nP -iTCP:"$API_PORT" -sTCP:LISTEN 2>/dev/null | sed 's/^/    /'
        echo -e "  ${YELLOW}해당 프로세스를 종료한 뒤 다시 실행하세요:${NC}"
        echo -e "    kill -9 \$(lsof -ti:$API_PORT)"
        exit 1
    fi

    # 서버 시작 (백그라운드)
    nohup uvicorn app.main:app \
        --host 0.0.0.0 \
        --port "$API_PORT" \
        > "$LOG_DIR/fastapi.log" 2>&1 &
    echo $! > "$PID_DIR/fastapi.pid"

    # 서버 준비 대기
    echo "  서버 시작 대기 중..."
    for i in $(seq 1 30); do
        if curl -s "http://localhost:${API_PORT}/health" > /dev/null 2>&1; then
            echo -e "  ${GREEN}✅ FastAPI 서버 시작 완료 (${i}초)${NC}"
            break
        fi
        if [ "$i" -eq 30 ]; then
            echo -e "  ${YELLOW}⚠️ 서버 시작 중... (로그: logs/fastapi.log)${NC}"
        fi
        sleep 1
    done

    # ── 4. 공개 터널 (Tailscale Funnel) ──
    # 여기서 터널을 새로 켜지는 않는다. Funnel은 호스트에 상주하며 재부팅 뒤에도
    # 스스로 복원되므로 배포 때 할 일은 확인뿐이다.
    echo -e "\n${YELLOW}[4/4] 공개 터널 확인...${NC}"
    PUBLIC_URL=""
    if command -v tailscale &> /dev/null; then
        FUNNEL_STATUS="$(tailscale funnel status 2>/dev/null || true)"
        if echo "$FUNNEL_STATUS" | grep -q "127.0.0.1:${API_PORT}"; then
            PUBLIC_URL="$(echo "$FUNNEL_STATUS" | grep -oE 'https://[A-Za-z0-9.-]+\.ts\.net' | head -1)"
            echo -e "  ${GREEN}✅ Funnel 동작 중${NC}"
        else
            echo -e "  ${YELLOW}⚠️ Funnel이 포트 ${API_PORT} 를 서빙하고 있지 않습니다.${NC}"
            echo -e "     켜기: tailscale funnel --bg ${API_PORT}"
        fi
    else
        echo -e "  ${YELLOW}⚠️ tailscale 미설치 — 로컬에서만 접근됩니다.${NC}"
    fi

    # ── 완료 ──
    echo -e "\n${GREEN}═══════════════════════════════════════${NC}"
    echo -e "${GREEN}✅ 맥미니 로컬 서버 배포 완료!${NC}"
    echo -e "${GREEN}═══════════════════════════════════════${NC}"
    echo ""
    echo "  로컬 API:  http://localhost:${API_PORT}"
    [ -n "$PUBLIC_URL" ] && echo "  공개 URL:  $PUBLIC_URL"
    echo "  Swagger:   http://localhost:${API_PORT}/docs"
    echo "  헬스체크:  http://localhost:${API_PORT}/health"
    echo ""
    echo "  로그 확인: tail -f logs/fastapi.log"
    echo "  상태 확인: ./deploy_local.sh --status"
    echo "  서비스 중지: ./deploy_local.sh --stop"
    echo ""
}

# ── 명령어 분기 ──
case "${1:-}" in
    --stop)
        stop_all
        ;;
    --status)
        status_check
        ;;
    --restart)
        stop_all
        sleep 2
        start_all
        ;;
    *)
        start_all
        ;;
esac
