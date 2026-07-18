#!/bin/bash
# =====================================================
# launchd 서비스 등록 (네이티브 버전 — Docker 대체)
# 부팅 시 자동 시작 + 크래시 시 자동 재기동(KeepAlive).
# Docker VM 멈춤 실패모드를 제거하기 위해 앱을 호스트 uvicorn으로 직접 실행한다.
# =====================================================
# 사용법:
#   ./scripts/setup_launchd_native.sh          # 등록
#   ./scripts/setup_launchd_native.sh remove   # 제거
# =====================================================
set -e

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PLIST_NAME="com.healthcare-rag.native"
PLIST_PATH="$HOME/Library/LaunchAgents/${PLIST_NAME}.plist"

remove_service() {
    echo -e "${YELLOW}네이티브 서비스 제거 중...${NC}"
    launchctl unload "$PLIST_PATH" 2>/dev/null || true
    rm -f "$PLIST_PATH"
    echo -e "${GREEN}✅ 제거 완료${NC}"
}

install_service() {
    echo -e "${GREEN}🔧 launchd 네이티브 서비스 등록${NC}"
    launchctl unload "$PLIST_PATH" 2>/dev/null || true
    mkdir -p "$HOME/Library/LaunchAgents" "$PROJECT_DIR/logs"
    chmod +x "$PROJECT_DIR/scripts/start_native.sh"

    cat > "$PLIST_PATH" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${PLIST_NAME}</string>

    <key>ProgramArguments</key>
    <array>
        <string>${PROJECT_DIR}/scripts/start_native.sh</string>
    </array>

    <key>WorkingDirectory</key>
    <string>${PROJECT_DIR}</string>

    <key>RunAtLoad</key>
    <true/>

    <!-- 크래시/종료 시 자동 재기동 (Docker restart:unless-stopped 대체) -->
    <key>KeepAlive</key>
    <true/>

    <!-- 재기동 폭주 방지: 최소 15초 간격 -->
    <key>ThrottleInterval</key>
    <integer>15</integer>

    <key>StandardOutPath</key>
    <string>${PROJECT_DIR}/logs/native.log</string>
    <key>StandardErrorPath</key>
    <string>${PROJECT_DIR}/logs/native.log</string>

    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>HOME</key>
        <string>${HOME}</string>
    </dict>
</dict>
</plist>
PLIST

    launchctl load "$PLIST_PATH"
    echo -e "${GREEN}✅ 등록 완료${NC}  ($PLIST_PATH)"
    echo "  상태: launchctl list | grep ${PLIST_NAME}"
    echo "  로그: tail -f ${PROJECT_DIR}/logs/native.log"
}

case "${1:-}" in
    remove|uninstall) remove_service ;;
    *) install_service ;;
esac
