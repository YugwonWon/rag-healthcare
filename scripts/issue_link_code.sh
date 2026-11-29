#!/bin/bash
# =====================================================
# 참여자에게 다른 기기 연결 링크를 발급한다 (연구진용)
#
# 쓰시던 기기를 잃었거나, 세션 기능이 생기기 전에 쓰던 닉네임으로 돌아온 참여자는
# 스스로 '다른 기기에서도 쓰기'를 누를 기기가 없다. 그럴 때 이 스크립트로 링크를 만들어
# 카카오톡 등으로 전해 준다. 링크는 10분 동안 한 번만 쓸 수 있다.
#
# 사용:  scripts/issue_link_code.sh <닉네임>
#
# 관리자 비밀번호는 .env.local에서 읽고, 화면과 명령 인자에는 싣지 않는다.
# 서버에 등록된 닉네임에만 발급된다(오타로 새 닉네임을 만들지 않는다).
# =====================================================
set -euo pipefail
cd "$(dirname "$0")/.."

NICK="${1:-}"
[ -n "$NICK" ] || { echo "사용법: $0 <닉네임>" >&2; exit 2; }

set -a; [ -f .env.local ] && source .env.local; set +a
[ -n "${ADMIN_PASSWORD:-}" ] || { echo "ADMIN_PASSWORD가 .env.local에 없습니다." >&2; exit 1; }

API="http://127.0.0.1:${API_PORT:-8000}"
PUBLIC="${PUBLIC_URL:?PUBLIC_URL(공개 주소)을 .env.local에 넣으세요}"

BODY=$(NICK="$NICK" python3 -c 'import json,os; print(json.dumps({"nickname": os.environ["NICK"]}, ensure_ascii=False))')
# 비밀번호는 프로세스 목록에 보이지 않도록 헤더 파일(프로세스 치환)로 넘긴다.
RESP=$(curl -sS -m 15 -w '\n%{http_code}' -X POST "$API/admin/link-code" \
  -H 'Content-Type: application/json' \
  -H @<(printf 'X-Admin-Password: %s\n' "$ADMIN_PASSWORD") \
  --data-binary "$BODY")
CODE_HTTP="${RESP##*$'\n'}"
JSON="${RESP%$'\n'*}"

case "$CODE_HTTP" in
  200)
    CODE=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["code"])' <<<"$JSON")
    echo "닉네임: $NICK"
    echo "연결 링크 (10분 안에, 한 번만):"
    echo "  $PUBLIC/doctor/#link=$CODE"
    ;;
  404) echo "등록되지 않은 닉네임입니다: $NICK  (철자를 확인하세요)" >&2; exit 1 ;;
  401) echo "관리자 비밀번호가 맞지 않습니다." >&2; exit 1 ;;
  429) echo "미사용 코드가 너무 많습니다. 10분 뒤에 다시 시도하세요." >&2; exit 1 ;;
  *)   echo "발급 실패 (HTTP $CODE_HTTP): $JSON" >&2; exit 1 ;;
esac
