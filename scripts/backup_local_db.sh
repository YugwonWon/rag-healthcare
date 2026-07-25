#!/usr/bin/env bash
# 로컬 네이티브 pgvector(postgresql@18) DB를 백업한다 (pg_dump, custom format).
# 2026-07 클라우드 SQL → 맥미니 로컬 전환 이후 로컬 DB가 정본이며, 데이터가
# 이 맥 디스크에만 존재하므로 정기 백업이 중요하다.
#
# - 비밀번호가 든 DATABASE_URL을 .env.local에서 읽어 pg_dump에 넘긴다.
# - 도커를 쓰지 않는다(네이티브 전환 이후 도커 미사용). homebrew pg_dump 사용.
# - 최근 KEEP개만 남기고 오래된 백업은 자동 삭제한다.
#
# 사용법: bash scripts/backup_local_db.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BACKUP_DIR="$HOME/Backups/rag-healthcare-db"
KEEP=14                       # 보관할 최신 백업 개수
PGBIN="/opt/homebrew/opt/postgresql@18/bin"

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

# pg_dump 경로: homebrew 우선, 없으면 PATH
if [ -x "$PGBIN/pg_dump" ]; then
  PG_DUMP="$PGBIN/pg_dump"
elif command -v pg_dump >/dev/null 2>&1; then
  PG_DUMP="$(command -v pg_dump)"
else
  echo "❌ pg_dump를 찾을 수 없습니다. 'brew install postgresql@18' 확인." >&2
  exit 1
fi

DATABASE_URL=$(grep '^DATABASE_URL=' .env.local | cut -d= -f2-)
if [ -z "$DATABASE_URL" ]; then
  echo "❌ .env.local에서 DATABASE_URL을 찾지 못했습니다." >&2
  exit 1
fi

# 로컬을 향하는지 가벼운 확인(경고만)
case "$DATABASE_URL" in
  *127.0.0.1*|*localhost*) : ;;
  *) echo "⚠️  DATABASE_URL이 로컬(127.0.0.1)이 아닙니다 — 원격 DB를 백업합니다: ${DATABASE_URL##*@}" ;;
esac

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$BACKUP_DIR/healthcare_${STAMP}.dump"

echo "📦 백업 중 → $OUT"
"$PG_DUMP" "$DATABASE_URL" --no-owner --no-privileges --format=custom -f "$OUT"
chmod 600 "$OUT"

SIZE=$(du -h "$OUT" | cut -f1)
echo "✅ 백업 완료: $OUT ($SIZE)"

# 보관주기: 최신 KEEP개만 남기고 나머지 삭제 (bash 3.2 호환 — mapfile 미사용)
OLD_COUNT=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  rm -f "$f"
  OLD_COUNT=$((OLD_COUNT + 1))
done < <(ls -1t "$BACKUP_DIR"/healthcare_*.dump 2>/dev/null | tail -n +$((KEEP + 1)))
if [ "$OLD_COUNT" -gt 0 ]; then
  echo "🧹 오래된 백업 ${OLD_COUNT}개 삭제(최신 ${KEEP}개 유지)"
fi

echo "   복원 예시: $PGBIN/pg_restore --no-owner --no-privileges -d healthcare \"$OUT\""
