#!/bin/bash
# ===========================================================
# 知识问答系统 - 每日备份脚本（Day 48）
#
# 备份内容（对应线上全量核心数据）：
#   1. MySQL 全库 dump（知识库/文档/chunk/用户/会话），gzip
#   2. Qdrant 向量 collection 快照（knowledge_chunks）
#   3. data/processed BM25 pkl 索引与术语词典
#
# 保留策略：默认保留最近 7 天，超期自动删除
# 输出目录：/opt/kqa/backups/<日期>/，成功后写 latest 软链
#
# 部署：crontab -e 加一行（每日 03:00，日志见 backups/backup.log）：
#   0 3 * * * /opt/kqa/deploy/scripts/backup.sh >> /opt/kqa/backups/backup.log 2>&1
#
# 手动恢复提示：
#   MySQL：  gunzip -c mysql_knowledge_qa.sql.gz | docker exec -e MYSQL_PWD=<密码> -i \
#            kqa-mysql mysql -uroot knowledge_qa
#   Qdrant： curl -X POST 'http://127.0.0.1:6333/collections/knowledge_chunks/snapshots/upload?priority=snapshot' \
#            -F 'snapshot=@<快照文件>'
#   pkl：    tar -xzf processed.tar.gz -C /opt/kqa/data/processed/
# ===========================================================
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/kqa}"
BACKUP_DIR="${BACKUP_DIR:-/opt/kqa/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-7}"
QDRANT_URL="${QDRANT_URL:-http://127.0.0.1:6333}"
COLLECTION="${COLLECTION:-knowledge_chunks}"
ENV_FILE="$APP_DIR/deploy/.env"

DATE=$(date +%F)
TODAY="$BACKUP_DIR/$DATE"
mkdir -p "$TODAY"

# 从 deploy/.env 读取 MySQL root 密码（失败立即退出，避免用空密码误操作）
MP=$(grep '^MYSQL_ROOT_PASSWORD=' "$ENV_FILE" | cut -d= -f2)
if [ -z "$MP" ]; then
    echo "[$(date '+%F %T')] ERROR: 无法从 $ENV_FILE 读取 MYSQL_ROOT_PASSWORD"
    exit 1
fi

echo "[$(date '+%F %T')] 开始备份 -> $TODAY"

# 1) MySQL 全库
docker exec kqa-mysql sh -c "mysqldump -uroot -p\"$MP\" --single-transaction --routines --triggers knowledge_qa 2>/dev/null" \
    | gzip > "$TODAY/mysql_knowledge_qa.sql.gz"
echo "[$(date '+%F %T')] MySQL dump 完成：$(du -h "$TODAY/mysql_knowledge_qa.sql.gz" | cut -f1)"

# 2) Qdrant 快照（创建 -> 下载 -> 删除容器内快照）
SNAP_NAME=$(curl -s -X POST "$QDRANT_URL/collections/$COLLECTION/snapshots" | grep -oE '"name": "[^"]+"' | head -1 | cut -d'"' -f4)
if [ -n "$SNAP_NAME" ]; then
    curl -s -o "$TODAY/qdrant_${COLLECTION}.snapshot" "$QDRANT_URL/collections/$COLLECTION/snapshots/$SNAP_NAME"
    curl -s -X DELETE "$QDRANT_URL/collections/$COLLECTION/snapshots/$SNAP_NAME" > /dev/null
    echo "[$(date '+%F %T')] Qdrant 快照完成：$(du -h "$TODAY/qdrant_${COLLECTION}.snapshot" | cut -f1)（$SNAP_NAME）"
else
    echo "[$(date '+%F %T')] ERROR: Qdrant 快照创建失败"
    exit 1
fi

# 3) BM25 pkl 索引与词典
tar -czf "$TODAY/processed.tar.gz" -C "$APP_DIR/data/processed" .
echo "[$(date '+%F %T')] BM25 索引备份完成：$(du -h "$TODAY/processed.tar.gz" | cut -f1)"

# 4) 校验三项齐全后才更新 latest 软链
if [ -s "$TODAY/mysql_knowledge_qa.sql.gz" ] && [ -s "$TODAY/qdrant_${COLLECTION}.snapshot" ] && [ -s "$TODAY/processed.tar.gz" ]; then
    ln -sfn "$TODAY" "$BACKUP_DIR/latest"
    echo "[$(date '+%F %T')] 备份成功：$TODAY（合计 $(du -sh "$TODAY" | cut -f1)）"
else
    echo "[$(date '+%F %T')] ERROR: 备份产物不完整，不更新 latest"
    exit 1
fi

# 5) 保留策略：删除超期备份目录
find "$BACKUP_DIR" -maxdepth 1 -type d -name '20*' -mtime +$RETENTION_DAYS -exec rm -rf {} \;
echo "[$(date '+%F %T')] 过期清理完成（保留 $RETENTION_DAYS 天）"
