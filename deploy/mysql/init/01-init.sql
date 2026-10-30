-- ===========================================================
-- 知识问答系统 - MySQL 初始化脚本
-- 容器首次启动时由 docker-entrypoint-initdb.d 自动执行
-- 说明：表结构由后端 Alembic 迁移管理（Day 4），此处仅确保
--       数据库存在且字符集/排序规则正确（utf8mb4）。
-- ===========================================================

CREATE DATABASE IF NOT EXISTS `knowledge_qa`
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE `knowledge_qa`;

-- 确保时区与后端一致
SET time_zone = '+08:00';

-- 验证：SELECT DEFAULT_CHARACTER_SET_NAME, DEFAULT_COLLATION_NAME
--       FROM information_schema.SCHEMATA WHERE SCHEMA_NAME = 'knowledge_qa';
