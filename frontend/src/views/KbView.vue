<script setup>
// 知识库管理页（第 7 周实现完整功能：创建、文档上传、重建索引）
</script>

<template>
  <div class="page-container">
    <h1 class="page-title">知识库管理</h1>
    <el-alert type="info" :closable="false">
      <template #title>
        知识库创建、文档拖拽上传、索引重建等功能将在第 7 周（Day 32）实现。
      </template>
    </el-alert>
    <el-empty description="暂无知识库" class="mt">
      <el-button type="primary" disabled>
        <el-icon><Plus /></el-icon>
        新建知识库
      </el-button>
    </el-empty>
  </div>
</template>

<style scoped>
.mt {
  margin-top: 24px;
}
</style>
