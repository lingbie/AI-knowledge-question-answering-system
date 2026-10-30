<script setup>
// 历史会话页（第 7 周实现：会话列表、详情、继续提问）
</script>

<template>
  <div class="page-container">
    <h1 class="page-title">历史会话</h1>
    <el-alert type="info" :closable="false">
      <template #title>
        会话列表、详情查看与继续提问功能将在第 7 周（Day 33）实现。
      </template>
    </el-alert>
    <el-empty description="暂无历史会话" class="mt" />
  </div>
</template>

<style scoped>
.mt {
  margin-top: 24px;
}
</style>
