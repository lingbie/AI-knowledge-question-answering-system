<script setup>
import { onMounted, ref } from 'vue'
import { systemApi } from '@/api'

const backendStatus = ref('checking') // checking / online / offline
const healthDetail = ref(null)

async function checkBackend() {
  backendStatus.value = 'checking'
  try {
    const data = await systemApi.health()
    healthDetail.value = data
    backendStatus.value = data.status === 'ok' ? 'online' : 'degraded'
  } catch {
    backendStatus.value = 'offline'
  }
}

onMounted(checkBackend)
</script>

<template>
  <div class="page-container">
    <h1 class="page-title">智能问答</h1>

    <el-alert type="info" :closable="false" class="mb">
      <template #title>
        问答功能将在第 6-7 周实现（RAG 生成 + SSE 流式 + 引用溯源）。当前为第一周前端骨架。
      </template>
    </el-alert>

    <el-card class="mb">
      <template #header>
        <div class="card-header">
          <span>后端连通状态</span>
          <el-button size="small" text @click="checkBackend">刷新</el-button>
        </div>
      </template>
      <el-space>
        <el-tag v-if="backendStatus === 'checking'" type="info">检测中...</el-tag>
        <el-tag v-else-if="backendStatus === 'online'" type="success">后端在线（全部服务正常）</el-tag>
        <el-tag v-else-if="backendStatus === 'degraded'" type="warning">
          后端在线，但 MySQL/Redis 未连接（Docker 未启动）
        </el-tag>
        <el-tag v-else type="danger">后端离线（请启动 uvicorn）</el-tag>
      </el-space>
      <pre v-if="healthDetail" class="health-json">{{ JSON.stringify(healthDetail, null, 2) }}</pre>
    </el-card>

    <el-card>
      <div class="chat-placeholder">
        <el-input
          type="textarea"
          :rows="3"
          placeholder="输入你的问题…（问答接口开发中，暂不可用）"
          disabled
        />
        <el-button type="primary" class="mt" disabled>
          <el-icon><Promotion /></el-icon>
          发送
        </el-button>
      </div>
    </el-card>
  </div>
</template>

<style scoped>
.mb {
  margin-bottom: 16px;
}
.mt {
  margin-top: 12px;
}
.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.health-json {
  margin-top: 12px;
  padding: 12px;
  background: var(--el-fill-color-light);
  border-radius: 6px;
  font-size: 12px;
  overflow: auto;
}
.chat-placeholder {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
}
</style>
