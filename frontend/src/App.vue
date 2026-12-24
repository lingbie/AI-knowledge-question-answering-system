<script setup>
import { computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuthStore } from '@/stores/auth'

const route = useRoute()
const router = useRouter()
const auth = useAuthStore()

// 登录页与 404 页不显示顶部导航
const showNav = computed(() => auth.isAuthenticated && route.name !== 'login')

function handleLogout() {
  auth.logout()
  router.push({ name: 'login' })
}
</script>

<template>
  <el-config-provider>
    <div class="app-shell">
      <el-header v-if="showNav" class="app-header">
        <div class="brand">
          <el-icon :size="22"><Reading /></el-icon>
          <span>知识问答系统</span>
        </div>
        <el-menu :default-active="route.path" mode="horizontal" router class="nav-menu">
          <el-menu-item index="/">
            <el-icon><ChatDotRound /></el-icon>
            <span>智能问答</span>
          </el-menu-item>
          <el-menu-item index="/kb">
            <el-icon><Files /></el-icon>
            <span>知识库管理</span>
          </el-menu-item>
          <el-menu-item index="/history">
            <el-icon><Clock /></el-icon>
            <span>历史会话</span>
          </el-menu-item>
        </el-menu>
        <el-dropdown @command="handleLogout">
          <span class="user-info">
            <el-icon><User /></el-icon>
            {{ auth.username }}
            <el-tag v-if="auth.isAdmin" size="small" type="danger" effect="plain">admin</el-tag>
            <el-icon><ArrowDown /></el-icon>
          </span>
          <template #dropdown>
            <el-dropdown-menu>
              <el-dropdown-item command="logout">退出登录</el-dropdown-item>
            </el-dropdown-menu>
          </template>
        </el-dropdown>
      </el-header>

      <el-main class="app-main">
        <router-view v-slot="{ Component }">
          <component :is="Component" />
        </router-view>
      </el-main>

      <footer class="app-footer">
        <a
          href="https://beian.miit.gov.cn/"
          target="_blank"
          rel="noopener noreferrer"
        >湘ICP备2026063841号-1</a>
      </footer>
    </div>
  </el-config-provider>
</template>

<style scoped>
.app-shell {
  display: flex;
  flex-direction: column;
  height: 100vh;
}
.app-header {
  display: flex;
  align-items: center;
  gap: 24px;
  border-bottom: 1px solid var(--el-border-color-light);
  background: #fff;
}
.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
  font-size: 16px;
  white-space: nowrap;
}
.nav-menu {
  flex: 1;
  border-bottom: none;
}
.user-info {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  outline: none;
}
.app-main {
  flex: 1;
  overflow: auto;
  padding: 0;
  background: var(--el-bg-color-page);
}
.app-footer {
  flex: 0 0 28px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-top: 1px solid var(--el-border-color-lighter);
  background: #fff;
  color: var(--el-text-color-secondary);
  font-size: 12px;
}
.app-footer a {
  color: inherit;
  text-decoration: none;
}
.app-footer a:hover {
  color: var(--el-color-primary);
  text-decoration: underline;
}
</style>
