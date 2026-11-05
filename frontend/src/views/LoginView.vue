<script setup>
// 登录页（Day 33 完善）：记住用户名 + 自动聚焦 + 回车提交 + 加载态
import { onMounted, reactive, ref, nextTick } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { useAuthStore } from '@/stores/auth'

// 记住用户名：仅存用户名（绝不存密码），供下次自动回填
const REMEMBER_KEY = 'kqa_remember'
const LAST_USER_KEY = 'kqa_last_username'

const router = useRouter()
const route = useRoute()
const auth = useAuthStore()

const formRef = ref()
const usernameRef = ref()
const passwordRef = ref()
const loading = ref(false)
const remember = ref(false)
const form = reactive({
  username: '',
  password: '',
})

const rules = {
  username: [{ required: true, message: '请输入用户名', trigger: 'blur' }],
  password: [{ required: true, message: '请输入密码', trigger: 'blur' }],
}

onMounted(() => {
  remember.value = localStorage.getItem(REMEMBER_KEY) === '1'
  if (remember.value) form.username = localStorage.getItem(LAST_USER_KEY) || ''
  // 有回填用户名则聚焦密码框，否则聚焦用户名框
  nextTick(() => {
    const target = form.username ? passwordRef.value : usernameRef.value
    target?.focus?.()
  })
})

async function handleLogin() {
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return

  loading.value = true
  try {
    await auth.login(form.username, form.password)
    // 登录成功后再按勾选项处理「记住用户名」
    if (remember.value) {
      localStorage.setItem(REMEMBER_KEY, '1')
      localStorage.setItem(LAST_USER_KEY, form.username)
    } else {
      localStorage.removeItem(REMEMBER_KEY)
      localStorage.removeItem(LAST_USER_KEY)
    }
    ElMessage.success('登录成功')
    const redirect = route.query.redirect || '/'
    router.push(redirect)
  } catch (err) {
    // 错误提示已在 axios 响应拦截器统一处理
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="login-page">
    <el-card class="login-card">
      <div class="login-header">
        <el-icon :size="34" color="#409eff"><Reading /></el-icon>
        <h2>知识问答系统</h2>
        <p>基于 RAG 的智能知识问答平台</p>
      </div>
      <el-form
        ref="formRef"
        :model="form"
        :rules="rules"
        label-position="top"
        size="large"
        @keyup.enter="handleLogin"
      >
        <el-form-item label="用户名" prop="username">
          <el-input
            ref="usernameRef"
            v-model="form.username"
            placeholder="请输入用户名"
            :prefix-icon="'User'"
            clearable
          />
        </el-form-item>
        <el-form-item label="密码" prop="password">
          <el-input
            ref="passwordRef"
            v-model="form.password"
            type="password"
            placeholder="请输入密码"
            :prefix-icon="'Lock'"
            show-password
          />
        </el-form-item>
        <div class="login-row">
          <el-checkbox v-model="remember">记住用户名</el-checkbox>
        </div>
        <el-button type="primary" class="login-btn" :loading="loading" @click="handleLogin">
          登录
        </el-button>
      </el-form>
      <div class="login-tip">默认管理员：admin / admin123</div>
    </el-card>
  </div>
</template>

<style scoped>
.login-page {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100vh;
  background: linear-gradient(135deg, #e0ecff 0%, #f5f7fa 100%);
}
.login-card {
  width: 380px;
  padding: 8px 12px;
}
.login-header {
  text-align: center;
  margin-bottom: 18px;
}
.login-header h2 {
  margin: 8px 0 4px;
}
.login-header p {
  margin: 0;
  color: var(--el-text-color-secondary);
  font-size: 13px;
}
.login-btn {
  width: 100%;
}
.login-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin: -4px 0 12px;
}
.login-tip {
  margin-top: 14px;
  text-align: center;
  font-size: 12px;
  color: var(--el-text-color-placeholder);
}
</style>
