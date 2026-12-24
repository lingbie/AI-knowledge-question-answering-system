<script setup>
// 登录页（Day 33 完善，多租户加分项 6 扩展）：记住用户名 + 自动聚焦 + 回车提交 + 加载态
// - 登录账号双通道：用户名或手机号（后端 11 位手机号优先按 phone 查）
// - 手机号注册：注册成功即登录（后端直接签发 JWT），角色恒为 student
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
  username: [{ required: true, message: '请输入账号', trigger: 'blur' }],
  password: [{ required: true, message: '请输入密码', trigger: 'blur' }],
}

// ---------- 注册（多租户加分项 6） ----------
const regVisible = ref(false)
const regLoading = ref(false)
const regFormRef = ref()
const regForm = reactive({ phone: '', username: '', password: '', confirm: '' })
const PHONE_RE = /^1[3-9]\d{9}$/

const regRules = {
  phone: [
    { required: true, message: '请输入手机号', trigger: 'blur' },
    { pattern: PHONE_RE, message: '请输入正确的 11 位手机号', trigger: 'blur' },
  ],
  username: [
    { required: true, message: '请输入用户名', trigger: 'blur' },
    { min: 2, max: 50, message: '用户名长度 2-50 个字符', trigger: 'blur' },
  ],
  password: [
    { required: true, message: '请输入密码', trigger: 'blur' },
    { min: 6, max: 128, message: '密码至少 6 位', trigger: 'blur' },
  ],
  confirm: [
    {
      validator: (_rule, value, callback) => {
        if (!value) callback(new Error('请再次输入密码'))
        else if (value !== regForm.password) callback(new Error('两次输入的密码不一致'))
        else callback()
      },
      trigger: 'blur',
    },
  ],
}

function openRegister() {
  regForm.phone = ''
  regForm.username = ''
  regForm.password = ''
  regForm.confirm = ''
  regVisible.value = true
}

async function submitRegister() {
  const valid = await regFormRef.value.validate().catch(() => false)
  if (!valid) return
  regLoading.value = true
  try {
    await auth.register(regForm.phone, regForm.username, regForm.password)
    ElMessage.success('注册成功，已自动登录')
    regVisible.value = false
    router.push(route.query.redirect || '/')
  } catch {
    /* 拦截器已提示（手机号/用户名重复 409 等） */
  } finally {
    regLoading.value = false
  }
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
    // 登录成功后再按勾选项处理「记住账号」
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
        <el-form-item label="账号" prop="username">
          <el-input
            ref="usernameRef"
            v-model="form.username"
            placeholder="用户名或手机号"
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
          <el-checkbox v-model="remember">记住账号</el-checkbox>
          <el-link type="primary" :underline="false" @click="openRegister">手机号注册</el-link>
        </div>
        <el-button type="primary" class="login-btn" :loading="loading" @click="handleLogin">
          登录
        </el-button>
      </el-form>
    </el-card>

    <!-- 注册对话框（多租户加分项 6） -->
    <el-dialog v-model="regVisible" title="手机号注册" width="400px" @keyup.enter="submitRegister">
      <el-form ref="regFormRef" :model="regForm" :rules="regRules" label-width="80px" @submit.prevent>
        <el-form-item label="手机号" prop="phone">
          <el-input v-model="regForm.phone" maxlength="11" placeholder="11 位手机号，注册后可用来登录" />
        </el-form-item>
        <el-form-item label="用户名" prop="username">
          <el-input v-model="regForm.username" maxlength="50" placeholder="2-50 个字符，全局唯一" />
        </el-form-item>
        <el-form-item label="密码" prop="password">
          <el-input v-model="regForm.password" type="password" show-password placeholder="至少 6 位" />
        </el-form-item>
        <el-form-item label="确认密码" prop="confirm">
          <el-input v-model="regForm.confirm" type="password" show-password placeholder="再次输入密码" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="regVisible = false">取消</el-button>
        <el-button type="primary" :loading="regLoading" @click="submitRegister">注册并登录</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.login-page {
  display: flex;
  align-items: center;
  justify-content: center;
  height: calc(100vh - 28px);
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
</style>
