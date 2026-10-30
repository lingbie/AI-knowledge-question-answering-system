import axios from 'axios'
import { ElMessage } from 'element-plus'

// 统一的 axios 实例：baseURL 走 Vite 代理（开发）或 Nginx（生产）
const request = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '/',
  timeout: 30000,
})

const TOKEN_KEY = 'kqa_token'

// ---------- 请求拦截器：注入 JWT ----------
request.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem(TOKEN_KEY)
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    return config
  },
  (error) => Promise.reject(error),
)

// ---------- 响应拦截器：统一错误处理 ----------
request.interceptors.response.use(
  (response) => response.data,
  (error) => {
    const status = error.response?.status
    const detail = error.response?.data?.detail

    if (status === 401) {
      // 登录失效：清除 token 并跳转登录页
      localStorage.removeItem(TOKEN_KEY)
      ElMessage.error(detail || '登录已过期，请重新登录')
      if (window.location.pathname !== '/login') {
        window.location.href = '/login'
      }
    } else if (status === 403) {
      ElMessage.error(detail || '没有权限执行该操作')
    } else if (status >= 500) {
      ElMessage.error(detail || '服务器错误，请稍后重试')
    } else if (error.code === 'ECONNABORTED') {
      ElMessage.error('请求超时，请检查网络或后端服务')
    } else {
      ElMessage.error(detail || error.message || '请求失败')
    }
    return Promise.reject(error)
  },
)

export default request
export { TOKEN_KEY }
