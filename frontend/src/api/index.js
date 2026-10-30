import request from './request'

// ========== 认证相关（后端 Week 2 实现） ==========
export const authApi = {
  // POST /api/auth/login  { username, password } -> { access_token, token_type, user }
  login: (data) => request.post('/api/auth/login', data),
  // GET /api/auth/me -> 当前登录用户信息
  me: () => request.get('/api/auth/me'),
}

// ========== 知识库相关（后端 Week 2 实现） ==========
export const kbApi = {
  list: () => request.get('/api/kb'),
  create: (data) => request.post('/api/kb', data),
}

// ========== 健康检查（已可用） ==========
export const systemApi = {
  health: () => request.get('/health'),
}

export default request
