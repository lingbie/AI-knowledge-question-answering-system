import { defineStore } from 'pinia'
import { authApi } from '@/api'
import { TOKEN_KEY } from '@/api/request'

const USER_KEY = 'kqa_user'

function readUser() {
  try {
    return JSON.parse(localStorage.getItem(USER_KEY)) || null
  } catch {
    return null
  }
}

/**
 * 认证状态：token + 用户信息，持久化到 localStorage
 */
export const useAuthStore = defineStore('auth', {
  state: () => ({
    token: localStorage.getItem(TOKEN_KEY) || '',
    user: readUser(),
  }),

  getters: {
    isAuthenticated: (state) => !!state.token,
    username: (state) => state.user?.username || '',
    role: (state) => state.user?.role || 'student',
    isAdmin: (state) => state.user?.role === 'admin',
  },

  actions: {
    /** 登录：调用后端接口，保存 token 与用户信息 */
    async login(username, password) {
      const res = await authApi.login({ username, password })
      this.token = res.access_token
      this.user = res.user || { username }
      localStorage.setItem(TOKEN_KEY, this.token)
      localStorage.setItem(USER_KEY, JSON.stringify(this.user))
      return res
    },

    /** 退出登录：清空本地状态 */
    logout() {
      this.token = ''
      this.user = null
      localStorage.removeItem(TOKEN_KEY)
      localStorage.removeItem(USER_KEY)
    },
  },
})
