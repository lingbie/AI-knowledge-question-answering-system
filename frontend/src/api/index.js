import request from './request'

// ========== 认证相关（后端 Week 2 实现） ==========
export const authApi = {
  // POST /api/auth/login  { username, password } -> { access_token, token_type, user }
  // username 字段兼容手机号：11 位手机号优先按 phone 登录（多租户加分项 6）
  login: (data) => request.post('/api/auth/login', data),
  // POST /api/auth/register { phone, username, password } -> 注册并直接签发 JWT（角色恒为 student）
  register: (data) => request.post('/api/auth/register', data),
  // GET /api/auth/me -> 当前登录用户信息
  me: () => request.get('/api/auth/me'),
}

// ========== 知识库相关（后端 Week 2 实现） ==========
export const kbApi = {
  list: () => request.get('/api/kb'),
  create: (data) => request.post('/api/kb', data),
  detail: (kbId) => request.get(`/api/kb/${kbId}`),
  // DELETE /api/kb/{id} -> 清理向量 + BM25 + 文档/切片 + 上传目录 + Redis 索引状态（不可恢复）
  remove: (kbId) => request.delete(`/api/kb/${kbId}`),
  // Day 32：文档列表 / 重建索引 / 重建状态
  documents: (kbId) => request.get(`/api/kb/${kbId}/documents`),
  reindex: (kbId) => request.post(`/api/kb/${kbId}/reindex`),
  reindexStatus: (kbId) => request.get(`/api/kb/${kbId}/reindex/status`),
  // 版本流水：谁在何时因何把库从 vN 推到 vN+1（倒序，默认 50 条）
  versions: (kbId, limit = 50) => request.get(`/api/kb/${kbId}/versions`, { params: { limit } }),
}

// ========== 文档相关（Day 32 知识库管理页） ==========
export const docApi = {
  // GET /api/documents/{id} -> DocumentDetail（含 chunk_count / index_status）
  get: (id) => request.get(`/api/documents/${id}`),
  // DELETE /api/documents/{id} -> 清理向量 + 级联删 chunks + 递增 kb.version
  remove: (id) => request.delete(`/api/documents/${id}`),
}

// ========== 会话相关（Day 30 后端 / Day 33 历史会话页） ==========
export const conversationApi = {
  // GET /api/conversations -> 当前用户会话列表（含 message_count）
  list: () => request.get('/api/conversations'),
  // POST /api/conversations {kb_id, title} -> ConversationOut
  create: (data) => request.post('/api/conversations', data),
  // GET /api/conversations/{id} -> ConversationDetail（含 messages，每条含 citations）
  detail: (id) => request.get(`/api/conversations/${id}`),
  // DELETE /api/conversations/{id} -> {detail, id}
  remove: (id) => request.delete(`/api/conversations/${id}`),
  // POST /api/conversations/{id}/messages {query} -> AskResult（落库问答 + 引用 + 缓存，非流式）
  ask: (id, data) => request.post(`/api/conversations/${id}/messages`, data),
}

// ========== 反馈相关（Day 33 用户反馈） ==========
export const feedbackApi = {
  // POST /api/feedbacks {message_id, score(1|-1), comment?} -> FeedbackOut（按 message_id upsert）
  submit: (data) => request.post('/api/feedbacks', data),
  // GET /api/feedbacks/{message_id} -> FeedbackOut | null
  get: (messageId) => request.get(`/api/feedbacks/${messageId}`),
}

// ========== 健康检查（已可用） ==========
export const systemApi = {
  health: () => request.get('/health'),
}

export default request
