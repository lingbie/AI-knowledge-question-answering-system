<script setup>
// 历史会话页（Day 33）
// - 会话列表（左）：新建 / 选择 / 删除
// - 会话详情（右）：消息（Markdown 渲染 + 引用折叠卡片）
// - 继续提问：走 POST /api/conversations/{id}/messages（落库 + 引用 + QA 缓存，非流式）
// - 用户反馈：对助手回答「有帮助 / 没帮助」+ 评论（POST /api/feedbacks，按 message_id upsert）
import { computed, nextTick, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { conversationApi, feedbackApi, kbApi } from '@/api'

marked.setOptions({ breaks: true, gfm: true })

const conversations = ref([])
const kbs = ref([])
const currentId = ref(null)
const detail = ref(null)
const loadingList = ref(false)
const loadingDetail = ref(false)
const asking = ref(false)
const input = ref('')
const scrollRef = ref(null)

const createDialog = reactive({ visible: false, kb_id: null, title: '' })
const ALL_KB = '__all__' // “全部知识库”哨兵值（避免 el-option value=null 的 prop 类型告警）

const canAsk = computed(() => !!currentId.value && !!input.value.trim() && !asking.value)

function md(t) {
  // Markdown 渲染前用 DOMPurify 消毒，防止消息内容夹带脚本造成 XSS
  return DOMPurify.sanitize(marked.parse(t || ''))
}

function citeTitle(c, i) {
  let t = `[${i + 1}] ${c.document_name || '未知文档'}`
  if (c.page_no) t += ` · 第 ${c.page_no} 页`
  return t
}

function fmtTime(s) {
  if (!s) return ''
  const d = new Date(s)
  if (Number.isNaN(d.getTime())) return ''
  const p = (n) => String(n).padStart(2, '0')
  return `${d.getMonth() + 1}-${d.getDate()} ${p(d.getHours())}:${p(d.getMinutes())}`
}

function kbName(id) {
  if (id == null) return '全部公共知识库' // 全库会话（kb_id 为 NULL，多租户下仅公共库参与检索）
  const k = kbs.value.find((x) => x.id === id)
  return k ? k.name : `知识库#${id}`
}

// 归一化消息：补上反馈相关的本地响应式字段
function normalizeMsg(m) {
  return { ...m, feedback: null, fbLoading: false, showComment: false, comment: '' }
}

async function loadConversations() {
  loadingList.value = true
  try {
    conversations.value = await conversationApi.list()
  } catch {
    conversations.value = []
  } finally {
    loadingList.value = false
  }
}

async function loadKbs() {
  try {
    kbs.value = await kbApi.list()
  } catch {
    kbs.value = []
  }
}

// 拉取助手消息的既有反馈（历史回显）
async function loadFeedbacks(msgs) {
  await Promise.all(
    msgs
      .filter((m) => m.role === 'assistant')
      .map(async (m) => {
        try {
          m.feedback = await feedbackApi.get(m.id)
        } catch {
          /* 单条失败不阻断 */
        }
      }),
  )
}

async function selectConv(id) {
  if (currentId.value === id) return
  currentId.value = id
  loadingDetail.value = true
  detail.value = null
  input.value = ''
  try {
    const d = await conversationApi.detail(id)
    d.messages = (d.messages || []).map(normalizeMsg)
    detail.value = d
    scrollToBottom()
    // 必须传 detail.value.messages（reactive 代理）而非局部 d.messages（原始对象），
    // 否则 loadFeedbacks 里对 m.feedback 的赋值旁了响应式代理 → 刷新后反馈不回显
    loadFeedbacks(detail.value.messages)
  } catch {
    detail.value = null
  } finally {
    loadingDetail.value = false
  }
}

function scrollToBottom() {
  nextTick(() => {
    const el = scrollRef.value
    if (el) el.scrollTop = el.scrollHeight
  })
}

function openCreate() {
  createDialog.kb_id = ALL_KB
  createDialog.title = ''
  createDialog.visible = true
}

async function doCreate() {
  try {
    const kb_id = createDialog.kb_id === ALL_KB ? null : createDialog.kb_id
    const conv = await conversationApi.create({ kb_id, title: createDialog.title })
    createDialog.visible = false
    await loadConversations()
    currentId.value = null
    await selectConv(conv.id)
    ElMessage.success('会话已创建')
  } catch {
    /* 拦截器已提示 */
  }
}

async function removeConv(c) {
  try {
    await ElMessageBox.confirm(`确定删除会话「${c.title || '新会话'}」？删除后不可恢复。`, '删除会话', {
      type: 'warning',
      confirmButtonText: '删除',
      confirmButtonClass: 'el-button--danger',
    })
  } catch {
    return
  }
  try {
    await conversationApi.remove(c.id)
    if (currentId.value === c.id) {
      currentId.value = null
      detail.value = null
    }
    await loadConversations()
    ElMessage.success('会话已删除')
  } catch {
    /* 拦截器已提示 */
  }
}

// 继续提问：非流式，落库后本地追加 user + assistant 两条消息
async function ask() {
  const q = input.value.trim()
  if (!q || !currentId.value || asking.value) return
  asking.value = true
  const convId = currentId.value
  try {
    const r = await conversationApi.ask(convId, { query: q })
    const now = new Date().toISOString()
    detail.value.messages.push(normalizeMsg({ id: r.user_message_id, role: 'user', content: q, citations: [], created_at: now }))
    detail.value.messages.push(
      normalizeMsg({
        id: r.assistant_message_id,
        role: 'assistant',
        content: r.answer,
        citations: r.citations || [],
        created_at: now,
        refused: r.refused,
        cache_hit: r.cache_hit,
      }),
    )
    detail.value.message_count = detail.value.messages.length
    const item = conversations.value.find((x) => x.id === convId)
    if (item) item.message_count = detail.value.messages.length
    input.value = ''
    scrollToBottom()
    if (r.refused) ElMessage.warning('该问题超出知识库范围，已拒答')
    else if (r.cache_hit) ElMessage.success('已命中缓存')
    // 首个提问会把默认标题「新会话」更新为问题本身，回列表/详情同步
    syncTitle(convId)
  } catch {
    /* 拦截器已提示 */
  } finally {
    asking.value = false
  }
}

async function syncTitle(convId) {
  try {
    const d = await conversationApi.detail(convId)
    if (detail.value && detail.value.id === convId) detail.value.title = d.title
    const item = conversations.value.find((x) => x.id === convId)
    if (item) item.title = d.title
  } catch {
    /* ignore */
  }
}

// 评分：提交分值（连同已填评论，若有）
async function rate(msg, score) {
  if (msg.fbLoading) return
  if (msg.feedback && msg.feedback.score === score && !msg.comment) {
    // 已是该分值且无新评论 -> 直接打开评论框补充
    msg.showComment = true
    return
  }
  msg.fbLoading = true
  try {
    const payload = { message_id: msg.id, score }
    if (msg.comment && msg.comment.trim()) payload.comment = msg.comment.trim()
    msg.feedback = await feedbackApi.submit(payload)
    ElMessage.success(score === 1 ? '感谢你的反馈' : '已记录，将用于改进回答质量')
  } catch {
    /* 拦截器已提示 */
  } finally {
    msg.fbLoading = false
  }
}

// 仅保存/更新评论：需先有评分（后端 FeedbackCreate 以 score 必填）
async function saveComment(msg) {
  if (!msg.feedback) {
    ElMessage.warning('请先选择「有帮助 / 没帮助」再补充评论')
    return
  }
  if (msg.fbLoading) return
  msg.fbLoading = true
  try {
    const fb = await feedbackApi.submit({
      message_id: msg.id,
      score: msg.feedback.score,
      comment: (msg.comment || '').trim() || null,
    })
    msg.feedback = fb
    msg.showComment = false
    ElMessage.success('评论已保存')
  } catch {
    /* 拦截器已提示 */
  } finally {
    msg.fbLoading = false
  }
}

onMounted(async () => {
  await Promise.all([loadConversations(), loadKbs()])
  if (conversations.value.length) selectConv(conversations.value[0].id)
})
</script>

<template>
  <div class="history-page">
    <!-- 左：会话列表 -->
    <aside class="conv-list">
      <div class="cl-head">
        <span class="cl-title"><el-icon><ChatLineSquare /></el-icon> 历史会话</span>
        <el-button type="primary" size="small" :disabled="!kbs.length" @click="openCreate">
          <el-icon><Plus /></el-icon> 新建
        </el-button>
      </div>
      <el-scrollbar v-loading="loadingList" class="cl-body">
        <el-empty v-if="!conversations.length" :image-size="70" description="暂无会话" />
        <div
          v-for="c in conversations"
          :key="c.id"
          class="conv-item"
          :class="{ active: c.id === currentId }"
          @click="selectConv(c.id)"
        >
          <div class="ci-main">
            <div class="ci-title">{{ c.title || '新会话' }}</div>
            <div class="ci-meta">
              <el-tag size="small" type="info">{{ kbName(c.kb_id) }}</el-tag>
              <span>{{ c.message_count }} 条</span>
              <span>{{ fmtTime(c.created_at) }}</span>
            </div>
          </div>
          <el-button class="ci-del" text type="danger" @click.stop="removeConv(c)">
            <el-icon><Delete /></el-icon>
          </el-button>
        </div>
      </el-scrollbar>
    </aside>

    <!-- 右：会话详情 -->
    <section v-loading="loadingDetail" class="conv-detail">
      <div v-if="!detail" class="cd-empty">
        <el-icon :size="42"><ChatLineSquare /></el-icon>
        <p>选择左侧会话查看详情，或新建一个会话</p>
      </div>

      <template v-else>
        <div class="cd-head">
          <div class="cd-title">{{ detail.title || '新会话' }}</div>
          <div class="cd-sub">{{ kbName(detail.kb_id) }} · 共 {{ detail.message_count }} 条消息</div>
        </div>

        <div ref="scrollRef" class="cd-body">
          <div v-for="m in detail.messages" :key="m.id" class="msg-row" :class="m.role">
            <div class="avatar">
              <el-icon v-if="m.role === 'user'"><User /></el-icon>
              <el-icon v-else><Reading /></el-icon>
            </div>
            <div class="bubble">
              <div v-if="m.role === 'user'" class="user-text">{{ m.content }}</div>

              <template v-else>
                <div v-if="m.content" class="markdown" v-html="md(m.content)"></div>
                <div v-else class="empty-answer">（该回答无正文内容）</div>
                <el-tag v-if="m.refused" size="small" type="warning" class="refused-tag">已拒答</el-tag>

                <!-- 引用折叠卡片 -->
                <div v-if="m.citations && m.citations.length" class="citations">
                  <div class="cit-head">
                    <el-icon><Document /></el-icon> 参考来源（{{ m.citations.length }}）
                  </div>
                  <el-collapse>
                    <el-collapse-item
                      v-for="(c, i) in m.citations"
                      :key="c.chunk_id ?? i"
                      :title="citeTitle(c, i)"
                    >
                      <div class="cit-body">
                        <p v-if="c.section_title" class="cit-sec">章节：{{ c.section_title }}</p>
                        <p class="cit-snip">{{ c.snippet }}</p>
                        <p v-if="c.relevance_score != null" class="cit-score">
                          相关度：<el-tag size="small" type="info">{{ c.relevance_score }}</el-tag>
                        </p>
                      </div>
                    </el-collapse-item>
                  </el-collapse>
                </div>

                <!-- 反馈 -->
                <div v-if="!m.refused" class="feedback">
                  <span class="fb-label">这个回答有帮助吗？</span>
                  <el-button-group>
                    <el-button
                      size="small"
                      :type="m.feedback && m.feedback.score === 1 ? 'success' : 'default'"
                      :loading="m.fbLoading"
                      @click="rate(m, 1)"
                    >
                      <el-icon><Select /></el-icon> 有帮助
                    </el-button>
                    <el-button
                      size="small"
                      :type="m.feedback && m.feedback.score === -1 ? 'danger' : 'default'"
                      :loading="m.fbLoading"
                      @click="rate(m, -1)"
                    >
                      <el-icon><Close /></el-icon> 没帮助
                    </el-button>
                  </el-button-group>
                  <el-button size="small" text @click="m.showComment = !m.showComment">
                    <el-icon><EditPen /></el-icon>
                    {{ m.showComment ? '收起评论' : '写评论' }}
                  </el-button>
                  <el-tag v-if="m.feedback && m.feedback.comment" size="small" type="success" class="fb-done">
                    已评价
                  </el-tag>
                </div>
                <div v-if="m.showComment" class="fb-comment">
                  <el-input
                    v-model="m.comment"
                    type="textarea"
                    :autosize="{ minRows: 2, maxRows: 4 }"
                    maxlength="2000"
                    show-word-limit
                    placeholder="补充评论（可选）"
                  />
                  <div class="fb-comment-actions">
                    <el-button size="small" @click="m.showComment = false">取消</el-button>
                    <el-button size="small" type="primary" :loading="m.fbLoading" @click="saveComment(m)">
                      保存评论
                    </el-button>
                  </div>
                </div>
                <p v-if="m.feedback && m.feedback.comment && !m.showComment" class="fb-shown">
                  我的评论：{{ m.feedback.comment }}
                </p>
              </template>
            </div>
          </div>
        </div>

        <!-- 继续提问 -->
        <div class="cd-input">
          <el-input
            v-model="input"
            type="textarea"
            :autosize="{ minRows: 1, maxRows: 5 }"
            placeholder="继续提问，Enter 发送，Shift + Enter 换行"
            resize="none"
            @keydown.enter.exact.prevent="ask"
          />
          <div class="cd-input-actions">
            <el-button type="primary" :disabled="!canAsk" :loading="asking" @click="ask">
              <el-icon v-if="!asking"><Promotion /></el-icon>
              发送
            </el-button>
          </div>
        </div>
      </template>
    </section>

    <!-- 新建会话对话框 -->
    <el-dialog v-model="createDialog.visible" title="新建会话" width="440px">
      <el-form label-position="top">
        <el-form-item label="知识库">
          <el-select v-model="createDialog.kb_id" placeholder="选择知识库" style="width: 100%">
            <el-option :value="ALL_KB" label="全部公共知识库（不限定）" />
            <el-option
              v-for="k in kbs"
              :key="k.id"
              :value="k.id"
              :label="`${k.name}（${k.document_count} 文档）`"
            />
          </el-select>
        </el-form-item>
        <el-form-item label="标题（可选）">
          <el-input v-model="createDialog.title" placeholder="留空则在首次提问后自动取名" maxlength="200" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="createDialog.visible = false">取消</el-button>
        <el-button type="primary" @click="doCreate">创建</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.history-page {
  display: flex;
  height: calc(100vh - 60px);
  gap: 0;
  background: var(--el-fill-color-light);
}
.conv-list {
  flex: 0 0 280px;
  display: flex;
  flex-direction: column;
  background: #fff;
  border-right: 1px solid var(--el-border-color-light);
}
.cl-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 14px;
  border-bottom: 1px solid var(--el-border-color-light);
}
.cl-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
}
.cl-body {
  flex: 1;
  overflow: hidden;
}
.conv-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--el-border-color-lighter);
  cursor: pointer;
}
.conv-item:hover {
  background: var(--el-fill-color-light);
}
.conv-item.active {
  background: var(--el-color-primary-light-9);
  border-left: 3px solid var(--el-color-primary);
}
.ci-main {
  min-width: 0;
  flex: 1;
}
.ci-title {
  font-size: 14px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.ci-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 4px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.ci-del {
  flex: 0 0 auto;
  opacity: 0.5;
}
.ci-del:hover {
  opacity: 1;
}
.conv-detail {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.cd-empty {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  color: var(--el-text-color-secondary);
  gap: 10px;
}
.cd-head {
  padding: 14px 20px;
  background: #fff;
  border-bottom: 1px solid var(--el-border-color-light);
}
.cd-title {
  font-size: 16px;
  font-weight: 600;
}
.cd-sub {
  margin-top: 4px;
  font-size: 13px;
  color: var(--el-text-color-secondary);
}
.cd-body {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
}
.msg-row {
  display: flex;
  gap: 10px;
  margin-bottom: 18px;
}
.msg-row.user {
  flex-direction: row-reverse;
}
.avatar {
  flex: 0 0 34px;
  height: 34px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  background: var(--el-color-primary);
}
.msg-row.user .avatar {
  background: var(--el-color-success);
}
.bubble {
  max-width: 78%;
  padding: 10px 14px;
  border-radius: 10px;
  background: #fff;
  border: 1px solid var(--el-border-color-lighter);
  line-height: 1.6;
  word-break: break-word;
}
.msg-row.user .bubble {
  background: var(--el-color-primary);
  color: #fff;
  border-color: var(--el-color-primary);
}
.user-text {
  white-space: pre-wrap;
}
.empty-answer {
  color: var(--el-text-color-secondary);
  font-style: italic;
}
.refused-tag {
  margin-top: 6px;
}
.markdown :deep(p:first-child) {
  margin-top: 0;
}
.markdown :deep(p:last-child) {
  margin-bottom: 0;
}
.markdown :deep(pre) {
  background: var(--el-fill-color-light);
  padding: 10px;
  border-radius: 6px;
  overflow: auto;
}
.markdown :deep(table) {
  border-collapse: collapse;
}
.markdown :deep(th),
.markdown :deep(td) {
  border: 1px solid var(--el-border-color);
  padding: 4px 8px;
}
.citations {
  margin-top: 10px;
  border-top: 1px dashed var(--el-border-color);
  padding-top: 8px;
}
.cit-head {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  color: var(--el-text-color-secondary);
  margin-bottom: 4px;
}
.cit-body p {
  margin: 4px 0;
}
.cit-sec {
  color: var(--el-text-color-secondary);
  font-size: 13px;
}
.cit-snip {
  white-space: pre-wrap;
  font-size: 13px;
  background: var(--el-fill-color-light);
  padding: 8px;
  border-radius: 6px;
}
.cit-score {
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.feedback {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px dashed var(--el-border-color);
}
.fb-label {
  font-size: 13px;
  color: var(--el-text-color-secondary);
}
.fb-done {
  margin-left: auto;
}
.fb-comment {
  margin-top: 8px;
}
.fb-comment-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 8px;
}
.fb-shown {
  margin: 8px 0 0;
  font-size: 12px;
  color: var(--el-text-color-secondary);
  background: var(--el-fill-color-light);
  padding: 6px 8px;
  border-radius: 6px;
}
.cd-input {
  display: flex;
  gap: 10px;
  align-items: flex-end;
  padding: 12px 20px;
  border-top: 1px solid var(--el-border-color-light);
  background: #fff;
}
.cd-input :deep(.el-textarea__inner) {
  box-shadow: none;
  border: 1px solid var(--el-border-color);
  border-radius: 8px;
}
.cd-input-actions {
  display: flex;
  gap: 8px;
}
</style>
