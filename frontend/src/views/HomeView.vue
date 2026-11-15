<script setup>
// 智能问答页（Day 31；缺陷修复：流式问答落库与会话恢复）
// 知识库选择 + 消息列表（Markdown 渲染）+ 输入框
// - SSE 流式接收（打字机效果 + 阶段状态），见 @/api/sse
// - 引用卡片：文档名 / 页码 / 章节 / 片段预览，点击展开
// - 会话：后端 meta 事件回传 conversation_id，本地按用户持久化；切页/刷新后自动恢复历史
// - 服务端以会话自身的 kb_id 为准，故切换知识库 = 开新会话（原对话已存入历史会话）
import { computed, nextTick, onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { conversationApi, kbApi } from '@/api'
import { streamChat } from '@/api/sse'
import { useAuthStore } from '@/stores/auth'

marked.setOptions({ breaks: true, gfm: true })

const EXAMPLES = [
  'Self-Attention 自注意力机制是如何计算注意力权重的？',
  '卷积神经网络 CNN 是怎么提取图像空间特征的？',
  '什么是 Transformer 架构？',
]

const kbs = ref([])
const ALL_KB = '__all__' // “全部知识库”哨兵值（避免 el-option value=null 的 prop 类型告警）
const selectedKb = ref(ALL_KB) // 选中具体库时为库 id，否则为 ALL_KB
const input = ref('')
const messages = ref([])
const streaming = ref(false)
const scrollRef = ref(null)
const auth = useAuthStore()
const conversationId = ref(null) // null 表示下一条提问由服务端新建会话
let abortCtrl = null
let uidSeq = 0

const canSend = computed(() => !!input.value.trim() && !streaming.value)

const convKey = () => `kqa_conv_${auth.user?.id ?? 'anon'}`

function saveConvId() {
  try {
    if (conversationId.value) localStorage.setItem(convKey(), String(conversationId.value))
    else localStorage.removeItem(convKey())
  } catch {
    /* 隐私模式等 localStorage 不可用场景：降级为不持久化，不影响本次问答 */
  }
}

async function loadKbs() {
  try {
    kbs.value = await kbApi.list()
  } catch {
    kbs.value = []
  }
}

// 恢复上次会话：解决“切页/刷新后刚才的问题没了”
async function restoreConversation() {
  let id = null
  try {
    id = Number(localStorage.getItem(convKey())) || null
  } catch {
    return
  }
  if (!id) return
  let d
  try {
    d = await conversationApi.detail(id)
  } catch {
    // 会话已被删除 / 无权访问：清掉本地 id，下次提问自动新建
    conversationId.value = null
    saveConvId()
    return
  }
  // 会话所属库已不存在时不沿用该会话（下拉框无法与其一致），直接开新会话
  if (d.kb_id && !kbs.value.some((k) => k.id === d.kb_id)) {
    conversationId.value = null
    saveConvId()
    return
  }
  conversationId.value = d.id
  if (d.kb_id) selectedKb.value = d.kb_id
  messages.value = (d.messages || []).map((m) =>
    reactive({
      uid: ++uidSeq,
      role: m.role,
      content: m.content,
      citations: m.citations || [],
      status: '',
      meta: m.latency_ms ? { llm_ms: m.latency_ms } : null,
      error: false,
      refused: false,
      aborted: false,
      streaming: false,
    }),
  )
  scrollToBottom()
}

function md(text) {
  // Markdown 渲染前用 DOMPurify 消毒，防止答案/用户消息中夹带的脚本与事件属性造成 XSS
  return DOMPurify.sanitize(marked.parse(text || ''))
}

function citeTitle(c, i) {
  let t = `[${i + 1}] ${c.document_name || '未知文档'}`
  if (c.page_no) t += ` · 第 ${c.page_no} 页`
  return t
}

function scrollToBottom() {
  nextTick(() => {
    const el = scrollRef.value
    if (el) el.scrollTop = el.scrollHeight
  })
}

function fillExample(q) {
  input.value = q
}

function send() {
  const query = input.value.trim()
  if (!query || streaming.value) return

  messages.value.push({ uid: ++uidSeq, role: 'user', content: query })
  // 用 reactive 代理构造助手消息：后续在 SSE 回调里直接写 msg.content/msg.status 才能触发逐字重渲染
  // （若用普通对象 push 进数组，局部变量仍指向原始对象，旁了响应式代理 → 打字机不生效）
  const msg = reactive({
    uid: ++uidSeq,
    role: 'assistant',
    content: '',
    citations: [],
    status: '正在检索知识库…',
    meta: null,
    error: false,
    refused: false,
    aborted: false,
    streaming: true,
  })
  messages.value.push(msg)
  input.value = ''
  streaming.value = true
  abortCtrl = new AbortController()
  scrollToBottom()

  const finish = () => {
    msg.streaming = false
    streaming.value = false
    abortCtrl = null
    if (!msg.content && !msg.error) msg.content = msg.aborted ? '（已停止）' : '（未收到回复）'
    scrollToBottom()
  }

  streamChat(
    {
      query,
      kb_id: selectedKb.value === ALL_KB ? null : selectedKb.value,
      conversation_id: conversationId.value,
    },
    {
      onMeta(m) {
        // 服务端建会话/沿用会话后回传 id：持久化以支持续问与切页恢复
        if (m && m.conversation_id) {
          conversationId.value = m.conversation_id
          saveConvId()
        }
      },
      onStatus(s) {
        if (s.stage === 'retrieving') msg.status = s.message || '正在检索知识库…'
        else if (s.stage === 'generating') msg.status = s.message || '正在生成答案…'
        else if (s.stage === 'retrieved') {
          msg.retrieved = {
            evidence_count: s.evidence_count,
            degraded: s.degraded,
            top_score: s.top_score,
          }
        } else if (s.stage === 'error') {
          msg.error = true
          msg.status = ''
          msg.content += `\n\n> ⚠️ ${s.message || '生成中断，请稍后重试'}`
        }
        scrollToBottom()
      },
      onToken(piece) {
        msg.status = ''
        msg.content += piece
        scrollToBottom()
      },
      onCitations(list) {
        msg.citations = list || []
        scrollToBottom()
      },
      onDone(d) {
        msg.meta = d
        msg.refused = !!d.refused
        msg.status = ''
        if (d.error) msg.error = true
      },
      onError(err) {
        msg.error = true
        msg.status = ''
        msg.content = msg.content || `请求失败：${err.message}`
        ElMessage.error(err.message || '问答请求失败')
        finish()
      },
    },
    abortCtrl.signal,
  ).then(finish)
}

function stop() {
  if (abortCtrl) {
    const last = messages.value[messages.value.length - 1]
    if (last && last.role === 'assistant') last.aborted = true
    abortCtrl.abort()
  }
}

// 开新会话：仅清本地状态，不删服务端历史（旧对话仍可在「历史会话」查看）
function newSession(tip) {
  if (streaming.value) stop()
  messages.value = []
  conversationId.value = null
  saveConvId()
  if (tip) ElMessage.info(tip)
}

// 原「清空对话」：语义改为新会话（历史不会被抹掉）
function clearChat() {
  newSession('已开启新会话，上一段对话仍保存在历史会话中')
}

// 切换知识库：服务端以会话的 kb_id 为准，故需另起会话
function onKbChange() {
  newSession('切换知识库将开启新会话，原对话已保存在历史会话中')
}

onMounted(async () => {
  await loadKbs()
  await restoreConversation()
})
</script>

<template>
  <div class="qa-page">
    <div class="qa-toolbar">
      <div class="tb-left">
        <el-icon><Collection /></el-icon>
        <span class="tb-label">知识库</span>
        <el-select v-model="selectedKb" placeholder="全部公共知识库" style="width: 220px" :disabled="streaming" @change="onKbChange">
          <el-option :value="ALL_KB" label="全部公共知识库（不限定）" />
          <el-option v-for="k in kbs" :key="k.id" :value="k.id" :label="`${k.name}（${k.document_count} 文档）`" />
        </el-select>
      </div>
      <el-button text :disabled="!messages.length || streaming" @click="clearChat">新会话</el-button>
    </div>

    <div ref="scrollRef" class="qa-body">
      <!-- 空态引导 -->
      <div v-if="!messages.length" class="qa-empty">
        <el-icon :size="46" class="empty-icon"><ChatDotRound /></el-icon>
        <h2>人工智能工程技术知识问答</h2>
        <div class="examples">
          <el-card v-for="(q, i) in EXAMPLES" :key="i" class="example" shadow="hover" @click="fillExample(q)">
            {{ q }}
          </el-card>
        </div>
      </div>

      <!-- 消息列表 -->
      <div v-for="m in messages" :key="m.uid" class="msg-row" :class="m.role">
        <div class="avatar">
          <el-icon v-if="m.role === 'user'"><User /></el-icon>
          <el-icon v-else><Reading /></el-icon>
        </div>
        <div class="bubble" :class="{ 'is-error': m.error }">
          <!-- 用户：纯文本 -->
          <div v-if="m.role === 'user'" class="user-text">{{ m.content }}</div>

          <!-- 助手 -->
          <template v-else>
            <div v-if="m.streaming && m.status" class="status-line">
              <el-icon class="spin"><Loading /></el-icon>
              <span>{{ m.status }}</span>
            </div>
            <div v-if="m.content" class="markdown" v-html="md(m.content)"></div>
            <span v-if="m.streaming && m.content" class="cursor">▋</span>
            <div v-if="!m.content && !m.status && m.streaming" class="status-line">
              <el-icon class="spin"><Loading /></el-icon><span>正在生成…</span>
            </div>

            <!-- 引用卡片 -->
            <div v-if="m.citations && m.citations.length" class="citations">
              <div class="cit-head">
                <el-icon><Document /></el-icon>
                参考来源（{{ m.citations.length }}）
              </div>
              <el-collapse>
                <el-collapse-item v-for="(c, i) in m.citations" :key="c.chunk_id ?? i" :title="citeTitle(c, i)">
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

            <!-- 结束统计 -->
            <div v-if="m.meta && !m.streaming" class="msg-foot">
              <el-tag v-if="m.refused" size="small" type="warning">已拒答</el-tag>
              <el-tag v-else-if="m.meta.degraded" size="small" type="info">精排降级</el-tag>
              <span v-if="m.meta.evidence_count != null">命中证据 {{ m.meta.evidence_count }}</span>
              <span v-if="m.meta.retrieval_ms != null">检索 {{ Math.round(m.meta.retrieval_ms) }}ms</span>
              <span v-if="m.meta.llm_ms != null">生成 {{ Math.round(m.meta.llm_ms) }}ms</span>
            </div>
          </template>
        </div>
      </div>
    </div>

    <div class="qa-input">
      <el-input
        v-model="input"
        type="textarea"
        :autosize="{ minRows: 1, maxRows: 5 }"
        placeholder="输入问题，Enter 发送，Shift + Enter 换行"
        resize="none"
        @keydown.enter.exact.prevent="send"
      />
      <div class="input-actions">
        <el-button v-if="streaming" type="danger" plain @click="stop">
          <el-icon><VideoPause /></el-icon>
          停止
        </el-button>
        <el-button type="primary" :disabled="!canSend" :loading="streaming" @click="send">
          <el-icon v-if="!streaming"><Promotion /></el-icon>
          发送
        </el-button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.qa-page {
  display: flex;
  flex-direction: column;
  height: calc(100vh - 60px);
  max-width: 1000px;
  margin: 0 auto;
}
.qa-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 16px;
  border-bottom: 1px solid var(--el-border-color-light);
  background: #fff;
}
.tb-left {
  display: flex;
  align-items: center;
  gap: 8px;
}
.tb-label {
  color: var(--el-text-color-secondary);
  font-size: 14px;
}
.qa-body {
  flex: 1;
  overflow-y: auto;
  padding: 20px 16px;
}
.qa-empty {
  text-align: center;
  color: var(--el-text-color-secondary);
  padding-top: 48px;
}
.qa-empty h2 {
  color: var(--el-text-color-primary);
  margin: 12px 0 4px;
}
.empty-icon {
  color: var(--el-color-primary);
}
.examples {
  display: flex;
  flex-direction: column;
  gap: 10px;
  align-items: center;
  margin-top: 40px;
}
.example {
  cursor: pointer;
  max-width: 560px;
  font-size: 14px;
}
.example:hover {
  border-color: var(--el-color-primary);
  color: var(--el-color-primary);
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
  max-width: 76%;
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
.bubble.is-error {
  border-color: var(--el-color-danger);
  background: var(--el-color-danger-light-9);
}
.user-text {
  white-space: pre-wrap;
}
.status-line {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--el-text-color-secondary);
  font-size: 13px;
  margin-bottom: 6px;
}
.spin {
  animation: rot 1s linear infinite;
}
@keyframes rot {
  to {
    transform: rotate(360deg);
  }
}
.cursor {
  display: inline-block;
  animation: blink 1s step-end infinite;
  color: var(--el-color-primary);
}
@keyframes blink {
  50% {
    opacity: 0;
  }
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
.msg-foot {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 8px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.qa-input {
  display: flex;
  gap: 10px;
  align-items: flex-end;
  padding: 12px 16px;
  border-top: 1px solid var(--el-border-color-light);
  background: #fff;
}
.qa-input :deep(.el-textarea__inner) {
  box-shadow: none;
  border: 1px solid var(--el-border-color);
  border-radius: 8px;
}
.input-actions {
  display: flex;
  gap: 8px;
}
</style>
