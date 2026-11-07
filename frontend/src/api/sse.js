// SSE 流式问答客户端（Day 31）
//
// 后端 POST /api/chat/stream 需携带 Bearer JWT 且请求体为 JSON，原生 EventSource 只支持
// GET 且无法自定义请求头，故改用 fetch + ReadableStream 手动解析 SSE 帧。
//
// 帧格式（sse-starlette）：每帧以空行分隔，含 `event:` 与 `data:` 两类字段，data 为 JSON。
// 事件类型（见 chat_service.ask_stream 与 stream_service.answer_stream）：
//   meta      -> {conversation_id, message_id, user_message_id, kb_id}（会话标识，用于续问与恢复历史）
//   status    -> {stage, message?, evidence_count?, degraded?, top_score?, retrieval_ms?}
//   token     -> <string>（答案增量，打字机拼接）
//   citations -> <Array>（引用卡片数据）
//   done      -> {refused, answer_chars, evidence_count, citations_count, cache_hit?, ...}
import { TOKEN_KEY } from './request'

const BASE = import.meta.env.VITE_API_BASE_URL || '/'

function streamUrl() {
  const base = BASE.endsWith('/') ? BASE.slice(0, -1) : BASE
  return `${base}/api/chat/stream`
}

// 解析单个 SSE 帧为 { event, value }；data 按 JSON 解析，失败则回退原始字符串。
function parseFrame(frame) {
  let event = 'message'
  const dataLines = []
  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) {
      event = line.slice(6).trim()
    } else if (line.startsWith('data:')) {
      // 去掉 SSE 规范中冒号后的一个前导空格
      dataLines.push(line.slice(5).replace(/^ /, ''))
    }
  }
  const raw = dataLines.join('\n')
  let value = raw
  try {
    value = JSON.parse(raw)
  } catch {
    /* 保留原始字符串 */
  }
  return { event, value }
}

/**
 * 发起流式问答并按事件回调。
 * @param {{query: string, kb_id: number|null, conversation_id: number|null}} payload 请求体
 * @param {{onMeta?:Function,onStatus?:Function,onToken?:Function,onCitations?:Function,onDone?:Function,onError?:Function}} handlers
 * @param {AbortSignal} [signal] 中止信号（点击“停止”时触发）
 * @returns {Promise<void>} 流结束（正常或服务结束）时 resolve；网络/HTTP 错误经 onError 上报
 */
export async function streamChat(payload, handlers, signal) {
  const {
    onMeta = () => {},
    onStatus = () => {},
    onToken = () => {},
    onCitations = () => {},
    onDone = () => {},
    onError = () => {},
  } = handlers || {}

  const headers = { 'Content-Type': 'application/json', Accept: 'text/event-stream' }
  const token = localStorage.getItem(TOKEN_KEY)
  if (token) headers.Authorization = `Bearer ${token}`

  let resp
  try {
    resp = await fetch(streamUrl(), {
      method: 'POST',
      headers,
      body: JSON.stringify({
        query: payload.query,
        kb_id: payload.kb_id ?? null,
        conversation_id: payload.conversation_id ?? null,
      }),
      signal,
    })
  } catch (err) {
    if (err.name === 'AbortError') return
    onError(err)
    return
  }

  if (!resp.ok) {
    let detail = `请求失败（HTTP ${resp.status}）`
    try {
      const j = await resp.json()
      if (j && j.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch {
      /* 忽略解析失败 */
    }
    onError(new Error(detail))
    return
  }

  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const dispatch = (frame) => {
    if (!frame.trim()) return
    const { event, value } = parseFrame(frame)
    if (event === 'meta') onMeta(value && typeof value === 'object' ? value : {})
    else if (event === 'status') onStatus(value)
    else if (event === 'token') onToken(typeof value === 'string' ? value : String(value))
    else if (event === 'citations') onCitations(Array.isArray(value) ? value : [])
    else if (event === 'done') onDone(value && typeof value === 'object' ? value : {})
  }

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      // 统一换行符为 \n，再按空行切分完整帧（帧内 data 为单行 JSON）
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n')
      let idx
      while ((idx = buffer.indexOf('\n\n')) !== -1) {
        const frame = buffer.slice(0, idx)
        buffer = buffer.slice(idx + 2)
        dispatch(frame)
      }
    }
    // 冲刷收尾残帧
    if (buffer.trim()) dispatch(buffer)
  } catch (err) {
    if (err.name === 'AbortError') return
    onError(err)
  }
}

export default { streamChat }
