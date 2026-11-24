<script setup>
// 知识库管理页（Day 32）
// - 知识库列表 / 创建 / 删除（列表项悬停删除键，误建库可直接清理）
// - 文档拖拽上传（进度条，经 axios 自定义 http-request 复用 JWT 拦截器）
// - 文档列表 / 删除
// - 重建向量索引 + 状态展示
// - 处理状态轮询（每 3 秒）：文档 pending/processing、重建 pending/indexing 时自动刷新
// - 归属权限：后端按当前用户下发 manageable，非创建者且非管理员只读（隐藏上传/删除/重建入口）
// - 多租户可见性（加分项 6）：公共库全员可读并参与「全部公共知识库」检索；私有库仅创建者与管理员可见。
//   列表/详情展示 公共/私有 徽标；仅管理员建库时可选择 public（普通用户传 public 会被服务端收敛为 private）
// - 版本历史：展示 kb_version_logs 流水（谁在何时因何把库从 vN 推到 vN+1），仅可追溯、不支持回滚
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import request from '@/api/request'
import { kbApi, docApi } from '@/api'
import { useAuthStore } from '@/stores/auth'

const DOC_ACTIVE = ['pending', 'processing'] // 需继续轮询的文档状态
const REINDEX_ACTIVE = ['pending', 'indexing'] // 需继续轮询的重建状态

const kbs = ref([])
const selectedKbId = ref(null)
const docs = ref([])
const docsLoading = ref(false)
const uploads = ref([]) // 自定义上传进度：{ uid, name, percent, status }
const reindex = ref(null) // { state, total_vectors, doc_count, error }
const versions = ref([]) // 版本流水（倒序，最多 50 条）
const versionsLoading = ref(false)

const createVisible = ref(false)
const creating = ref(false)
const createForm = reactive({ name: '', description: '', visibility: 'private' })
const auth = useAuthStore()
const isAdmin = computed(() => auth.isAdmin)
const myName = computed(() => auth.username)

const VIS_TEXT = { public: '公共', private: '私有' }
function visText(v) {
  return VIS_TEXT[v] || v || '公共'
}
function visType(v) {
  return v === 'public' ? 'success' : 'warning'
}

let docTimer = null
let reindexTimer = null

const selectedKb = computed(() => kbs.value.find((k) => k.id === selectedKbId.value) || null)
const reindexActive = computed(() => !!reindex.value && REINDEX_ACTIVE.includes(reindex.value.state))
// 写操作入口显隐依据：完全取服务端的 manageable，不在前端重复归属规则
const canManage = computed(() => !!selectedKb.value?.manageable)

// ---------- 工具 ----------
function fmtSize(bytes) {
  if (bytes == null) return '-'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

const DOC_STATUS = {
  pending: { text: '排队中', type: 'info' },
  processing: { text: '处理中', type: 'warning' },
  completed: { text: '已完成', type: 'success' },
  failed: { text: '失败', type: 'danger' },
}
function statusText(s) {
  return DOC_STATUS[s]?.text || s
}
function statusType(s) {
  return DOC_STATUS[s]?.type || 'info'
}

const REINDEX_TEXT = {
  pending: '排队中',
  indexing: '重建中',
  completed: '已完成',
  failed: '失败',
  unknown: '未重建',
}
function reindexText(s) {
  return REINDEX_TEXT[s] || s || '未重建'
}
function reindexType(s) {
  if (s === 'completed') return 'success'
  if (s === 'failed') return 'danger'
  if (REINDEX_ACTIVE.includes(s)) return 'warning'
  return 'info'
}

// ---------- 加载 ----------
async function loadKbs() {
  kbs.value = await kbApi.list()
  if (!kbs.value.some((k) => k.id === selectedKbId.value)) {
    selectKb(kbs.value[0]?.id ?? null)
  }
}

async function selectKb(id) {
  clearTimers()
  selectedKbId.value = id
  docs.value = []
  reindex.value = null
  versions.value = []
  if (id == null) return
  await Promise.all([loadDocs(), refreshReindex(), loadVersions()])
}

async function loadDocs() {
  if (selectedKbId.value == null) return
  docsLoading.value = docs.value.length === 0
  try {
    docs.value = await kbApi.documents(selectedKbId.value)
  } finally {
    docsLoading.value = false
  }
  manageDocPolling()
}

function manageDocPolling() {
  const active = docs.value.some((d) => DOC_ACTIVE.includes(d.status))
  if (active && !docTimer) {
    docTimer = setInterval(loadDocs, 3000)
  } else if (!active && docTimer) {
    clearInterval(docTimer)
    docTimer = null
    loadVersions() // 入库后台任务跑完才写版本流水，此时刷一次才能看到
  }
}

async function refreshReindex() {
  if (selectedKbId.value == null) return
  try {
    reindex.value = await kbApi.reindexStatus(selectedKbId.value)
  } catch {
    reindex.value = null
  }
  if (reindex.value && REINDEX_ACTIVE.includes(reindex.value.state)) startReindexPolling()
}

function startReindexPolling() {
  if (reindexTimer) clearInterval(reindexTimer)
  reindexTimer = setInterval(async () => {
    if (selectedKbId.value == null) return
    reindex.value = await kbApi.reindexStatus(selectedKbId.value)
    if (!REINDEX_ACTIVE.includes(reindex.value.state)) {
      clearInterval(reindexTimer)
      reindexTimer = null
      loadKbs() // 重建完成，刷新文档计数
      loadVersions() // 重建成功会递增版本并落一条 reindex 流水
    }
  }, 3000)
}

function clearTimers() {
  if (docTimer) {
    clearInterval(docTimer)
    docTimer = null
  }
  if (reindexTimer) {
    clearInterval(reindexTimer)
    reindexTimer = null
  }
}

// ---------- 版本流水 ----------
async function loadVersions() {
  if (selectedKbId.value == null) {
    versions.value = []
    return
  }
  versionsLoading.value = versions.value.length === 0
  try {
    versions.value = await kbApi.versions(selectedKbId.value)
  } catch {
    versions.value = [] // 接口异常降级为空列表，不影响库/文档主体功能
  } finally {
    versionsLoading.value = false
  }
}

const VER_TYPE = { create: 'primary', document_add: 'success', document_delete: 'danger', reindex: 'warning' }
function verType(action) {
  return VER_TYPE[action] || 'info'
}
function fmtTime(s) {
  return s ? new Date(s).toLocaleString() : '-'
}

// ---------- 创建知识库 ----------
function openCreate() {
  createForm.name = ''
  createForm.description = ''
  createForm.visibility = 'private' // 安全默认：私有（仅管理员可建公共库）
  createVisible.value = true
}

async function submitCreate() {
  if (!createForm.name.trim()) {
    ElMessage.warning('请输入知识库名称')
    return
  }
  creating.value = true
  try {
    const kb = await kbApi.create({
      name: createForm.name.trim(),
      description: createForm.description,
      visibility: createForm.visibility,
    })
    ElMessage.success('知识库已创建')
    createVisible.value = false
    await loadKbs()
    selectKb(kb.id)
  } catch {
    /* 拦截器已提示（重名 409 等） */
  } finally {
    creating.value = false
  }
}

// ---------- 删除知识库 ----------
async function removeKb(k) {
  // 删正在重建索引的库会让后台任务对着已不存在的 kb 跑完，先拦住
  if (k.id === selectedKbId.value && reindexActive.value) {
    ElMessage.warning('该知识库正在重建索引，请等待完成后再删除')
    return
  }
  const scope = k.document_count
    ? `将一并删除 ${k.document_count} 个文档及其切片、向量与关键词索引，以及该库下的历史会话。`
    : '该库暂无文档。'
  try {
    await ElMessageBox.confirm(
      `确认删除知识库「${k.name}」？${scope}此操作不可恢复。`,
      '删除确认',
      {
        type: 'warning',
        confirmButtonText: '删除',
        cancelButtonText: '取消',
        confirmButtonClass: 'el-button--danger',
      },
    )
  } catch {
    return // 取消
  }
  try {
    await kbApi.remove(k.id)
    ElMessage.success('知识库已删除')
    // 删的是当前选中库时，loadKbs 会自动切到列表首个；定时器由 selectKb 清理
    await loadKbs()
  } catch {
    /* 拦截器已提示（不存在 404 等） */
  }
}

// ---------- 上传 ----------
function beforeUpload(file) {
  if (selectedKbId.value == null) {
    ElMessage.warning('请先选择或新建知识库')
    return false
  }
  if (!canManage.value) {
    ElMessage.warning('该知识库由他人创建，仅创建者本人与管理员可上传文档')
    return false
  }
  const ok = /\.(pdf|txt|md)$/i.test(file.name)
  if (!ok) ElMessage.error('仅支持 PDF / TXT / Markdown 文件')
  return ok
}

function doUpload(option) {
  const file = option.file
  const track = reactive({ uid: file.uid, name: file.name, percent: 0, status: 'uploading' })
  uploads.value.push(track)
  const form = new FormData()
  form.append('file', file)

  request
    .post(`/api/kb/${selectedKbId.value}/documents`, form, {
      onUploadProgress: (e) => {
        const total = e.total || file.size
        track.percent = total ? Math.min(99, Math.round((e.loaded * 100) / total)) : 0
        option.onProgress({ percent: track.percent }, file)
      },
    })
    .then((res) => {
      track.percent = 100
      track.status = 'done'
      option.onSuccess(res, file)
      ElMessage.success(`已上传：${file.name}`)
      loadDocs()
      loadKbs()
    })
    .catch((err) => {
      track.status = 'error'
      option.onError(err, file)
    })
    .finally(() => {
      setTimeout(() => {
        uploads.value = uploads.value.filter((u) => u.uid !== file.uid)
      }, 1600)
    })
}

// ---------- 删除文档 ----------
async function removeDoc(row) {
  try {
    await ElMessageBox.confirm(`确认删除文档「${row.filename}」？将清理其向量与切片。`, '删除确认', {
      type: 'warning',
      confirmButtonText: '删除',
      confirmButtonClass: 'el-button--danger',
    })
  } catch {
    return // 取消
  }
  await docApi.remove(row.id)
  ElMessage.success('文档已删除')
  loadDocs()
  loadKbs()
  loadVersions()
}

// ---------- 重建索引 ----------
async function doReindex() {
  if (selectedKbId.value == null) return
  await kbApi.reindex(selectedKbId.value)
  reindex.value = { state: 'pending' }
  ElMessage.success('重建索引任务已启动')
  startReindexPolling()
}

onMounted(loadKbs)
onBeforeUnmount(clearTimers)
</script>

<template>
  <div class="kb-page">
    <!-- 左：知识库列表 -->
    <aside class="kb-list">
      <div class="panel-head">
        <span class="panel-title"><el-icon><Collection /></el-icon> 知识库</span>
        <el-button type="primary" size="small" @click="openCreate">
          <el-icon><Plus /></el-icon>
          新建
        </el-button>
      </div>
      <el-scrollbar class="list-scroll">
        <div
          v-for="k in kbs"
          :key="k.id"
          class="kb-item"
          :class="{ active: k.id === selectedKbId }"
          @click="selectKb(k.id)"
        >
          <div class="kb-row">
            <div class="kb-name">{{ k.name }}</div>
            <el-button
              v-if="k.manageable"
              class="kb-del"
              type="danger"
              text
              size="small"
              title="删除知识库"
              @click.stop="removeKb(k)"
            >
              <el-icon><Delete /></el-icon>
            </el-button>
          </div>
          <div class="kb-meta">
            <el-tag :type="visType(k.visibility)" size="small" effect="light">{{ visText(k.visibility) }}</el-tag>
            <!-- 创建者：非本人创建（admin 审计他人私有库 / 公共库作者）时展示，同名库靠它区分 -->
            <span v-if="k.owner_username && k.owner_username !== myName" class="kb-owner">
              @{{ k.owner_username }}
            </span>
            <el-icon><Document /></el-icon>
            <span>{{ k.document_count }} 文档</span>
            <el-divider direction="vertical" />
            <span>v{{ k.version }}</span>
          </div>
        </div>
        <el-empty v-if="!kbs.length" description="暂无知识库" :image-size="60" />
      </el-scrollbar>
    </aside>

    <!-- 右：详情 -->
    <section class="kb-detail">
      <template v-if="selectedKb">
        <div class="detail-head">
          <div class="dh-title">
            <h2>
              {{ selectedKb.name }}
              <el-tag :type="visType(selectedKb.visibility)" size="small" effect="light" class="dh-vis">
                {{ visText(selectedKb.visibility) }}
              </el-tag>
              <span v-if="selectedKb.owner_username" class="dh-owner">
                创建者：{{ selectedKb.owner_username }}
              </span>
            </h2>
            <p v-if="selectedKb.description" class="dh-desc">{{ selectedKb.description }}</p>
          </div>
          <div class="dh-actions">
            <el-tag v-if="reindex && reindex.state !== 'unknown'" :type="reindexType(reindex.state)" size="small">
              重建：{{ reindexText(reindex.state) }}
              <template v-if="reindex.state === 'completed' && reindex.total_vectors != null">
                （{{ reindex.total_vectors }} 向量）
              </template>
            </el-tag>
            <el-button v-if="canManage" :disabled="reindexActive" :loading="reindexActive" @click="doReindex">
              <el-icon><Refresh /></el-icon>
              重建索引
            </el-button>
          </div>
        </div>

        <!-- 上传：仅创建者本人与管理员可见（服务端同样会回 403） -->
        <el-upload
          v-if="canManage"
          class="uploader"
          drag
          multiple
          accept=".pdf,.txt,.md"
          :show-file-list="false"
          :data="{}"
          :before-upload="beforeUpload"
          :http-request="doUpload"
        >
          <el-icon class="up-icon"><UploadFilled /></el-icon>
          <div class="up-text">将文件拖到此处，或 <em>点击上传</em></div>
          <template #tip>
            <div class="up-tip">支持 PDF / TXT / Markdown（扫描版教材的 OCR 产物），单个文件上限 50MB，上传后自动解析、清洗、切分并建立向量与 BM25 索引</div>
          </template>
        </el-upload>
        <el-alert
          v-else
          class="readonly-tip"
          type="info"
          :closable="false"
          show-icon
          title="只读知识库"
          description="该知识库由他人创建，仅创建者本人与管理员可上传、删除文档或重建索引；你仍可在问答页检索它。"
        />

        <!-- 上传进度 -->
        <div v-if="uploads.length" class="uploads">
          <div v-for="u in uploads" :key="u.uid" class="up-row">
            <span class="up-name">{{ u.name }}</span>
            <el-progress
              :percentage="u.percent"
              :status="u.status === 'error' ? 'exception' : u.status === 'done' ? 'success' : ''"
              :stroke-width="8"
              style="flex: 1"
            />
          </div>
        </div>

        <!-- 文档列表 -->
        <el-table :data="docs" v-loading="docsLoading" class="doc-table" empty-text="暂无文档">
          <el-table-column prop="filename" label="文件名" min-width="220" show-overflow-tooltip />
          <el-table-column prop="file_type" label="类型" width="80" />
          <el-table-column label="大小" width="110">
            <template #default="{ row }">{{ fmtSize(row.size) }}</template>
          </el-table-column>
          <el-table-column label="状态" width="110">
            <template #default="{ row }">
              <el-tag :type="statusType(row.status)" size="small" effect="light">{{ statusText(row.status) }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column label="创建时间" width="180">
            <template #default="{ row }">{{ new Date(row.created_at).toLocaleString() }}</template>
          </el-table-column>
          <el-table-column v-if="canManage" label="操作" width="90" fixed="right">
            <template #default="{ row }">
              <el-button type="danger" text size="small" @click="removeDoc(row)">
                <el-icon><Delete /></el-icon>
                删除
              </el-button>
            </template>
          </el-table-column>
        </el-table>

        <!-- 版本历史：把 kb.version 的每一次递增还原成可阅读的业务变更 -->
        <div class="ver-block">
          <div class="ver-head">
            <span class="ver-title"><el-icon><Clock /></el-icon> 版本历史</span>
            <span class="ver-sub">
              当前 v{{ selectedKb.version }}
              <el-divider direction="vertical" />
              最近 {{ versions.length }} 条变更
              <el-divider direction="vertical" />
              仅记录变更事实，不支持回滚
            </span>
          </div>
          <el-timeline v-if="versions.length || versionsLoading" v-loading="versionsLoading" class="ver-timeline">
            <el-timeline-item
              v-for="v in versions"
              :key="v.id"
              :type="verType(v.action)"
              :timestamp="fmtTime(v.created_at)"
              placement="top"
            >
              <div class="ver-line">
                <el-tag :type="verType(v.action)" size="small" effect="light">{{ v.action_text }}</el-tag>
                <span class="ver-num">v{{ v.prev_version }} → v{{ v.version }}</span>
                <span class="ver-detail">{{ v.detail || '（无摘要）' }}</span>
                <span class="ver-op">{{ v.operator_name || '系统任务' }}</span>
              </div>
            </el-timeline-item>
          </el-timeline>
          <el-empty v-else description="暂无版本流水" :image-size="50" />
        </div>
      </template>

      <el-empty v-else description="请选择或新建知识库" />
    </section>

    <!-- 新建对话框 -->
    <el-dialog v-model="createVisible" title="新建知识库" width="440px">
      <el-form label-width="60px" @submit.prevent>
        <el-form-item label="名称" required>
          <el-input v-model="createForm.name" maxlength="100" show-word-limit placeholder="全局唯一" />
        </el-form-item>
        <el-form-item label="描述">
          <el-input v-model="createForm.description" type="textarea" :rows="2" maxlength="500" show-word-limit />
        </el-form-item>
        <el-form-item label="可见性">
          <!-- 多租户（加分项 6）：普通用户恒为私有；仅管理员可选公共库 -->
          <el-radio-group v-if="isAdmin" v-model="createForm.visibility">
            <el-radio value="private">私有（仅自己与管理员可见）</el-radio>
            <el-radio value="public">公共（所有登录用户可检索）</el-radio>
          </el-radio-group>
          <span v-else class="vis-hint">私有（仅你本人与管理员可见）</span>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="createVisible = false">取消</el-button>
        <el-button type="primary" :loading="creating" @click="submitCreate">创建</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.kb-page {
  display: flex;
  height: calc(100vh - 60px);
}
.kb-list {
  flex: 0 0 260px;
  border-right: 1px solid var(--el-border-color-light);
  background: #fff;
  display: flex;
  flex-direction: column;
}
.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 14px 16px;
  border-bottom: 1px solid var(--el-border-color-lighter);
}
.panel-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
}
.list-scroll {
  flex: 1;
}
.kb-item {
  padding: 12px 16px;
  cursor: pointer;
  border-left: 3px solid transparent;
}
.kb-item:hover {
  background: var(--el-fill-color-light);
}
.kb-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
/* 删除键平时略弱化（仍可见），悬停列表项或按钮自身时变清晰 */
.kb-del {
  flex: none;
  padding: 2px;
  height: 20px;
  opacity: 0.6;
  transition: opacity 0.15s;
}
.kb-item:hover .kb-del,
.kb-del:focus-visible {
  opacity: 1;
}
.kb-item.active {
  background: var(--el-color-primary-light-9);
  border-left-color: var(--el-color-primary);
}
.kb-name {
  flex: 1;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 4px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.kb-meta {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.kb-owner {
  max-width: 72px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.dh-owner {
  margin-left: 8px;
  font-size: 13px;
  font-weight: normal;
  color: var(--el-text-color-secondary);
}
.kb-detail {
  flex: 1;
  overflow-y: auto;
  padding: 20px 24px;
}
.detail-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  margin-bottom: 16px;
}
.dh-title h2 {
  margin: 0;
  font-size: 18px;
}
.dh-vis {
  margin-left: 8px;
  vertical-align: middle;
}
.vis-hint {
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.dh-desc {
  margin: 6px 0 0;
  color: var(--el-text-color-secondary);
  font-size: 13px;
}
.dh-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}
.uploader {
  margin-bottom: 12px;
}
.readonly-tip {
  margin-bottom: 12px;
}
.uploader :deep(.el-upload-dragger) {
  padding: 22px;
}
.up-icon {
  font-size: 42px;
  color: var(--el-text-color-placeholder);
}
.up-text {
  font-size: 14px;
  color: var(--el-text-color-regular);
}
.up-text em {
  color: var(--el-color-primary);
  font-style: normal;
}
.up-tip {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  margin-top: 6px;
}
.uploads {
  margin-bottom: 14px;
}
.up-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 6px;
}
.up-name {
  flex: 0 0 200px;
  font-size: 13px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-table {
  width: 100%;
}
.ver-block {
  margin-top: 20px;
  padding-top: 14px;
  border-top: 1px solid var(--el-border-color-lighter);
}
.ver-head {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}
.ver-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 14px;
  font-weight: 600;
}
.ver-sub {
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.ver-timeline {
  padding-left: 2px;
  margin-top: 4px;
}
.ver-line {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 13px;
}
.ver-num {
  font-family: var(--el-font-family-mono, monospace);
  color: var(--el-text-color-regular);
}
.ver-detail {
  color: var(--el-text-color-secondary);
}
.ver-op {
  padding: 0 6px;
  border-radius: 4px;
  background: var(--el-fill-color-light);
  color: var(--el-text-color-secondary);
  font-size: 12px;
}
</style>
