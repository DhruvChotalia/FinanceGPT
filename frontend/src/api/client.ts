const BASE = import.meta.env.VITE_API_URL ?? ''

export interface Citation {
  chunk_id: string
  content:  string
  score:    number
  page:     number | null
  section:  string | null
  doc_id:   string
}

export interface TraceStep {
  step:        number
  tool:        string
  input:       Record<string, unknown>
  observation: string
}

export interface ChatResponse {
  answer:      string
  citations:   Citation[]
  trace:       TraceStep[]
  tokens_used: number
  latency_ms:  number
  cached:      boolean
  timestamp:   string
}

export interface Document {
  doc_id:      string
  filename:    string
  company:     string
  report_type: string
  fiscal_year: string
  chunk_count: number
  page_count:  number
  kpis:        Record<string, string>
}

export interface IngestionStatus {
  job_id:    string
  doc_id:    string
  filename:  string
  status:    'queued' | 'processing' | 'ready' | 'failed'
  progress:  number
  message:   string
  company?:  string
  chunk_count?: number
}

export interface CacheStats {
  total_queries:            number
  cache_hits:               number
  cache_misses:             number
  hit_rate_pct:             number
  estimated_cost_saved_usd: number
}

export interface ExperimentSummary {
  runs: number
  avg:  Record<string, number>
}

// ── Upload ────────────────────────────────────────────────────────────────────

export async function uploadDocument(file: File): Promise<IngestionStatus> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/api/documents/upload`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function pollJobStatus(jobId: string): Promise<IngestionStatus> {
  const res = await fetch(`${BASE}/api/documents/status/${jobId}`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function listDocuments(): Promise<Document[]> {
  const res = await fetch(`${BASE}/api/documents`)
  if (!res.ok) throw new Error(await res.text())
  const data = await res.json()
  return data.documents
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`${BASE}/api/documents/${docId}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(await res.text())
}

// ── Chat (SSE streaming) ──────────────────────────────────────────────────────

export interface StreamHandlers {
  onToken:       (token: string) => void
  onTraceStep:   (step: TraceStep) => void
  onDone:        (result: ChatResponse) => void
  onError:       (err: string) => void
}

export function streamChat(
  query: string,
  conversation: { role: string; content: string }[],
  docId: string | null,
  handlers: StreamHandlers,
): () => void {
  const ctrl = new AbortController()

  fetch(`${BASE}/api/chat/stream`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify({ query, conversation, doc_id: docId, use_cache: true }),
    signal:  ctrl.signal,
  }).then(async (res) => {
    if (!res.ok) { handlers.onError(await res.text()); return }
    const reader = res.body!.getReader()
    const dec = new TextDecoder()
    let buf = ''
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buf += dec.decode(value, { stream: true })
      const lines = buf.split('\n')
      buf = lines.pop() ?? ''
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const payload = JSON.parse(line.slice(6))
        if (payload.type === 'token')       handlers.onToken(payload.data)
        else if (payload.type === 'trace_step') handlers.onTraceStep(payload.data)
        else if (payload.type === 'done')   handlers.onDone(payload.data)
      }
    }
  }).catch((e) => {
    if (e.name !== 'AbortError') handlers.onError(String(e))
  })

  return () => ctrl.abort()
}

// ── Stats ─────────────────────────────────────────────────────────────────────

export async function getCacheStats(): Promise<CacheStats> {
  const res = await fetch(`${BASE}/api/cache/stats`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function getExperimentSummary(): Promise<ExperimentSummary> {
  const res = await fetch(`${BASE}/api/experiments/summary`)
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function submitFeedback(messageId: string, rating: 1 | -1): Promise<void> {
  await fetch(`${BASE}/api/feedback`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify({ message_id: messageId, rating }),
  })
}
