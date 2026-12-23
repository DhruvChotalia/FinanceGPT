import React, { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Send, ThumbsUp, ThumbsDown, Zap, BookOpen } from 'lucide-react'
import { streamChat, submitFeedback, Citation, TraceStep, ChatResponse } from '../api/client'

interface Message {
  id:        string
  role:      'user' | 'assistant'
  content:   string
  citations: Citation[]
  trace:     TraceStep[]
  latency:   number
  cached:    boolean
  tokens:    number
  streaming: boolean
}

interface Props {
  docId:          string | null
  onTraceUpdate:  (trace: TraceStep[]) => void
  onQueryStart?:  (query: string) => void
  onQueryDone?:   (latencyMs: number, chunks: number) => void
}

const SUGGESTIONS = [
  'What are the key revenue drivers?',
  'Summarize the risk factors',
  'Compare gross margin year over year',
  'What liquidity concerns are mentioned?',
]

export default function ChatPanel({ docId, onTraceUpdate, onQueryStart, onQueryDone }: Props) {
  const [messages, setMessages]   = useState<Message[]>([])
  const [input, setInput]         = useState('')
  const [loading, setLoading]     = useState(false)
  const [expandedCitations, setExpandedCitations] = useState<string | null>(null)
  const bottomRef                 = useRef<HTMLDivElement>(null)
  const stopRef                   = useRef<(() => void) | null>(null)

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])

  const send = (query: string) => {
    if (!query.trim() || loading) return
    setInput('')
    setLoading(true)

    const userMsg: Message = { id: Date.now().toString(), role: 'user', content: query, citations: [], trace: [], latency: 0, cached: false, tokens: 0, streaming: false }
    const assistantId = (Date.now() + 1).toString()
    const assistantMsg: Message = { id: assistantId, role: 'assistant', content: '', citations: [], trace: [], latency: 0, cached: false, tokens: 0, streaming: true }
    setMessages(prev => [...prev, userMsg, assistantMsg])

    onQueryStart?.(query)
    const t0 = Date.now()
    const history = messages.map(m => ({ role: m.role, content: m.content }))
    stopRef.current = streamChat(query, history, docId, {
      onToken: (token) => {
        setMessages(prev => prev.map(m => m.id === assistantId ? { ...m, content: m.content + token } : m))
      },
      onTraceStep: (step) => {
        setMessages(prev => prev.map(m => m.id === assistantId ? { ...m, trace: [...m.trace, step] } : m))
        onTraceUpdate([step])
      },
      onDone: (result: ChatResponse) => {
        setMessages(prev => prev.map(m => m.id === assistantId ? {
          ...m,
          // If no tokens were streamed (cache hit), set content directly from result
          content:   m.content || result.answer || m.content,
          streaming: false,
          citations: result.citations ?? [],
          trace:     result.trace ?? [],
          latency:   result.latency_ms,
          cached:    result.cached,
          tokens:    result.tokens_used,
        } : m))
        onQueryDone?.(Date.now() - t0, (result.citations ?? []).length)
        setLoading(false)
      },
      onError: (err) => {
        setMessages(prev => prev.map(m => m.id === assistantId ? { ...m, content: `Error: ${err}`, streaming: false } : m))
        setLoading(false)
      },
    })
  }

  return (
    <div className="flex flex-col h-full">
      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full gap-6 text-center">
            <div>
              <h2 className="text-xl font-semibold text-gray-200 mb-1">FinanceGPT</h2>
              <p className="text-sm text-gray-500">Agentic RAG · Hybrid Retrieval · ReAct Agent</p>
            </div>
            <div className="grid grid-cols-2 gap-2 w-full max-w-md">
              {SUGGESTIONS.map(s => (
                <button key={s} onClick={() => send(s)}
                  className="text-xs text-left p-3 bg-gray-800/60 hover:bg-gray-700/60 border border-gray-700/50 rounded-lg text-gray-300 transition-colors">
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map(msg => (
          <div key={msg.id} className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            {msg.role === 'assistant' && (
              <div className="w-7 h-7 rounded-full bg-blue-600 flex items-center justify-center shrink-0 mt-0.5 text-xs font-bold">G</div>
            )}
            <div className={`max-w-[85%] rounded-2xl px-4 py-3 ${msg.role === 'user'
              ? 'bg-blue-600 text-white rounded-tr-sm'
              : 'bg-gray-800/80 text-gray-100 rounded-tl-sm'}`}>
              {msg.role === 'assistant' ? (
                <div className="prose prose-invert prose-sm max-w-none">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content || (msg.streaming ? '▌' : '')}</ReactMarkdown>
                </div>
              ) : <p className="text-sm">{msg.content}</p>}

              {/* Citations */}
              {msg.citations.length > 0 && (
                <div className="mt-2 pt-2 border-t border-gray-700/50">
                  <button onClick={() => setExpandedCitations(expandedCitations === msg.id ? null : msg.id)}
                    className="flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300">
                    <BookOpen className="w-3 h-3" />
                    {msg.citations.length} source{msg.citations.length > 1 ? 's' : ''}
                  </button>
                  {expandedCitations === msg.id && (
                    <div className="mt-2 space-y-1.5">
                      {msg.citations.slice(0, 3).map((c, i) => (
                        <div key={i} className="text-xs bg-gray-900/60 rounded p-2 border-l-2 border-blue-500/50">
                          <p className="text-gray-400 mb-0.5">{c.section ?? 'Section'} {c.page ? `· p.${c.page}` : ''} · score {c.score.toFixed(2)}</p>
                          <p className="text-gray-300 line-clamp-2">{c.content}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Meta row */}
              {msg.role === 'assistant' && !msg.streaming && (
                <div className="flex items-center gap-3 mt-2 pt-1.5 border-t border-gray-700/30">
                  <span className="text-xs text-gray-600">{msg.latency}ms</span>
                  {msg.cached && <span className="text-xs text-green-500 flex items-center gap-1"><Zap className="w-3 h-3" />cached</span>}
                  <div className="ml-auto flex gap-1">
                    <button onClick={() => submitFeedback(msg.id, 1)} className="p-1 hover:text-green-400 text-gray-600 transition-colors"><ThumbsUp className="w-3 h-3" /></button>
                    <button onClick={() => submitFeedback(msg.id, -1)} className="p-1 hover:text-red-400 text-gray-600 transition-colors"><ThumbsDown className="w-3 h-3" /></button>
                  </div>
                </div>
              )}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="p-4 border-t border-gray-800">
        <div className="flex gap-2 items-end">
          <textarea
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(input) } }}
            placeholder={docId ? 'Ask about this document…' : 'Ask about your documents…'}
            rows={1}
            className="flex-1 resize-none bg-gray-800/80 border border-gray-700 rounded-xl px-4 py-3 text-sm text-gray-100 placeholder-gray-500 focus:outline-none focus:border-blue-500 transition-colors"
          />
          <button
            onClick={() => send(input)}
            disabled={!input.trim() || loading}
            className="p-3 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            <Send className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  )
}
