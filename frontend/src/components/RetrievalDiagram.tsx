import React, { useEffect, useCallback } from 'react'
import {
  ReactFlow, Background, Node, Edge, NodeTypes,
  useNodesState, useEdgesState, MarkerType, BackgroundVariant,
  Handle, Position,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'

interface Props {
  query:       string
  hydeQuery?:  string
  bm25Count?:  number
  denseCount?: number
  mergedCount?:number
  finalCount?: number
  latencyMs?:  number
  isRunning:   boolean
}

type StepStatus = 'waiting' | 'active' | 'done'

interface StepState {
  id:     string
  status: StepStatus
  value?: string | number
}

function getSteps(props: Props, activeIdx: number): StepState[] {
  const { hydeQuery, bm25Count, denseCount, mergedCount, finalCount, isRunning } = props
  const all = [
    { id: 'hyde',    value: hydeQuery   ?? '…' },
    { id: 'bm25',    value: bm25Count   != null ? `${bm25Count} docs`   : '…' },
    { id: 'dense',   value: denseCount  != null ? `${denseCount} docs`  : '…' },
    { id: 'rrf',     value: mergedCount != null ? `${mergedCount} docs`  : '…' },
    { id: 'reranker',value: finalCount  != null ? `${finalCount} chunks` : '…' },
  ]
  return all.map((s, i) => ({
    id:     s.id,
    value:  s.value,
    status: !isRunning && finalCount != null
      ? 'done'
      : i < activeIdx  ? 'done'
      : i === activeIdx ? 'active'
      : 'waiting',
  }))
}

const STEP_META: Record<string, { emoji: string; color: string; bg: string; label: string; desc: string }> = {
  hyde:     { emoji: '💡', color: '#6366f1', bg: '#1e1b4b', label: 'HyDE Expansion',   desc: 'Generate hypothetical answer to expand query' },
  bm25:     { emoji: '📋', color: '#3b82f6', bg: '#1e3a5f', label: 'BM25 Sparse',       desc: 'Lexical keyword matching (rank_bm25)' },
  dense:    { emoji: '🧠', color: '#8b5cf6', bg: '#2e1065', label: 'Dense Semantic',    desc: 'all-MiniLM-L6-v2 cosine similarity search' },
  rrf:      { emoji: '🔀', color: '#10b981', bg: '#064e3b', label: 'RRF Fusion',        desc: 'Reciprocal Rank Fusion merges both result sets' },
  reranker: { emoji: '🏆', color: '#f59e0b', bg: '#451a03', label: 'Cross-Encoder',     desc: 'ms-marco-MiniLM-L-6-v2 reranks for precision' },
}

function StepNode({ data }: { data: any }) {
  const meta   = STEP_META[data.id]
  const isActive = data.status === 'active'
  const isDone   = data.status === 'done'

  return (
    <div
      className="relative rounded-2xl border-2 transition-all duration-500"
      style={{
        background:  data.status === 'waiting' ? '#0f172a' : meta.bg,
        borderColor: isDone ? '#10b981' : isActive ? meta.color : '#1e293b',
        boxShadow:   isActive ? `0 0 32px ${meta.color}66, 0 0 12px ${meta.color}44` : isDone ? '0 0 12px #10b98144' : 'none',
        minWidth:    190,
        padding:     '14px 16px',
        opacity:     data.status === 'waiting' ? 0.45 : 1,
      }}
    >
      <Handle type="target" position={Position.Left}  style={{ background: isDone ? '#10b981' : meta.color, border: 'none', width: 8, height: 8 }} />
      <Handle type="source" position={Position.Right} style={{ background: isDone ? '#10b981' : meta.color, border: 'none', width: 8, height: 8 }} />

      {isActive && <div className="absolute inset-0 rounded-2xl animate-ping opacity-10" style={{ border: `2px solid ${meta.color}` }} />}

      <div className="flex items-center gap-2 mb-1.5">
        <span className="text-lg">{meta.emoji}</span>
        <div>
          <p className="text-xs font-bold text-white leading-tight">{meta.label}</p>
          {isDone && data.value && data.value !== '…' && (
            <p className="text-xs font-mono" style={{ color: meta.color }}>{data.value}</p>
          )}
        </div>
        {isDone && <span className="ml-auto text-green-400 text-sm">✓</span>}
        {isActive && <span className="ml-auto w-2 h-2 rounded-full animate-pulse" style={{ background: meta.color }} />}
      </div>

      <p className="text-xs" style={{ color: data.status === 'waiting' ? '#374151' : `${meta.color}99` }}>{meta.desc}</p>
    </div>
  )
}

const nodeTypes: NodeTypes = { step: StepNode }

export default function RetrievalDiagram(props: Props) {
  const { query, latencyMs, finalCount, isRunning } = props
  const [activeIdx, setActiveIdx] = React.useState(0)

  useEffect(() => {
    if (!isRunning) { setActiveIdx(99); return }
    setActiveIdx(0)
    let i = 0
    const t = setInterval(() => {
      i++
      setActiveIdx(i)
      if (i >= 4) clearInterval(t)
    }, 700)
    return () => clearInterval(t)
  }, [isRunning, query])

  const steps = getSteps(props, activeIdx)

  const nodes: Node[] = steps.map((s, i) => ({
    id:       s.id,
    type:     'step',
    position: { x: i * 260, y: 80 },
    data:     { ...s, ...STEP_META[s.id] },
  }))

  const edges: Edge[] = steps.slice(0, -1).map((s, i) => {
    const next   = steps[i + 1]
    const isDone = s.status === 'done'
    const color  = isDone ? '#10b981' : '#1e293b'
    return {
      id:       `e-${s.id}-${next.id}`,
      source:   s.id,
      target:   next.id,
      animated: isDone,
      style:    { stroke: color, strokeWidth: isDone ? 2.5 : 1.5, opacity: isDone ? 0.9 : 0.4 },
      markerEnd: { type: MarkerType.ArrowClosed, color, width: 16, height: 16 },
      type:     'smoothstep',
    }
  })

  const [rfNodes, setNodes, onNodesChange] = useNodesState(nodes)
  const [rfEdges, setEdges, onEdgesChange] = useEdgesState(edges)

  useEffect(() => { setNodes(nodes); setEdges(edges) }, [steps, activeIdx])

  const allDone = !isRunning && finalCount != null
  const currentStep = STEP_META[steps.find(s => s.status === 'active')?.id ?? '']

  return (
    <div className="p-4 h-full flex flex-col gap-3">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <p className="text-sm font-semibold text-gray-200">Hybrid Retrieval Flow</p>
          <p className="text-xs text-gray-500 mt-0.5 italic truncate max-w-xs">"{query}"</p>
        </div>
        <div className="flex items-center gap-2">
          {allDone && latencyMs != null && (
            <span className="text-xs px-3 py-1 rounded-full bg-emerald-900/40 text-emerald-400 border border-emerald-500/30 font-mono">
              {latencyMs}ms · {finalCount} chunks
            </span>
          )}
          {isRunning && (
            <span className="text-xs px-3 py-1 rounded-full bg-blue-900/40 text-blue-400 border border-blue-500/30 animate-pulse">
              {currentStep?.label ?? 'Retrieving…'}
            </span>
          )}
        </div>
      </div>

      {/* HyDE query preview */}
      {props.hydeQuery && props.hydeQuery !== '…' && (
        <div className="rounded-xl border border-indigo-500/20 bg-indigo-950/30 p-3">
          <p className="text-xs text-indigo-400 font-semibold mb-1">💡 HyDE Hypothetical Answer</p>
          <p className="text-xs text-gray-400 italic line-clamp-2">{props.hydeQuery}</p>
        </div>
      )}

      <div className="flex-1 rounded-2xl overflow-hidden border border-gray-800" style={{ minHeight: 280 }}>
        <ReactFlow
          nodes={rfNodes} edges={rfEdges}
          onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
          nodeTypes={nodeTypes}
          fitView fitViewOptions={{ padding: 0.25 }}
          proOptions={{ hideAttribution: true }}
          panOnDrag={false} zoomOnScroll={false} nodesDraggable={false}
          onInit={(instance) => { setTimeout(() => instance.fitView({ padding: 0.25 }), 100) }}
        >
          <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#1e293b" />
        </ReactFlow>
      </div>

      {/* Tech badges */}
      <div className="flex flex-wrap gap-1.5">
        {[
          { label: 'BM25',               color: '#3b82f6' },
          { label: 'sentence-transformers',color: '#8b5cf6' },
          { label: 'RRF fusion',          color: '#10b981' },
          { label: 'cross-encoder',       color: '#f59e0b' },
          { label: 'HyDE',               color: '#6366f1' },
          { label: 'Multi-query',         color: '#ec4899' },
          { label: 'Redis cache',         color: '#64748b' },
        ].map(t => (
          <span key={t.label} className="text-xs px-2.5 py-1 rounded-full border font-mono"
            style={{ color: t.color, borderColor: `${t.color}40`, background: `${t.color}12` }}>
            {t.label}
          </span>
        ))}
      </div>
    </div>
  )
}
