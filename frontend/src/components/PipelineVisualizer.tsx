import React, { useEffect, useMemo } from 'react'
import {
  ReactFlow, Background, Node, Edge, NodeTypes,
  useNodesState, useEdgesState, MarkerType, BackgroundVariant,
  Handle, Position,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'

export interface PipelineStage {
  id:       string
  label:    string
  detail:   string
  status:   'waiting' | 'active' | 'done'
  progress: number
}

interface Props {
  stages:   PipelineStage[]
  filename: string
}

const STAGE_META: Record<string, { emoji: string; color: string; bg: string; desc: string }> = {
  parse:  { emoji: '📄', color: '#6366f1', bg: '#1e1b4b', desc: 'Extract text from PDF/DOCX/TXT' },
  chunk:  { emoji: '✂️',  color: '#3b82f6', bg: '#1e3a5f', desc: 'Hierarchical parent-child chunking' },
  embed:  { emoji: '🧮', color: '#8b5cf6', bg: '#2e1065', desc: 'all-MiniLM-L6-v2 → 384-dim vectors' },
  store:  { emoji: '🗄️',  color: '#10b981', bg: '#064e3b', desc: 'Upsert chunks into ChromaDB' },
  kpi:    { emoji: '📊', color: '#f59e0b', bg: '#451a03', desc: 'Extract financial KPIs & metrics' },
}

function StageNode({ data }: { data: any }) {
  const meta   = STAGE_META[data.id] ?? { emoji: '⚙️', color: '#64748b', bg: '#1e293b', desc: '' }
  const isActive = data.status === 'active'
  const isDone   = data.status === 'done'
  const isWait   = data.status === 'waiting'

  const statusColor = isDone ? '#10b981' : isActive ? meta.color : '#374151'

  return (
    <div
      className="relative rounded-2xl border-2 transition-all duration-500"
      style={{
        background:  isWait ? '#0f172a' : meta.bg,
        borderColor: isDone ? '#10b981' : isActive ? meta.color : '#1e293b',
        boxShadow:   isActive ? `0 0 32px ${meta.color}66, 0 0 12px ${meta.color}44` : isDone ? '0 0 12px #10b98144' : 'none',
        minWidth:    180,
        padding:     '14px 16px',
        opacity:     isWait ? 0.5 : 1,
      }}
    >
      <Handle type="target" position={Position.Left}  style={{ background: statusColor, border: 'none', width: 8, height: 8 }} />
      <Handle type="source" position={Position.Right} style={{ background: statusColor, border: 'none', width: 8, height: 8 }} />

      {isActive && <div className="absolute inset-0 rounded-2xl animate-ping opacity-10" style={{ border: `2px solid ${meta.color}` }} />}

      {/* Status badge */}
      <div className="flex items-center gap-2 mb-2">
        <span className="text-lg">{meta.emoji}</span>
        <span className="text-sm font-bold text-white">{data.label}</span>
        <span className="ml-auto text-lg">
          {isDone ? '✅' : isActive ? <span className="inline-block animate-spin">⚙️</span> : '⏳'}
        </span>
      </div>

      {/* Description */}
      <p className="text-xs mb-2" style={{ color: isWait ? '#374151' : `${meta.color}cc` }}>{meta.desc}</p>

      {/* Detail text (live) */}
      {data.detail && (
        <p className="text-xs font-mono text-gray-400 mb-2 truncate">{data.detail}</p>
      )}

      {/* Progress bar */}
      {(isActive || isDone) && (
        <div className="h-1.5 rounded-full bg-gray-800 overflow-hidden">
          <div
            className="h-full rounded-full transition-all duration-700"
            style={{
              width:      `${isDone ? 100 : data.progress}%`,
              background: `linear-gradient(90deg, ${meta.color}, ${meta.color}99)`,
              boxShadow:  `0 0 8px ${meta.color}`,
            }}
          />
        </div>
      )}
    </div>
  )
}

const nodeTypes: NodeTypes = { stage: StageNode }

export default function PipelineVisualizer({ stages, filename }: Props) {
  const baseNodes: Node[] = stages.map((s, i) => ({
    id:       s.id,
    type:     'stage',
    position: { x: i * 260, y: 80 },
    data:     { ...s, ...STAGE_META[s.id] },
  }))

  const baseEdges: Edge[] = stages.slice(0, -1).map((s, i) => {
    const next    = stages[i + 1]
    const isDone  = s.status === 'done'
    const color   = isDone ? '#10b981' : '#1e293b'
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

  const [nodes, setNodes, onNodesChange] = useNodesState(baseNodes)
  const [edges, setEdges, onEdgesChange] = useEdgesState(baseEdges)

  useEffect(() => {
    setNodes(stages.map((s, i) => ({
      id:       s.id,
      type:     'stage',
      position: { x: i * 260, y: 80 },
      data:     { ...s, ...STAGE_META[s.id] },
    })))
    setEdges(stages.slice(0, -1).map((s, i) => {
      const next    = stages[i + 1]
      const isDone  = s.status === 'done'
      const color   = isDone ? '#10b981' : '#1e293b'
      return {
        id:       `e-${s.id}-${next.id}`,
        source:   s.id,
        target:   next.id,
        animated: isDone,
        style:    { stroke: color, strokeWidth: isDone ? 2.5 : 1.5, opacity: isDone ? 0.9 : 0.4 },
        markerEnd: { type: MarkerType.ArrowClosed, color, width: 16, height: 16 },
        type:     'smoothstep',
      }
    }))
  }, [stages])

  const doneCount  = stages.filter(s => s.status === 'done').length
  const activeStage = stages.find(s => s.status === 'active')
  const allDone    = doneCount === stages.length

  return (
    <div className="p-4 h-full flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm font-semibold text-gray-200">Document Ingestion Pipeline</p>
          <p className="text-xs text-gray-500 font-mono truncate">{filename || 'No file uploaded yet'}</p>
        </div>
        {allDone && (
          <span className="text-xs px-3 py-1 rounded-full bg-emerald-900/40 text-emerald-400 border border-emerald-500/30 font-medium">
            ✅ Ingestion complete
          </span>
        )}
        {activeStage && (
          <span className="text-xs px-3 py-1 rounded-full bg-blue-900/40 text-blue-400 border border-blue-500/30 font-medium animate-pulse">
            ⚙️ Processing…
          </span>
        )}
      </div>

      {/* Progress summary */}
      <div className="flex gap-2">
        {stages.map(s => {
          const meta = STAGE_META[s.id] ?? { color: '#64748b', emoji: '⚙️' }
          return (
            <div key={s.id} className="flex-1 h-1.5 rounded-full overflow-hidden bg-gray-800">
              <div className="h-full rounded-full transition-all duration-700"
                style={{
                  width:      s.status === 'done' ? '100%' : s.status === 'active' ? `${s.progress}%` : '0%',
                  background: s.status === 'done' ? '#10b981' : meta.color,
                }} />
            </div>
          )
        })}
      </div>

      <div className="flex-1 rounded-2xl overflow-hidden border border-gray-800" style={{ minHeight: 320 }}>
        <ReactFlow
          nodes={nodes} edges={edges}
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

      {/* Stage pills */}
      <div className="flex gap-1.5 flex-wrap">
        {stages.map(s => {
          const meta = STAGE_META[s.id] ?? { color: '#64748b', emoji: '⚙️' }
          return (
            <span key={s.id} className="text-xs px-2.5 py-1 rounded-full border font-medium flex items-center gap-1 transition-all duration-300"
              style={{
                color:       s.status === 'waiting' ? '#374151' : meta.color,
                borderColor: s.status === 'waiting' ? '#1e293b' : `${meta.color}44`,
                background:  s.status === 'waiting' ? 'transparent' : `${meta.color}12`,
              }}>
              {meta.emoji} {s.label}
              {s.status === 'done' && ' ✓'}
            </span>
          )
        })}
      </div>
    </div>
  )
}
