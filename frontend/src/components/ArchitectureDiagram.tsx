import React, { useEffect, useState, useCallback } from 'react'
import {
  ReactFlow, Background, MiniMap,
  Node, Edge, NodeTypes,
  MarkerType, BackgroundVariant, Handle, Position,
  ReactFlowInstance,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'

interface Props {
  activeSystems?: number[]
}

const SYSTEM_DATA = [
  {
    id: '1', num: 1, label: 'Document Pipeline', emoji: '📄',
    color: '#6366f1', bg: '#1e1b4b',
    tech: ['PyMuPDF', 'pdfplumber', 'parent-child chunking'],
    desc: 'Parse → Chunk → Embed',
  },
  {
    id: '2', num: 2, label: 'Hybrid Retrieval', emoji: '🔍',
    color: '#3b82f6', bg: '#1e3a5f',
    tech: ['BM25', 'dense vectors', 'RRF', 'cross-encoder'],
    desc: 'BM25 + Semantic → RRF → Rerank',
  },
  {
    id: '3', num: 3, label: 'ReAct Agent', emoji: '🤖',
    color: '#8b5cf6', bg: '#2e1065',
    tech: ['Claude tool_use', '5 tools', 'MAX_STEPS=8'],
    desc: 'Think → Act → Observe → Loop',
  },
  {
    id: '4', num: 4, label: 'RAGAS Evaluation', emoji: '📊',
    color: '#10b981', bg: '#064e3b',
    tech: ['faithfulness', 'relevancy', 'precision', 'recall'],
    desc: 'Auto-eval every response',
  },
  {
    id: '5', num: 5, label: 'Observability', emoji: '🔭',
    color: '#f59e0b', bg: '#451a03',
    tech: ['Langfuse traces', 'Redis cache', 'MLflow runs'],
    desc: 'Trace every LLM call',
  },
  {
    id: '6', num: 6, label: 'React Frontend', emoji: '🖥️',
    color: '#ec4899', bg: '#500724',
    tech: ['React 18', 'TypeScript', 'ReactFlow', 'SSE streaming'],
    desc: 'Real-time streaming UI',
  },
  {
    id: '7', num: 7, label: 'Infrastructure', emoji: '⚙️',
    color: '#64748b', bg: '#1e293b',
    tech: ['Docker Compose', 'Railway', 'Netlify', 'GitHub Actions'],
    desc: 'Production deployment',
  },
]

function SystemNode({ data }: { data: any }) {
  const isActive = data.active

  return (
    <div
      className="relative rounded-2xl border-2 transition-all duration-500"
      style={{
        background:   isActive ? data.bg : '#0f172a',
        borderColor:  isActive ? data.color : '#1e293b',
        boxShadow:    isActive ? `0 0 32px ${data.color}55, 0 0 8px ${data.color}33` : 'none',
        minWidth:     200,
        padding:      '14px 16px',
      }}
    >
      <Handle type="target" position={Position.Left}  style={{ background: data.color, border: 'none', width: 8, height: 8 }} />
      <Handle type="source" position={Position.Right} style={{ background: data.color, border: 'none', width: 8, height: 8 }} />

      {/* Active pulse ring */}
      {isActive && (
        <div className="absolute inset-0 rounded-2xl animate-ping opacity-20"
          style={{ border: `2px solid ${data.color}` }} />
      )}

      {/* Header */}
      <div className="flex items-center gap-2 mb-2">
        <div className="w-7 h-7 rounded-lg flex items-center justify-center text-sm font-bold"
          style={{ background: `${data.color}33`, border: `1px solid ${data.color}66` }}>
          {data.num}
        </div>
        <span className="text-sm font-bold text-white">{data.emoji} {data.label}</span>
        {isActive && (
          <span className="ml-auto w-2.5 h-2.5 rounded-full animate-pulse"
            style={{ background: data.color }} />
        )}
      </div>

      {/* Description */}
      <p className="text-xs mb-2" style={{ color: `${data.color}cc` }}>{data.desc}</p>

      {/* Tech badges */}
      <div className="flex flex-wrap gap-1">
        {data.tech.map((t: string) => (
          <span key={t} className="text-xs px-1.5 py-0.5 rounded-md font-mono"
            style={{ background: `${data.color}18`, color: `${data.color}cc`, border: `1px solid ${data.color}33` }}>
            {t}
          </span>
        ))}
      </div>
    </div>
  )
}

const nodeTypes: NodeTypes = { system: SystemNode }

const BASE_NODES: Node[] = [
  { id: '1', type: 'system', position: { x: 0,   y: 0   }, data: { ...SYSTEM_DATA[0] } },
  { id: '2', type: 'system', position: { x: 0,   y: 180 }, data: { ...SYSTEM_DATA[1] } },
  { id: '3', type: 'system', position: { x: 0,   y: 360 }, data: { ...SYSTEM_DATA[2] } },
  { id: '4', type: 'system', position: { x: 500, y: 0   }, data: { ...SYSTEM_DATA[3] } },
  { id: '5', type: 'system', position: { x: 500, y: 180 }, data: { ...SYSTEM_DATA[4] } },
  { id: '6', type: 'system', position: { x: 500, y: 360 }, data: { ...SYSTEM_DATA[5] } },
  { id: '7', type: 'system', position: { x: 230, y: 480 }, data: { ...SYSTEM_DATA[6] } },
]

function makeEdge(id: string, source: string, target: string, color: string, animated = false): Edge {
  return {
    id, source, target, animated,
    style: { stroke: color, strokeWidth: animated ? 2 : 1.5, opacity: animated ? 0.9 : 0.5 },
    markerEnd: { type: MarkerType.ArrowClosed, color, width: 16, height: 16 },
    type: 'smoothstep',
  }
}

const BASE_EDGES: Edge[] = [
  makeEdge('e1-2', '1', '2', '#6366f1', true),
  makeEdge('e2-3', '2', '3', '#3b82f6', true),
  makeEdge('e3-5', '3', '5', '#8b5cf6', true),
  makeEdge('e3-4', '3', '4', '#10b981', false),
  makeEdge('e3-6', '3', '6', '#ec4899', false),
  makeEdge('e2-6', '2', '6', '#3b82f6', false),
  makeEdge('e4-6', '4', '6', '#10b981', false),
  makeEdge('e5-6', '5', '6', '#f59e0b', false),
  makeEdge('e1-5', '1', '5', '#f59e0b', false),
  makeEdge('e7-1', '7', '1', '#64748b', false),
  makeEdge('e7-2', '7', '2', '#64748b', false),
  makeEdge('e7-3', '7', '3', '#64748b', false),
]

export default function ArchitectureDiagram({ activeSystems = [] }: Props) {
  const [pulse, setPulse] = useState(0)

  useEffect(() => {
    if (activeSystems.length > 0) return
    const t = setInterval(() => setPulse(p => (p + 1) % SYSTEM_DATA.length), 1400)
    return () => clearInterval(t)
  }, [activeSystems])

  const liveNodes = BASE_NODES.map((n, i) => ({
    ...n,
    data: {
      ...n.data,
      active: activeSystems.length > 0
        ? activeSystems.includes(Number(n.id))
        : i === pulse,
    },
  }))

  const liveEdges = BASE_EDGES.map(e => {
    const srcActive = activeSystems.includes(Number(e.source)) || (activeSystems.length === 0 && Number(e.source) === pulse + 1)
    return {
      ...e,
      animated: srcActive || (e.animated as boolean),
      style: {
        ...e.style,
        opacity: srcActive ? 1 : 0.35,
        strokeWidth: srcActive ? 2.5 : 1.5,
      },
    }
  })

  return (
    <div className="p-4 h-full flex flex-col gap-3">
      <div>
        <p className="text-sm font-semibold text-gray-200">System Architecture</p>
        <p className="text-xs text-gray-500">7 production sub-systems · live data flow animation</p>
      </div>

      <div className="flex-1 rounded-2xl overflow-hidden border border-gray-800 relative" style={{ minHeight: 520 }}>
        <div className="absolute top-2 right-2 z-10 text-xs text-gray-700 bg-gray-950/80 px-2 py-1 rounded-lg border border-gray-800 pointer-events-none select-none">
          scroll to zoom · drag to pan
        </div>
        <ReactFlow
          nodes={liveNodes}
          edges={liveEdges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.15 }}
          proOptions={{ hideAttribution: true }}
          onInit={(instance: ReactFlowInstance) => {
            setTimeout(() => instance.fitView({ padding: 0.15 }), 100)
          }}
        >
          <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#1e293b" />
          <MiniMap
            nodeColor={n => SYSTEM_DATA.find(s => s.id === n.id)?.color ?? '#374151'}
            className="!bg-gray-900 !border-gray-700"
            maskColor="rgba(0,0,0,0.6)"
          />
        </ReactFlow>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap gap-1.5">
        {SYSTEM_DATA.map(s => (
          <span key={s.id}
            className="text-xs px-2.5 py-1 rounded-full font-medium flex items-center gap-1 border transition-all duration-300"
            style={{
              color: s.color,
              borderColor: `${s.color}44`,
              background: `${s.color}12`,
            }}>
            {s.emoji} {s.label}
          </span>
        ))}
      </div>
    </div>
  )
}
