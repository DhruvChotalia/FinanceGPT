import React, { useState, useEffect } from 'react'
import PipelineVisualizer, { PipelineStage } from './PipelineVisualizer'
import RetrievalDiagram from './RetrievalDiagram'
import ArchitectureDiagram from './ArchitectureDiagram'

type SubTab = 'architecture' | 'pipeline' | 'retrieval'

interface RetrievalState {
  query:        string
  hydeQuery?:   string
  bm25Count?:   number
  denseCount?:  number
  mergedCount?: number
  finalCount?:  number
  latencyMs?:   number
  isRunning:    boolean
}

interface Props {
  pipelineStages:  PipelineStage[]
  pipelineFile:    string
  retrieval:       RetrievalState
  activeSystems:   number[]
}

const SUBTABS: { id: SubTab; label: string; desc: string }[] = [
  { id: 'architecture', label: '🏗️ Architecture',  desc: 'Live 7-system diagram' },
  { id: 'pipeline',     label: '📄 Ingestion',      desc: 'Document processing stages' },
  { id: 'retrieval',    label: '🔍 Retrieval',      desc: 'Hybrid search flow' },
]

export default function SystemPanel({ pipelineStages, pipelineFile, retrieval, activeSystems }: Props) {
  const [subTab, setSubTab] = useState<SubTab>('architecture')

  // ReactFlow can't measure a hidden container — fire a resize event whenever
  // the tab becomes visible so it recalculates node positions immediately
  useEffect(() => {
    const t = setTimeout(() => window.dispatchEvent(new Event('resize')), 50)
    return () => clearTimeout(t)
  }, [subTab])

  return (
    <div className="flex flex-col h-full">
      {/* Sub-tab bar */}
      <div className="flex gap-1 p-3 border-b border-gray-800">
        {SUBTABS.map(t => (
          <button
            key={t.id}
            onClick={() => setSubTab(t.id)}
            className={`flex-1 text-xs px-2 py-1.5 rounded-lg transition-colors font-medium ${
              subTab === t.id
                ? 'bg-blue-600/20 text-blue-400 border border-blue-500/40'
                : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Panel content — always mounted, opacity toggle preserves ReactFlow dimensions */}
      <div className="flex-1 relative overflow-hidden">
        <div className={`absolute inset-0 overflow-y-auto ${subTab === 'architecture' ? '' : 'opacity-0 pointer-events-none'}`}>
          <ArchitectureDiagram activeSystems={activeSystems} />
        </div>
        <div className={`absolute inset-0 overflow-y-auto ${subTab === 'pipeline' ? '' : 'opacity-0 pointer-events-none'}`}>
          {pipelineStages.length > 0
            ? <PipelineVisualizer stages={pipelineStages} filename={pipelineFile} />
            : <div className="flex flex-col items-center justify-center h-full gap-3 p-6 text-center">
                <span className="text-3xl">📄</span>
                <p className="text-sm text-gray-500">Upload a document to see the ingestion pipeline animate in real-time.</p>
                <p className="text-xs text-gray-700">Parse → Chunk → Embed → ChromaDB → KPI extraction</p>
              </div>
          }
        </div>
        <div className={`absolute inset-0 overflow-y-auto ${subTab === 'retrieval' ? '' : 'opacity-0 pointer-events-none'}`}>
          {retrieval.query
            ? <RetrievalDiagram {...retrieval} />
            : <div className="flex flex-col items-center justify-center h-full gap-3 p-6 text-center">
                <span className="text-3xl">🔍</span>
                <p className="text-sm text-gray-500">Ask a question in Chat to see the hybrid retrieval flow animate step-by-step.</p>
                <p className="text-xs text-gray-700">HyDE → BM25 + Dense → RRF → Cross-encoder reranker</p>
              </div>
          }
        </div>
      </div>
    </div>
  )
}
