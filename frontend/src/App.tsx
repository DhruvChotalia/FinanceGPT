import React, { useState, useCallback } from 'react'
import { BookOpen, MessageSquare, GitBranch, BarChart2, BrainCircuit, Layers } from 'lucide-react'
import DocumentLibrary from './components/DocumentLibrary'
import ChatPanel from './components/ChatPanel'
import AgentTracePanel from './components/AgentTracePanel'
import RAGASDashboard from './components/RAGASDashboard'
import SystemPanel from './components/SystemPanel'
import { TraceStep } from './api/client'
import { PipelineStage } from './components/PipelineVisualizer'

type Tab = 'library' | 'chat' | 'trace' | 'eval' | 'system'

const TABS: { id: Tab; label: string; icon: React.ElementType }[] = [
  { id: 'chat',    label: 'Chat',         icon: MessageSquare },
  { id: 'system',  label: 'Under the Hood', icon: Layers },
  { id: 'trace',   label: 'Agent Trace',  icon: GitBranch },
  { id: 'eval',    label: 'Evaluation',   icon: BarChart2 },
]

const INITIAL_STAGES: PipelineStage[] = [
  { id: 'parse',  label: 'Parse',    detail: '', status: 'waiting', progress: 0 },
  { id: 'chunk',  label: 'Chunk',    detail: '', status: 'waiting', progress: 0 },
  { id: 'embed',  label: 'Embed',    detail: '', status: 'waiting', progress: 0 },
  { id: 'store',  label: 'ChromaDB', detail: '', status: 'waiting', progress: 0 },
  { id: 'kpi',    label: 'KPI Ext.', detail: '', status: 'waiting', progress: 0 },
]

function progressToStages(msg: string, pct: number): PipelineStage[] {
  const stages = INITIAL_STAGES.map(s => ({ ...s }))
  const mark = (idx: number, detail: string, done = false) => {
    for (let i = 0; i < idx; i++) stages[i].status = 'done'
    stages[idx].status = done ? 'done' : 'active'
    stages[idx].detail = detail
    stages[idx].progress = done ? 100 : (pct % 20) * 5
  }
  if (pct >= 100)     { stages.forEach(s => { s.status = 'done'; s.progress = 100 }) }
  else if (pct >= 76) mark(4, msg)
  else if (pct >= 56) mark(3, msg)
  else if (pct >= 41) mark(2, msg)
  else if (pct >= 21) mark(1, msg)
  else                mark(0, msg)
  return stages
}

export default function App() {
  const [activeTab, setActiveTab]         = useState<Tab>('chat')
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null)
  const [trace, setTrace]                 = useState<TraceStep[]>([])
  const [sidebarOpen, setSidebarOpen]     = useState(true)
  const [pipelineStages, setPipelineStages] = useState<PipelineStage[]>([])
  const [pipelineFile, setPipelineFile]   = useState('')
  const [activeSystems, setActiveSystems] = useState<number[]>([])
  const [retrievalState, setRetrievalState] = useState({
    query: '', hydeQuery: undefined as string | undefined,
    bm25Count: undefined as number | undefined,
    denseCount: undefined as number | undefined,
    mergedCount: undefined as number | undefined,
    finalCount: undefined as number | undefined,
    latencyMs: undefined as number | undefined,
    isRunning: false,
  })

  const handleUploadProgress = useCallback((filename: string, msg: string, pct: number) => {
    setPipelineFile(filename)
    setPipelineStages(progressToStages(msg, pct))
    setActiveSystems([1])
    if (pct === 100) {
      setActiveSystems([])
      setActiveTab('system')
    } else if (activeTab !== 'system') {
      setActiveTab('system')
    }
  }, [activeTab])

  const handleQueryStart = useCallback((query: string) => {
    setRetrievalState({ query, hydeQuery: undefined, bm25Count: undefined, denseCount: undefined, mergedCount: undefined, finalCount: undefined, latencyMs: undefined, isRunning: true })
    setActiveSystems([2, 3])
  }, [])

  const handleQueryDone = useCallback((latencyMs: number, chunks: number) => {
    setRetrievalState(prev => ({ ...prev, isRunning: false, finalCount: chunks, latencyMs }))
    setActiveSystems([3, 4, 5])
    setTimeout(() => setActiveSystems([]), 3000)
  }, [])

  const handleTraceUpdate = useCallback((steps: TraceStep[]) => {
    setTrace(prev => [...prev, ...steps])
  }, [])

  return (
    <div className="flex h-screen overflow-hidden bg-gray-950">
      {/* Sidebar */}
      <aside className={`${sidebarOpen ? 'w-64' : 'w-0'} shrink-0 transition-all duration-200 overflow-hidden border-r border-gray-800 flex flex-col`}>
        <div className="p-4 border-b border-gray-800">
          <div className="flex items-center gap-2">
            <BrainCircuit className="w-5 h-5 text-blue-400" />
            <span className="font-semibold text-gray-100 text-sm">FinanceGPT</span>
          </div>
          <p className="text-xs text-gray-600 mt-0.5">Agentic RAG Platform</p>
        </div>
        <DocumentLibrary
          onDocumentSelect={setSelectedDocId}
          selectedDocId={selectedDocId}
          onUploadProgress={handleUploadProgress}
        />
      </aside>

      {/* Main */}
      <main className="flex-1 flex flex-col min-w-0">
        {/* Top bar */}
        <header className="flex items-center gap-1 px-4 py-2 border-b border-gray-800 bg-gray-950">
          <button onClick={() => setSidebarOpen(o => !o)}
            className="p-1.5 rounded-lg hover:bg-gray-800 text-gray-400 mr-2 transition-colors">
            <BookOpen className="w-4 h-4" />
          </button>
          {TABS.map(tab => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors
                ${activeTab === tab.id
                  ? 'bg-blue-600/20 text-blue-400 border border-blue-500/30'
                  : 'text-gray-500 hover:text-gray-300 hover:bg-gray-800'}`}
            >
              <tab.icon className="w-3.5 h-3.5" />
              {tab.label}
              {tab.id === 'trace' && trace.length > 0 && (
                <span className="ml-0.5 px-1.5 py-0.5 rounded-full bg-blue-600 text-white text-xs font-bold">
                  {trace.length}
                </span>
              )}
            </button>
          ))}
          {selectedDocId && (
            <span className="ml-auto text-xs text-blue-400 bg-blue-950/40 px-2 py-1 rounded border border-blue-700/30">
              Filtered by doc
            </span>
          )}
        </header>

        {/* Panel — always mounted, hidden with CSS to preserve state across tab switches */}
        <div className="flex-1 overflow-hidden relative">
          <div className={`absolute inset-0 ${activeTab === 'chat' ? 'flex flex-col' : 'hidden'}`}>
            <ChatPanel
              docId={selectedDocId}
              onTraceUpdate={handleTraceUpdate}
              onQueryStart={handleQueryStart}
              onQueryDone={handleQueryDone}
            />
          </div>
          <div className={`absolute inset-0 flex flex-col ${activeTab === 'system' ? '' : 'opacity-0 pointer-events-none'}`}>
            <SystemPanel
              pipelineStages={pipelineStages}
              pipelineFile={pipelineFile}
              retrieval={retrievalState}
              activeSystems={activeSystems}
            />
          </div>
          <div className={`absolute inset-0 ${activeTab === 'trace' ? 'flex flex-col' : 'hidden'}`}>
            <AgentTracePanel trace={trace} />
          </div>
          <div className={`absolute inset-0 ${activeTab === 'eval' ? 'flex flex-col' : 'hidden'}`}>
            <RAGASDashboard />
          </div>
        </div>
      </main>
    </div>
  )
}
