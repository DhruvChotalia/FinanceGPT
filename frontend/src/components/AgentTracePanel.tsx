import React, { useState } from 'react'
import { ChevronDown, ChevronRight, Wrench, Eye } from 'lucide-react'
import { TraceStep } from '../api/client'

interface Props {
  trace: TraceStep[]
}

const TOOL_COLORS: Record<string, string> = {
  document_search:            'text-blue-400 bg-blue-950/40 border-blue-700/40',
  calculate_financial_metrics: 'text-green-400 bg-green-950/40 border-green-700/40',
  compare_across_documents:   'text-purple-400 bg-purple-950/40 border-purple-700/40',
  detect_risk_signals:        'text-red-400 bg-red-950/40 border-red-700/40',
  extract_trend:              'text-yellow-400 bg-yellow-950/40 border-yellow-700/40',
}

function StepCard({ step }: { step: TraceStep }) {
  const [open, setOpen] = useState(false)
  const color = TOOL_COLORS[step.tool] ?? 'text-gray-400 bg-gray-800/40 border-gray-700/40'

  return (
    <div className={`rounded-lg border p-3 ${color}`}>
      <button onClick={() => setOpen(o => !o)} className="w-full flex items-center gap-2 text-left">
        <span className="text-xs font-mono font-bold">Step {step.step}</span>
        <Wrench className="w-3 h-3 shrink-0" />
        <span className="text-xs font-medium flex-1 truncate">{step.tool}</span>
        {open ? <ChevronDown className="w-3.5 h-3.5 shrink-0" /> : <ChevronRight className="w-3.5 h-3.5 shrink-0" />}
      </button>

      {open && (
        <div className="mt-2 space-y-2">
          <div>
            <p className="text-xs text-gray-500 mb-1">Input</p>
            <pre className="text-xs bg-black/30 rounded p-2 overflow-x-auto whitespace-pre-wrap break-words">
              {JSON.stringify(step.input, null, 2)}
            </pre>
          </div>
          <div>
            <p className="text-xs text-gray-500 mb-1 flex items-center gap-1"><Eye className="w-3 h-3" />Observation</p>
            <pre className="text-xs bg-black/30 rounded p-2 overflow-x-auto whitespace-pre-wrap break-words max-h-40">
              {step.observation}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}

export default function AgentTracePanel({ trace }: Props) {
  if (trace.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-full gap-3 text-center p-6">
        <Wrench className="w-8 h-8 text-gray-700" />
        <p className="text-sm text-gray-600">Agent trace will appear here as the ReAct loop runs.</p>
        <p className="text-xs text-gray-700">Each tool call (search, calculator, compare, risk, trend) is shown step by step.</p>
      </div>
    )
  }

  return (
    <div className="p-4 space-y-3 overflow-y-auto h-full">
      <p className="text-xs text-gray-500 font-medium uppercase tracking-wider">{trace.length} ReAct step{trace.length > 1 ? 's' : ''}</p>
      {trace.map((step, i) => <StepCard key={i} step={step} />)}
    </div>
  )
}
