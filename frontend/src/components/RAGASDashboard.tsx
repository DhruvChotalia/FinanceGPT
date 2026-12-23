import React, { useEffect, useState } from 'react'
import { BarChart2, Zap, Target, TrendingUp, RefreshCw } from 'lucide-react'
import { getCacheStats, getExperimentSummary, CacheStats, ExperimentSummary } from '../api/client'

function ScoreBar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div>
      <div className="flex justify-between text-xs mb-1">
        <span className="text-gray-400">{label}</span>
        <span className="font-mono text-gray-200">{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="h-2 bg-gray-800 rounded-full overflow-hidden">
        <div className={`h-full rounded-full transition-all duration-500 ${color}`} style={{ width: `${value * 100}%` }} />
      </div>
    </div>
  )
}

function StatTile({ label, value, icon: Icon, color }: { label: string; value: string; icon: React.ElementType; color: string }) {
  return (
    <div className="bg-gray-800/60 rounded-xl p-4 flex items-center gap-3">
      <div className={`p-2 rounded-lg ${color}`}><Icon className="w-4 h-4" /></div>
      <div>
        <p className="text-xs text-gray-500">{label}</p>
        <p className="text-lg font-semibold text-gray-100">{value}</p>
      </div>
    </div>
  )
}

export default function RAGASDashboard() {
  const [cache, setCache]       = useState<CacheStats | null>(null)
  const [exp, setExp]           = useState<ExperimentSummary | null>(null)
  const [loading, setLoading]   = useState(false)

  const refresh = async () => {
    setLoading(true)
    const [c, e] = await Promise.all([
      getCacheStats().catch(() => null),
      getExperimentSummary().catch(() => null),
    ])
    setCache(c)
    setExp(e)
    setLoading(false)
  }

  useEffect(() => { refresh() }, [])

  const avg = exp?.avg ?? {}

  return (
    <div className="p-4 space-y-5 overflow-y-auto h-full">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-gray-300">Evaluation Dashboard</h3>
        <button onClick={refresh} className={`p-1.5 rounded-lg hover:bg-gray-700 text-gray-400 transition-colors ${loading ? 'animate-spin' : ''}`}>
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Cache stats */}
      {cache && (
        <>
          <p className="text-xs text-gray-500 uppercase tracking-wider font-medium">Semantic Cache</p>
          <div className="grid grid-cols-2 gap-2">
            <StatTile label="Total Queries"  value={String(cache.total_queries)}  icon={BarChart2}   color="bg-blue-950 text-blue-400" />
            <StatTile label="Cache Hit Rate"  value={`${(cache.hit_rate_pct ?? 0).toFixed(0)}%`} icon={Zap}       color="bg-green-950 text-green-400" />
            <StatTile label="Cache Hits"      value={String(cache.cache_hits)}    icon={Target}      color="bg-purple-950 text-purple-400" />
            <StatTile label="Cost Saved"      value={`$${(cache.estimated_cost_saved_usd ?? 0).toFixed(4)}`} icon={TrendingUp} color="bg-yellow-950 text-yellow-400" />
          </div>
        </>
      )}

      {/* RAGAS metrics */}
      {exp && exp.runs > 0 && (
        <>
          <p className="text-xs text-gray-500 uppercase tracking-wider font-medium mt-2">
            RAGAS Metrics · {exp.runs} run{exp.runs > 1 ? 's' : ''}
          </p>
          <div className="bg-gray-800/40 rounded-xl p-4 space-y-3">
            <ScoreBar label="Faithfulness"      value={avg.faithfulness ?? 0}      color="bg-blue-500" />
            <ScoreBar label="Answer Relevancy"  value={avg.answer_relevancy ?? 0}  color="bg-green-500" />
            <ScoreBar label="Context Precision" value={avg.context_precision ?? 0} color="bg-purple-500" />
            <ScoreBar label="Context Recall"    value={avg.context_recall ?? 0}    color="bg-yellow-500" />
          </div>
          <div className="bg-gray-800/40 rounded-xl p-4 grid grid-cols-2 gap-3 text-xs">
            <div>
              <p className="text-gray-500 mb-0.5">Avg Latency</p>
              <p className="text-gray-200 font-mono">{avg.latency_ms?.toFixed(0) ?? '—'}ms</p>
            </div>
            <div>
              <p className="text-gray-500 mb-0.5">MLflow Runs</p>
              <p className="text-gray-200 font-mono">{exp.runs}</p>
            </div>
          </div>
        </>
      )}

      {!cache && !exp && !loading && (
        <p className="text-xs text-gray-600 text-center pt-8">No data yet. Run some queries to populate metrics.</p>
      )}
    </div>
  )
}
