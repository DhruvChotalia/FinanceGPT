import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Upload, FileText, CheckCircle, AlertCircle, Loader2, Building2, Trash2 } from 'lucide-react'
import { uploadDocument, pollJobStatus, listDocuments, deleteDocument, Document, IngestionStatus } from '../api/client'

interface Props {
  onDocumentSelect:  (docId: string | null) => void
  selectedDocId:     string | null
  onUploadProgress?: (filename: string, msg: string, pct: number) => void
}

export default function DocumentLibrary({ onDocumentSelect, selectedDocId, onUploadProgress }: Props) {
  const [docs, setDocs]           = useState<Document[]>([])
  const [jobs, setJobs]           = useState<IngestionStatus[]>([])
  const [dragging, setDragging]   = useState(false)
  const fileRef                   = useRef<HTMLInputElement>(null)
  const pollRef                   = useRef<ReturnType<typeof setTimeout> | null>(null)
  // Always keep a fresh ref so polling closures never use stale callbacks
  const progressRef               = useRef(onUploadProgress)
  progressRef.current             = onUploadProgress

  useEffect(() => {
    listDocuments().then(all => {
      // Deduplicate: keep the entry with the most chunks per filename
      const byFilename = new Map<string, typeof all[0]>()
      for (const doc of all) {
        const key = doc.filename
        const existing = byFilename.get(key)
        if (!existing || doc.chunk_count > existing.chunk_count) {
          byFilename.set(key, doc)
        }
      }
      setDocs(Array.from(byFilename.values()))
    }).catch(() => {})
  }, [])

  const startPolling = (jobId: string, filename = '') => {
    const tick = async () => {
      const status = await pollJobStatus(jobId).catch(() => null)
      if (!status) return
      setJobs(prev => prev.map(j => j.job_id === jobId ? status : j))
      if (status.status === 'ready') {
        // Fire 100% so the pipeline visualizer animates to completion
        progressRef.current?.(filename, 'Ingestion complete — chunks stored in ChromaDB', 100)
        setDocs(prev => {
          const exists = prev.find(d => d.doc_id === status.doc_id)
          if (exists) return prev
          return [...prev, {
            doc_id:      status.doc_id,
            filename:    status.filename,
            company:     status.company ?? status.filename.replace(/\.[^.]+$/, ''),
            report_type: 'Annual Report',
            fiscal_year: '',
            chunk_count: status.chunk_count ?? 0,
            page_count:  0,
            kpis:        {},
          }]
        })
      } else if (status.status === 'failed') {
        progressRef.current?.(filename, `Failed: ${status.message}`, 0)
      } else {
        progressRef.current?.(filename, status.message, status.progress)
        pollRef.current = setTimeout(tick, 2000)
      }
    }
    pollRef.current = setTimeout(tick, 500)
  }

  const handleFiles = useCallback(async (files: FileList | null) => {
    if (!files) return
    for (const file of Array.from(files)) {
      const job = await uploadDocument(file).catch(e => { alert(e.message); return null })
      if (!job) continue
      setJobs(prev => [...prev, job])
      progressRef.current?.(file.name, 'Queued for processing', 0)
      startPolling(job.job_id, file.name)
    }
  }, [])

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragging(false)
    handleFiles(e.dataTransfer.files)
  }

  return (
    <div className="flex flex-col h-full gap-4 p-4">
      {/* Upload zone */}
      <div
        onDrop={onDrop}
        onDragOver={e => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onClick={() => fileRef.current?.click()}
        className={`border-2 border-dashed rounded-xl p-6 flex flex-col items-center gap-2 cursor-pointer transition-colors
          ${dragging ? 'border-blue-400 bg-blue-950/30' : 'border-gray-700 hover:border-blue-500 hover:bg-gray-800/40'}`}
      >
        <Upload className="w-8 h-8 text-blue-400" />
        <p className="text-sm text-gray-300 font-medium">Drop PDF / DOCX / TXT or click to upload</p>
        <p className="text-xs text-gray-500">PDF, DOCX, TXT, HTM — 10-Ks, earnings releases</p>
        <input ref={fileRef} type="file" multiple accept=".pdf,.docx,.txt,.htm,.html" className="hidden"
          onChange={e => handleFiles(e.target.files)} />
      </div>

      {/* In-progress jobs */}
      {jobs.filter(j => j.status !== 'ready').map(job => (
        <div key={job.job_id} className="bg-gray-800/60 rounded-lg p-3 flex items-center gap-3">
          {job.status === 'failed'
            ? <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
            : <Loader2 className="w-4 h-4 text-blue-400 animate-spin shrink-0" />}
          <div className="flex-1 min-w-0">
            <p className="text-xs text-gray-300 truncate">{job.filename}</p>
            <p className="text-xs text-gray-500">{job.message}</p>
            {job.status === 'processing' && (
              <div className="mt-1 h-1 bg-gray-700 rounded-full overflow-hidden">
                <div className="h-full bg-blue-500 rounded-full transition-all" style={{ width: `${job.progress}%` }} />
              </div>
            )}
          </div>
        </div>
      ))}

      {/* Document list */}
      <div className="flex-1 overflow-y-auto space-y-2">
        <div
          onClick={() => onDocumentSelect(null)}
          className={`flex items-center gap-3 p-3 rounded-lg cursor-pointer transition-colors
            ${selectedDocId === null ? 'bg-blue-600/20 border border-blue-500/40' : 'hover:bg-gray-800/60'}`}
        >
          <FileText className="w-4 h-4 text-gray-400 shrink-0" />
          <span className="text-sm text-gray-300">All Documents</span>
        </div>
        {docs.map(doc => (
          <div
            key={doc.doc_id}
            onClick={() => onDocumentSelect(doc.doc_id)}
            className={`group flex items-start gap-3 p-3 rounded-lg cursor-pointer transition-colors
              ${selectedDocId === doc.doc_id ? 'bg-blue-600/20 border border-blue-500/40' : 'hover:bg-gray-800/60'}`}
          >
            <Building2 className="w-4 h-4 text-blue-400 mt-0.5 shrink-0" />
            <div className="flex-1 min-w-0">
              <p className="text-sm text-gray-200 font-medium truncate">
                {doc.company && doc.company !== 'Unknown' ? doc.company : doc.filename.replace(/\.[^.]+$/, '')}
              </p>
              <p className="text-xs text-gray-500">{doc.report_type} {doc.fiscal_year}</p>
              <p className="text-xs text-gray-600">{doc.chunk_count} chunks</p>
            </div>
            <div className="flex flex-col items-end gap-1">
              <CheckCircle className="w-3.5 h-3.5 text-green-400 shrink-0" />
              <button
                onClick={e => {
                  e.stopPropagation()
                  if (!confirm(`Delete "${doc.filename}"?`)) return
                  deleteDocument(doc.doc_id).then(() => {
                    setDocs(prev => prev.filter(d => d.doc_id !== doc.doc_id))
                    if (selectedDocId === doc.doc_id) onDocumentSelect(null)
                  }).catch(err => alert(err.message))
                }}
                className="opacity-0 group-hover:opacity-100 p-0.5 rounded hover:text-red-400 text-gray-600 transition-all"
                title="Delete document"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          </div>
        ))}
        {docs.length === 0 && jobs.length === 0 && (
          <p className="text-xs text-gray-600 text-center pt-4">No documents yet. Upload one above.</p>
        )}
      </div>
    </div>
  )
}
