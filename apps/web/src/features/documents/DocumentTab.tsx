"use client"

import React, { useEffect, useState, useMemo, useRef } from "react"
import { FileText, Plus, Loader2, AlertTriangle, Layers, Trash2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import ErrorState from "@/components/common/ErrorState"
import { Badge } from "@/components/ui/badge"
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog"
import { cn } from "@/lib/utils"
import {
  useMatterDocuments,
  useUploadMatterDocument,
  useDeleteDocument,
  useDocumentSchemas,
  useFilteredMatterDocuments,
} from "./hooks"
import type { MatterDocument } from "@/lib/api/types"
import { DocumentChunkViewer } from "./DocumentChunkViewer"

interface DocumentTabProps {
  matterId: string
}

const FILE_TYPE_ICON: Record<string, string> = {
  pdf: "text-red-500 bg-red-50",
  docx: "text-blue-500 bg-blue-50",
  txt: "text-slate-500 bg-slate-50",
}

const STATUS_BADGE: Record<string, "active" | "processing" | "error" | "closed"> = {
  ready: "active",
  processing: "processing",
  error: "error",
  cancelled: "closed",
}

const INGESTION_LABELS: Record<string, string> = {
  extract_queued: "Ready · details pending",
  extracting: "Ready · extracting details",
  ready_with_warnings: "Ready with warnings",
  retrying: "Retrying",
}

export default function DocumentTab({ matterId }: DocumentTabProps) {
  const {
    data: documents,
    isLoading: docsLoading,
    isError: docsError,
    refetch: refetchDocuments,
  } = useMatterDocuments(matterId)
  const uploadDoc = useUploadMatterDocument(matterId)
  const deleteDoc = useDeleteDocument(matterId)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const [selectedDocId, setSelectedDocId] = useState<string | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<MatterDocument | null>(null)
  const { data: schemas } = useDocumentSchemas()
  const [typeFilter, setTypeFilter] = useState("")
  const [partyInput, setPartyInput] = useState("")
  const [partyFilter, setPartyFilter] = useState("")
  useEffect(() => {
    const timer = setTimeout(() => setPartyFilter(partyInput.trim()), 300)
    return () => clearTimeout(timer)
  }, [partyInput])
  const filters = useMemo(() => ({ type: typeFilter, party: partyFilter }), [typeFilter, partyFilter])
  const filtering = Boolean(typeFilter || partyFilter)
  const { data: filtered, isFetching: filterLoading } = useFilteredMatterDocuments(matterId, filters)
  const visibleDocuments = useMemo(() => {
    if (!documents || !filtering) return documents ?? []
    const ids = new Set((filtered ?? []).map((doc) => doc.id))
    return documents.filter((doc) => ids.has(doc.id))
  }, [documents, filtered, filtering])
  const presentTypes = useMemo(
    () => Array.from(new Set((documents ?? []).map((doc) => doc.document_type).filter(Boolean))) as string[],
    [documents],
  )
  const typeLabel = (key: string) => schemas?.find((schema) => schema.key === key)?.label ?? key.replace(/_/g, " ")

  // Auto-select first document when loaded
  const activeDocId = selectedDocId ?? documents?.[0]?.id ?? null
  const activeDoc = documents?.find((d) => d.id === activeDocId) ?? null

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    uploadDoc.mutate({ file })
    e.target.value = "" // reset input
  }

  const confirmDelete = () => {
    if (!deleteTarget) return
    deleteDoc.mutate(deleteTarget.id, {
      onSuccess: () => {
        if (selectedDocId === deleteTarget.id) setSelectedDocId(null)
        setDeleteTarget(null)
      },
    })
  }

  if (docsLoading) {
    return (
      <div className="flex items-center justify-center h-[calc(100vh-280px)]">
        <Loader2 className="h-6 w-6 animate-spin text-muted" />
        <span className="ml-2 text-sm text-muted">Loading documents...</span>
      </div>
    )
  }

  if (docsError) {
    return <ErrorState onRetry={() => refetchDocuments()} />
  }

  if (!documents || documents.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-[calc(100vh-280px)] gap-4">
        <div className="h-16 w-16 rounded-2xl bg-slate-100 flex items-center justify-center">
          <Layers className="h-8 w-8 text-slate-400" />
        </div>
        <div className="text-center">
          <p className="font-medium text-foreground">No documents yet</p>
          <p className="text-sm text-muted mt-1">Upload a document to get started.</p>
        </div>
        <div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={handleFileUpload}
          />
          <Button onClick={() => fileInputRef.current?.click()} disabled={uploadDoc.isPending}>
            {uploadDoc.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
            Upload Document
          </Button>
        </div>
      </div>
    )
  }

  return (
    <div className="flex flex-col md:flex-row gap-0 h-auto md:h-[calc(100vh-280px)] bg-white rounded-xl border border-border shadow-elevated overflow-hidden">
      {/* Left sidebar — document list */}
      <div className="w-full md:w-64 shrink-0 border-b md:border-b-0 md:border-r border-border bg-surface flex flex-col overflow-hidden max-h-[200px] md:max-h-none">
        <div className="px-4 py-3 border-b border-border flex items-center justify-between">
          <p className="text-xs font-semibold text-muted uppercase tracking-wider">Documents ({documents.length})</p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={handleFileUpload}
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={uploadDoc.isPending}
            className="h-6 w-6 inline-flex items-center justify-center rounded-md text-muted hover:text-foreground hover:bg-white transition-colors cursor-pointer"
            title="Add document"
          >
            {uploadDoc.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
          </button>
        </div>

        {documents.length > 1 && (
          <div className="px-3 py-2 border-b border-border space-y-1.5" role="search" aria-label="Filter documents">
            <select
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
              className="h-7 w-full rounded-md border border-input bg-white px-2 text-xs text-foreground"
              aria-label="Filter by document type"
            >
              <option value="">All types</option>
              {presentTypes.map((type) => (
                <option key={type} value={type}>
                  {typeLabel(type)}
                </option>
              ))}
            </select>
            <input
              value={partyInput}
              onChange={(e) => setPartyInput(e.target.value)}
              placeholder="Filter by party name"
              className="h-7 w-full rounded-md border border-input bg-white px-2 text-xs text-foreground placeholder:text-muted-foreground"
              aria-label="Filter by party name"
            />
            {filtering && (
              <p className="text-[10px] text-muted" role="status">
                {filterLoading ? "Filtering…" : `${visibleDocuments.length} of ${documents.length} shown`}
                {" · "}
                <button
                  type="button"
                  className="underline cursor-pointer"
                  onClick={() => {
                    setTypeFilter("")
                    setPartyInput("")
                  }}
                >
                  Clear
                </button>
              </p>
            )}
          </div>
        )}

        <div className="flex-1 overflow-y-auto py-1">
          {visibleDocuments.map((doc) => (
            <div
              key={doc.id}
              className={cn(
                "w-full flex items-start gap-3 px-4 py-3 text-left transition-colors hover:bg-white group cursor-pointer",
                activeDocId === doc.id ? "bg-white border-l-2 border-l-accent" : "border-l-2 border-l-transparent",
              )}
              onClick={() => setSelectedDocId(doc.id)}
            >
              <div
                className={cn(
                  "h-8 w-8 rounded-lg flex items-center justify-center shrink-0 mt-0.5",
                  FILE_TYPE_ICON[doc.file_type] || "text-slate-500 bg-slate-50",
                )}
              >
                <FileText className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <p
                  className={cn(
                    "text-sm truncate",
                    activeDocId === doc.id ? "font-medium text-foreground" : "text-muted",
                  )}
                >
                  {doc.name}
                </p>
                <div className="flex items-center gap-1.5 mt-1 flex-wrap">
                  <Badge variant={STATUS_BADGE[doc.status] || "closed"} className="text-[10px] px-1.5 py-0">
                    {INGESTION_LABELS[doc.ingestion_status ?? ""] ??
                      (doc.status === "ready" ? "Ready" : doc.status === "processing" ? "Processing" : doc.status)}
                  </Badge>
                  {doc.document_type && doc.document_type !== "unknown" && (
                    <span className="text-[10px] px-1.5 py-0 rounded bg-surface text-foreground border border-border">
                      {typeLabel(doc.document_type)}
                    </span>
                  )}
                  {doc.document_date && (
                    <span className="text-[10px] text-muted">
                      {new Date(`${doc.document_date}T00:00:00`).toLocaleDateString("en-IN", {
                        day: "numeric",
                        month: "short",
                        year: "numeric",
                      })}
                    </span>
                  )}
                  {doc.jurisdiction && doc.jurisdiction !== "unknown" && (
                    <span className="text-[10px] px-1.5 py-0 rounded bg-emerald-50 text-emerald-700 border border-emerald-100">
                      {doc.jurisdiction}
                    </span>
                  )}
                  {doc.chunk_count > 0 && <span className="text-[10px] text-muted">{doc.chunk_count} chunks</span>}
                </div>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  setDeleteTarget(doc)
                }}
                disabled={deleteDoc.isPending}
                className="h-6 w-6 shrink-0 mt-0.5 inline-flex items-center justify-center rounded-md text-muted opacity-0 group-hover:opacity-100 hover:text-red-600 hover:bg-red-50 transition-all cursor-pointer"
                title="Delete document"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Main area — chunk viewer for selected document */}
      {activeDoc ? (
        <DocumentChunkViewer matterId={matterId} document={activeDoc} />
      ) : (
        <div className="flex-1 flex items-center justify-center text-muted text-sm">Select a document to view</div>
      )}

      {/* Delete confirmation dialog */}
      <Dialog open={!!deleteTarget} onOpenChange={(open) => !open && setDeleteTarget(null)}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <div className="mx-auto mb-3 h-12 w-12 rounded-full bg-red-50 flex items-center justify-center">
              <AlertTriangle className="h-6 w-6 text-red-500" />
            </div>
            <DialogTitle className="text-center">Delete Document</DialogTitle>
            <DialogDescription className="text-center">
              Are you sure you want to delete <span className="font-medium text-foreground">{deleteTarget?.name}</span>?
              This will permanently remove the document and all its chunks.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter className="sm:justify-center gap-2">
            <Button variant="outline" onClick={() => setDeleteTarget(null)} disabled={deleteDoc.isPending}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={confirmDelete} disabled={deleteDoc.isPending}>
              {deleteDoc.isPending ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin mr-1.5" />
                  Deleting...
                </>
              ) : (
                <>
                  <Trash2 className="h-4 w-4 mr-1.5" />
                  Delete
                </>
              )}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}

// ============================================
// Chunk viewer for a single document
// ============================================
