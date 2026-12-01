"use client"

import { useEffect, useState, useMemo } from "react"
import { FileText, Loader2, Layers, ChevronRight, Download } from "lucide-react"
import { Button } from "@/components/ui/button"
import ErrorState from "@/components/common/ErrorState"
import { cn } from "@/lib/utils"
import { ChunkCard, groupChunksByPage, uniqueSections } from "./ChunkCard"
import DocumentDetails from "./DocumentDetails"
import { useMatterChunks, useRetryMatterDocument } from "./hooks"
import { documentDownloadUrl, documentPreviewUrl } from "./api"
import type { MatterDocument, SourceSpan } from "@/lib/api/types"

export interface DocumentChunkViewerProps {
  matterId: string
  document: MatterDocument
}

export function DocumentChunkViewer({ matterId, document: doc }: DocumentChunkViewerProps) {
  const { data: chunks, isLoading, isError, refetch } = useMatterChunks(matterId, doc.id)
  const retry = useRetryMatterDocument(matterId)
  const [activeSection, setActiveSection] = useState<string | null>(null)
  const [view, setView] = useState<"details" | "passages">("details")
  const [evidence, setEvidence] = useState<{ span: SourceSpan; chunkId: string | null } | null>(null)
  const status = doc.ingestion_status ?? doc.status
  const parsed = doc.chunk_count > 0 || status === "awaiting_index"

  useEffect(() => {
    setView("details")
    setEvidence(null)
  }, [doc.id])

  useEffect(() => {
    if (view !== "passages" || !evidence?.chunkId) return
    const el = globalThis.document.getElementById(`chunk-${evidence.chunkId}`)
    el?.scrollIntoView({ behavior: "smooth", block: "center" })
  }, [view, evidence])

  function jumpToEvidence(span: SourceSpan) {
    const match = (chunks ?? []).find((chunk) =>
      (chunk.source_spans ?? []).some(
        (source) => source.page_number === span.page_number && source.start < span.end && span.start < source.end,
      ),
    )
    const samePage = (chunks ?? []).find((chunk) => chunk.page_num === String(span.page_number))
    setEvidence({ span, chunkId: (match ?? samePage)?.id ?? null })
    setActiveSection(null)
    setView("passages")
  }

  useEffect(() => {
    if (doc.status !== "processing") void refetch()
  }, [doc.status, status, refetch])

  const pageGroups = useMemo(() => groupChunksByPage(chunks ?? []), [chunks])
  const sections = useMemo(() => uniqueSections(chunks ?? []), [chunks])

  const downloadUrl = documentDownloadUrl(matterId, doc.id)
  const previewUrl = doc.file_type === "docx" && doc.chunk_count > 0 ? documentPreviewUrl(matterId, doc.id) : null
  const canRetry = status === "failed" || status === "awaiting_index" || status === "cancelled"
  const notice =
    doc.error_detail ??
    (doc.warnings?.length ? "Processing reported warnings. Some passages or tables may be incomplete." : null)
  const statusPanel = (notice || canRetry) && (
    <div className="flex flex-wrap items-center gap-2 px-4 py-2 border-b border-border bg-surface">
      {notice && (
        <p className="text-xs text-muted flex-1" role="status">
          {notice}
        </p>
      )}
      {canRetry && (
        <Button size="sm" variant="outline" disabled={retry.isPending} onClick={() => retry.mutate(doc.id)}>
          {retry.isPending ? "Retrying…" : "Retry processing"}
        </Button>
      )}
      {retry.isError && (
        <p className="text-xs" role="alert">
          Could not retry this document.
        </p>
      )}
    </div>
  )

  function scrollToSection(sectionName: string) {
    setActiveSection(sectionName)
    const target = chunks?.find((c) => c.section_name === sectionName)
    if (!target) return
    const el = globalThis.document.getElementById(`chunk-${target.id}`)
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" })
    }
  }

  if (doc.status === "processing") {
    return (
      <div className="flex-1 flex flex-col items-center justify-center gap-3 p-8">
        <Loader2 className="h-8 w-8 animate-spin text-blue-500" />
        <p className="text-sm font-medium text-foreground">Processing document...</p>
        <p className="text-xs text-muted">Chunks will appear here once processing is complete.</p>
      </div>
    )
  }

  if (isLoading) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <Loader2 className="h-6 w-6 animate-spin text-accent mr-2" />
        <span className="text-sm text-muted">Loading chunks...</span>
      </div>
    )
  }

  if (isError) {
    return <ErrorState onRetry={() => refetch()} className="flex-1" />
  }

  if (!chunks || chunks.length === 0) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center gap-2 p-8">
        <Layers className="h-8 w-8 text-muted" />
        <p className="text-sm font-medium text-foreground">No chunks available</p>
        {statusPanel}
      </div>
    )
  }

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Toolbar */}
      <div className="flex items-center justify-between px-4 py-2 border-b border-border bg-white shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <FileText className="h-4 w-4 text-muted shrink-0" />
          <p className="text-sm font-medium text-foreground truncate">{doc.name}</p>
          <span className="text-xs text-muted shrink-0">
            {chunks.length} chunks &middot; {pageGroups.length} pages
          </span>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-3">
          {previewUrl && (
            <a
              href={previewUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs text-muted hover:text-foreground transition-colors"
            >
              View PDF Preview
            </a>
          )}
          <a
            href={downloadUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs text-muted hover:text-foreground transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            {doc.file_type === "pdf" ? "View Original" : "Download"}
          </a>
        </div>
      </div>

      {statusPanel}

      {/* Document summary bar (if available) */}
      {doc.summary && (
        <div className="px-4 py-2 border-b border-border bg-blue-50/50 shrink-0">
          <p className="text-xs text-blue-800 leading-relaxed">{doc.summary}</p>
        </div>
      )}

      {/* Details / passages switch */}
      <div className="flex items-center gap-1 px-4 pt-2 border-b border-border bg-white shrink-0" role="tablist">
        {(["details", "passages"] as const).map((tab) => (
          <button
            key={tab}
            role="tab"
            aria-selected={view === tab}
            onClick={() => setView(tab)}
            className={cn(
              "px-3 py-1.5 text-xs font-medium border-b-2 -mb-px transition-colors cursor-pointer",
              view === tab
                ? "border-foreground text-foreground"
                : "border-transparent text-muted hover:text-foreground",
            )}
          >
            {tab === "details" ? "Details" : "Passages"}
          </button>
        ))}
      </div>

      {view === "details" && parsed ? (
        <DocumentDetails matterId={matterId} documentId={doc.id} onJumpToEvidence={jumpToEvidence} />
      ) : (
        <>
          {evidence && (
            <div
              className="flex items-start gap-2 px-4 py-2 border-b border-border bg-amber-50/60 shrink-0"
              role="status"
            >
              <p className="text-xs text-foreground flex-1">
                <span className="text-muted">Source, page {evidence.span.page_number}: </span>“
                {evidence.span.text.length > 220 ? `${evidence.span.text.slice(0, 220)}…` : evidence.span.text}”
              </p>
              <button
                type="button"
                className="text-xs text-muted hover:text-foreground cursor-pointer"
                onClick={() => setView("details")}
              >
                Back to details
              </button>
            </div>
          )}
          {/* Content area: section sidebar + chunks */}
          <div className="flex flex-1 min-h-0">
            {/* Section sidebar */}
            {sections.length > 0 && (
              <div className="w-56 shrink-0 border-r border-border bg-surface/50 flex flex-col overflow-hidden">
                <div className="px-3 py-2 border-b border-border">
                  <p className="text-[10px] font-semibold text-muted uppercase tracking-wider">
                    Sections ({sections.length})
                  </p>
                </div>
                <div className="flex-1 overflow-y-auto py-1">
                  {sections.map((section) => (
                    <button
                      key={section}
                      onClick={() => scrollToSection(section)}
                      className={cn(
                        "w-full flex items-center gap-1.5 px-3 py-1.5 text-left text-xs transition-colors hover:bg-white hover:text-foreground group",
                        activeSection === section ? "text-accent font-medium bg-white" : "text-muted",
                      )}
                    >
                      <ChevronRight
                        className={cn(
                          "h-2.5 w-2.5 shrink-0 transition-transform",
                          activeSection === section ? "text-accent" : "text-transparent group-hover:text-muted",
                        )}
                      />
                      <span className="truncate">{section}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Chunks scroll area */}
            <div className="flex-1 overflow-y-auto">
              {pageGroups.map(({ pageNum, chunks: pageChunks }) => (
                <div key={pageNum} className="border-b border-border last:border-b-0">
                  <div className="sticky top-0 z-10 px-6 py-2 bg-surface/95 backdrop-blur-sm border-b border-border flex items-center gap-2">
                    <FileText className="h-3.5 w-3.5 text-muted" />
                    <span className="text-xs font-semibold text-muted uppercase tracking-wider">Page {pageNum}</span>
                    <span className="text-xs text-muted/60">
                      &middot; {pageChunks.length} chunk{pageChunks.length !== 1 ? "s" : ""}
                    </span>
                  </div>
                  <div className="px-6 py-4 space-y-3">
                    {pageChunks.map((chunk) => (
                      <ChunkCard
                        key={chunk.id}
                        chunk={chunk}
                        isHighlighted={activeSection === chunk.section_name || evidence?.chunkId === chunk.id}
                      />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
