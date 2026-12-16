"use client"

import { BookOpen, ExternalLink, FileText } from "lucide-react"
import { cn } from "@/lib/utils"
import type { Citation } from "./types"

interface CitationPanelProps {
  citations: Citation[]
  className?: string
  onCitationClick?: (citation: Citation) => void
}

/** The passages retrieved for the selected answer; a marker shows which ones a verified claim cites. */
export default function CitationPanel({ citations, className, onCitationClick }: CitationPanelProps) {
  if (citations.length === 0) {
    return (
      <div className={cn("flex flex-col items-center justify-center py-12 text-center", className)}>
        <div className="h-10 w-10 rounded-xl bg-surface flex items-center justify-center mb-3">
          <BookOpen className="h-4 w-4 text-muted" />
        </div>
        <p className="font-display text-[15px] text-foreground">No citations yet</p>
        <p className="text-[12px] text-muted mt-1">Ask a question to see matching passages</p>
      </div>
    )
  }

  return (
    <div className={cn("space-y-3", className)}>
      <h4 className="text-[12px] font-medium text-muted uppercase tracking-[0.06em]">Source Passages</h4>
      <div className="space-y-2">
        {citations.map((citation) => (
          <button
            type="button"
            key={citation.chunkId}
            onClick={() => onCitationClick?.(citation)}
            className="w-full text-left rounded-xl border border-border bg-white p-3 hover:shadow-elevated hover:border-border-strong transition-all duration-200 cursor-pointer group"
          >
            <div className="flex items-start gap-2.5">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-surface text-muted group-hover:bg-surface-hover transition-colors">
                <FileText className="h-3.5 w-3.5" />
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-1.5">
                  <p className="text-[13px] font-medium text-foreground truncate">
                    {citation.marker != null ? `[${citation.marker}] ` : ""}
                    {citation.documentName}
                  </p>
                  <ExternalLink className="h-3 w-3 text-muted opacity-0 group-hover:opacity-100 transition-opacity shrink-0" />
                </div>
                <div className="flex items-center gap-1.5 mt-0.5 flex-wrap">
                  {citation.pageLabel && <span className="text-[11px] text-muted">Page {citation.pageLabel}</span>}
                  {citation.section && <span className="text-[11px] text-muted">&middot; {citation.section}</span>}
                </div>
                {citation.excerpt && (
                  <p className="text-[11px] text-muted/70 mt-1.5 line-clamp-2 italic leading-relaxed">
                    &ldquo;{citation.excerpt}&rdquo;
                  </p>
                )}
              </div>
            </div>
          </button>
        ))}
      </div>

      <div className="rounded-xl bg-surface/60 border border-border p-3">
        <p className="text-[11px] text-muted">
          <span className="font-medium text-foreground">{citations.length} sources</span>
        </p>
      </div>
    </div>
  )
}
