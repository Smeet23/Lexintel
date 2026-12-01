"use client"

import React from "react"
import { Hash } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"
import type { Chunk } from "@/lib/api/types"

// ============================================
// Section type badge colour mapping
// ============================================

const SECTION_TYPE_VARIANT: Record<
  string,
  "default" | "active" | "review" | "closed" | "error" | "processing" | "indexed"
> = {
  article: "default",
  section: "default",
  contract_header: "processing",
  exhibit: "review",
  litigation_count: "error",
  litigation_relief: "error",
  statement_of_facts: "active",
  legal_argument: "active",
  clause: "review",
  part: "default",
  regulation: "processing",
  chapter: "default",
  division: "default",
  subdivision: "default",
  title: "processing",
  subtitle: "default",
  numbered_header: "default",
}

function sectionVariant(type: string) {
  return SECTION_TYPE_VARIANT[type] ?? "closed"
}

function humanizeSectionType(type: string): string {
  return type
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ")
}

// ============================================
// Chunk grouping helpers
// ============================================

interface PageGroup {
  pageNum: string
  chunks: Chunk[]
}

export function groupChunksByPage(chunks: Chunk[]): PageGroup[] {
  const map = new Map<string, Chunk[]>()
  for (const chunk of chunks) {
    const key = chunk.page_num ?? "unknown"
    const group = map.get(key)
    if (group) {
      group.push(chunk)
    } else {
      map.set(key, [chunk])
    }
  }
  // Sort pages numerically where possible
  const sorted = Array.from(map.entries()).sort(([a], [b]) => {
    const na = parseInt(a, 10)
    const nb = parseInt(b, 10)
    if (!isNaN(na) && !isNaN(nb)) return na - nb
    return a.localeCompare(b)
  })
  return sorted.map(([pageNum, pageChunks]) => ({
    pageNum,
    chunks: pageChunks.sort((a, b) => a.chunk_sequence - b.chunk_sequence),
  }))
}

export function uniqueSections(chunks: Chunk[]): string[] {
  const seen = new Set<string>()
  const result: string[] = []
  for (const chunk of chunks) {
    if (chunk.section_name && !seen.has(chunk.section_name)) {
      seen.add(chunk.section_name)
      result.push(chunk.section_name)
    }
  }
  return result
}

// ============================================
// Individual chunk card
// ============================================

interface ChunkCardProps {
  chunk: Chunk
  isHighlighted: boolean
}

export function ChunkCard({ chunk, isHighlighted }: ChunkCardProps) {
  return (
    <div
      id={`chunk-${chunk.id}`}
      className={cn(
        "rounded-lg border p-4 transition-all",
        isHighlighted
          ? "border-accent/50 bg-accent/5 shadow-sm"
          : "border-border bg-white hover:border-accent/20 hover:shadow-sm",
      )}
    >
      {/* Header row */}
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-sm font-semibold text-foreground truncate">
            {chunk.section_name || "Untitled Section"}
          </span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Badge variant={sectionVariant(chunk.section_type)}>{humanizeSectionType(chunk.section_type)}</Badge>
          <span className="inline-flex items-center gap-1 text-xs text-muted bg-surface rounded-full px-2 py-0.5 border border-border">
            <Hash className="h-2.5 w-2.5" />
            {chunk.chunk_sequence}
          </span>
        </div>
      </div>

      {/* Content */}
      <p className="text-sm text-muted leading-relaxed whitespace-pre-wrap">{chunk.content}</p>

      {/* Concepts */}
      {chunk.concepts && chunk.concepts.length > 0 && (
        <div className="flex flex-wrap gap-1 mt-2 pt-2 border-t border-border/50">
          {chunk.concepts.map((concept) => (
            <span
              key={concept}
              className="inline-flex items-center text-[10px] px-1.5 py-0.5 rounded-md bg-blue-50 text-blue-700 border border-blue-100"
            >
              {concept}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
