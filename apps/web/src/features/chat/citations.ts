import type { GroundedCitation, QueryRecord, Source } from "@/lib/api/types"
import { documentPreviewUrl } from "@/features/documents/api"
import type { Citation, QueryMessage } from "./types"

export function toCitations(
  matterId: string,
  sources: Source[],
  grounded: GroundedCitation[] | null | undefined,
): Citation[] {
  return sources.map((source) => ({
    marker: grounded?.find((citation) => citation.chunk_id === source.chunk_id)?.marker,
    chunkId: source.chunk_id,
    documentName: source.document_name,
    pageLabel: source.page_label,
    section: source.section_name,
    excerpt: source.content.slice(0, 200),
    content: source.content,
    url: documentPreviewUrl(matterId, source.document_id) + (source.page_label ? `#page=${source.pages[0]}` : ""),
  }))
}

/** A saved question and its answer as the two chat messages they were shown as. */
export function messagesFromHistory(matterId: string, records: QueryRecord[]): QueryMessage[] {
  return records.flatMap((record) => {
    const citations = toCitations(matterId, record.citations, record.verified_citations)
    return [
      {
        id: `hist-q-${record.id}`,
        role: "user",
        content: record.question,
        timestamp: record.created_at,
        queryId: record.id,
      },
      {
        id: `hist-a-${record.id}`,
        role: "assistant",
        content: record.answer,
        timestamp: record.created_at,
        queryId: record.id,
        citations: citations.length > 0 ? citations : undefined,
        answerStatus: record.answer_status,
      },
    ] satisfies QueryMessage[]
  })
}
