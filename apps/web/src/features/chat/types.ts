import type { AnswerStatus } from "@/lib/api/types"

/** A retrieved passage shown with an answer. `marker` is set when a verified claim in the answer cites it. */
export interface Citation {
  marker?: number
  chunkId: string
  documentName: string
  pageLabel: string // "" for plain-text documents, which have no pages
  section: string
  excerpt: string
  content: string
  url: string // the original or rendered preview, opened at the passage's page
}

export interface QueryMessage {
  id: string
  role: "user" | "assistant"
  content: string
  timestamp: string
  queryId?: string
  citations?: Citation[]
  answerStatus?: AnswerStatus | null
}
