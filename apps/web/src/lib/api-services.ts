import api from "./api"
import type { ChunkResponse, ConversationItem, GroundedCitation } from "./types"

// ============================================
// Types matching backend response shapes
// ============================================

export interface MatterResponse {
  id: string
  name: string
  status: "processing" | "ready" | "error" | "cancelled"
  file_type: string
  created_at: string
  updated_at: string | null
}

export interface MatterDetailResponse extends MatterResponse {
  blob_storage_path: string
  documents_count: number
  queries_count: number
}

export interface CreateMatterResponse {
  id: string
  name: string
  status: string
  file_type: string
  documents_count: number
  task_ids: string[]
  created_at: string
}

// ============================================
// Raw (snake_case) sub-shapes returned by the backend /ask endpoint.
// Exported so types.ts can reuse them for ConversationQueryItem.
// ============================================

export interface RawVerifiedCitation {
  index: number
  raw_text: string
  case_name?: string
  court?: string
  date?: string
  jurisdiction?: string
  status: "verified" | "partial" | "unverified" | "not_found" | "unverifiable"
  case_status?: "good_law" | "caution" | "bad_law" | "unknown"
  confidence: number
  source_url?: string
  citation_count?: number
  quote_match?: number
  matched_source_idx?: number
  verification_method?: string
}

export interface RawCitationVerification {
  annotated_answer: string
  verified_citations: RawVerifiedCitation[]
  summary: {
    total: number
    verified: number
    partial: number
    unverified: number
    not_found: number
    unverifiable: number
  }
}

export interface RawVerifiedClaim {
  claim_text: string
  cited_sources: number[]
  status: "supported" | "partially_supported" | "unsupported" | "uncited"
  confidence: number
  verification_tier: number
  issues: string[]
  source_excerpt?: string
  requires_review?: boolean
}

export interface RawClaimVerification {
  verified_claims: RawVerifiedClaim[]
  summary: {
    total: number
    supported: number
    partially_supported: number
    unsupported: number
    uncited: number
  }
}

export interface RawCredibility {
  score: number
  authority_type: string
  authority_weight: number
  recency_weight: number
  specificity_weight: number
  citation_weight: number
}

export interface RawConflictChunk {
  document_id: string
  document_name: string
  page_num: string
  section_name?: string
  content_snippet: string
  credibility: RawCredibility
}

export interface RawConflict {
  id: string
  severity: "high" | "medium"
  contradiction_score: number
  chunk_a: RawConflictChunk
  chunk_b: RawConflictChunk
  recommended_source: "a" | "b"
  explanation: string
}

export interface RawConflictAnalysis {
  has_conflicts: boolean
  conflicts: RawConflict[]
  summary: {
    total_conflicts: number
    high_severity: number
    medium_severity: number
    recommended_action: string
  }
}

export interface RawIssueItem {
  domain: string
  issue: string
  legal_question: string
  confidence: number
  key_facts: string[]
}

export interface AskResponse {
  answer: string | null
  sources: import("./types").AskSourceItem[]
  conversation_id?: string
  citations: GroundedCitation[]
  answer_status?: "answered" | "abstained" | "unsupported" | "error" | "retrieval_only"
  local_tokens?: number
  verification?: { claims_total: number; claims_verified: number; claims_dropped: number }
  matter_id: string
  query: string
  model: string
  tokens_used: number
  confidence?: {
    level: string
    score: number
    factors: {
      has_hallucinations: boolean
      unsupported_claims: number
      grounded_citations: number
      avg_citation_relevance: number
    }
  }
  citation_verification?: RawCitationVerification | null
  claim_verification?: RawClaimVerification | null
  conflict_analysis?: RawConflictAnalysis | null
  issue_analysis?: {
    issues: {
      domain: string
      issue: string
      legal_question: string
      confidence: number
      key_facts: string[]
    }[]
    missing_information: string[]
  } | null
  error: string | null
  query_id?: string
}

export interface MatterStatusResponse {
  id: string
  name: string
  status: string
  created_at: string
}

// ============================================
// API Service Functions
// ============================================

export async function listMatters(): Promise<MatterResponse[]> {
  const { data } = await api.get<MatterResponse[]>("/matters")
  return data
}

export async function getMatter(id: string): Promise<MatterDetailResponse> {
  const { data } = await api.get<MatterDetailResponse>(`/matters/${id}`)
  return data
}

export async function createMatter(name: string, files: File[], signal?: AbortSignal): Promise<CreateMatterResponse> {
  const formData = new FormData()
  formData.append("name", name)
  for (const file of files) {
    formData.append("files", file)
  }

  const { data } = await api.post<CreateMatterResponse>("/matters", formData, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
  })
  return data
}

export async function deleteMatter(id: string): Promise<{ id: string; deleted: boolean }> {
  const { data } = await api.delete(`/matters/${id}`)
  return data
}

export async function cancelMatterProcessing(
  matterId: string,
): Promise<{ id: string; cancelled: boolean; status: string }> {
  const { data } = await api.post<{ id: string; cancelled: boolean; status: string }>(`/matters/${matterId}/cancel`)
  return data
}

export async function askQuestion(
  matterId: string,
  question: string,
  includeLegalResearch: boolean = false,
  conversationId?: string,
): Promise<AskResponse> {
  const { data } = await api.post<AskResponse>(
    `/matters/${matterId}/ask`,
    {
      question,
      include_legal_research: includeLegalResearch,
      conversation_id: conversationId ?? null,
    },
    { timeout: 120000 },
  )
  return data
}

export interface DocumentResponse {
  id: string
  name: string
  file_type: string
  status: string
  chunk_count: number
  summary: string | null
  document_type: string | null
  document_subtype?: string | null
  document_title?: string | null
  document_date?: string | null
  extraction_status?: MetadataExtraction["status"] | null
  classification_method?: string | null
  jurisdiction: string | null
  created_at: string
  ingestion_status?: string
  error_detail?: string | null
  warnings?: { code: string; page?: number }[]
}

export interface UploadDocumentResponse {
  id: string
  matter_id: string
  name: string
  file_type: string
  status: string
  task_id: string
  created_at: string
}

export interface DocumentFilters {
  type?: string
  date_from?: string
  date_to?: string
  party?: string
}

export async function listMatterDocuments(matterId: string, filters?: DocumentFilters): Promise<DocumentResponse[]> {
  const params = Object.fromEntries(Object.entries(filters ?? {}).filter(([, value]) => value))
  const { data } = await api.get<DocumentResponse[]>(`/matters/${matterId}/documents`, { params })
  return data
}

// ============================================
// Document metadata
// ============================================

export interface SourceSpan {
  page_number: number
  start: number
  end: number
  text: string
}

export type FieldStatus =
  "found" | "not_found" | "ambiguous" | "conflicting" | "conditional" | "unreadable" | "not_applicable"

export interface MetadataValue {
  value: unknown
  status: FieldStatus
  method: string | null
  sources: SourceSpan[]
  raw?: string
  candidates?: unknown[]
  previous?: { value: unknown; status: FieldStatus; method: string | null }
  rejected?: number
  corrected_at?: string
  confirmed_by?: string
}

export interface MetadataFieldDefinition {
  key: string
  label: string
  description: string
  value_type: "text" | "date" | "party" | "person" | "identifier" | "reference" | "money" | "duration" | "label"
  multiple: boolean
  exclusions: string[]
  choices: string[]
  group: string
}

export interface DocumentSchema {
  key: string
  label: string
  family: string
  version: number
  subtypes: string[]
  primary_date: string | null
  fields: MetadataFieldDefinition[]
}

export interface MetadataExtraction {
  status: "rules" | "running" | "complete" | "partial"
  model: string | null
  error: string | null
  ran_at?: string
}

export interface DocumentMetadata {
  type: string
  subtype: string | null
  classification: {
    type: string
    subtype: string | null
    method: "rule" | "model" | "user"
    confident: boolean
    evidence: SourceSpan[]
    alternatives?: { type: string; score: number }[]
    rule_type?: string
  } | null
  schema: DocumentSchema
  fields: MetadataFieldDefinition[]
  values: Record<string, MetadataValue>
  extraction: MetadataExtraction | null
}

export interface MetadataCorrection {
  type?: string
  subtype?: string | null
  fields?: Record<string, unknown>
}

export async function listDocumentSchemas(): Promise<DocumentSchema[]> {
  const { data } = await api.get<DocumentSchema[]>("/schemas")
  return data
}

export async function getDocumentMetadata(matterId: string, documentId: string): Promise<DocumentMetadata> {
  const { data } = await api.get<DocumentMetadata>(`/matters/${matterId}/documents/${documentId}/metadata`)
  return data
}

export async function correctDocumentMetadata(
  matterId: string,
  documentId: string,
  correction: MetadataCorrection,
): Promise<DocumentMetadata> {
  const { data } = await api.patch<DocumentMetadata>(
    `/matters/${matterId}/documents/${documentId}/metadata`,
    correction,
  )
  return data
}

export async function rerunDocumentMetadata(matterId: string, documentId: string): Promise<DocumentMetadata> {
  const { data } = await api.post<DocumentMetadata>(`/matters/${matterId}/documents/${documentId}/metadata/rerun`)
  return data
}

export async function uploadMatterDocument(
  matterId: string,
  file: File,
  signal?: AbortSignal,
): Promise<UploadDocumentResponse> {
  const formData = new FormData()
  formData.append("file", file)

  const { data } = await api.post<UploadDocumentResponse>(`/matters/${matterId}/documents`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
  })
  return data
}

export async function fetchMatterChunks(matterId: string, documentId?: string): Promise<ChunkResponse[]> {
  const params = documentId ? { document_id: documentId } : {}
  const { data } = await api.get<ChunkResponse[]>(`/matters/${matterId}/chunks`, { params })
  return data
}

export function getMatterDocumentDownloadUrl(matterId: string, documentId: string): string {
  const baseUrl = api.defaults.baseURL || ""
  return `${baseUrl}/matters/${matterId}/documents/${documentId}/download`
}

export function getMatterDocumentPreviewUrl(matterId: string, documentId: string): string {
  const baseUrl = api.defaults.baseURL || ""
  return `${baseUrl}/matters/${matterId}/documents/${documentId}/preview`
}

export async function retryMatterDocument(matterId: string, documentId: string): Promise<DocumentResponse> {
  const { data } = await api.post<DocumentResponse>(`/matters/${matterId}/documents/${documentId}/retry`)
  return data
}

// ============================================
// Query History API Functions
// ============================================

export interface QueryHistoryItem {
  id: string
  question: string
  answer: string
  citations: AskResponse["sources"] | null
  verified_citations?: GroundedCitation[]
  created_at: string
}

export async function getQueryHistory(matterId: string, limit = 50): Promise<QueryHistoryItem[]> {
  const { data } = await api.get<QueryHistoryItem[]>(`/matters/${matterId}/queries`, { params: { limit } })
  return data
}

// ============================================
// Query Delete API Functions
// ============================================

export async function deleteAllQueries(matterId: string): Promise<{ matter_id: string; deleted_count: number }> {
  const { data } = await api.delete(`/matters/${matterId}/queries`)
  return data
}

export async function deleteQuery(matterId: string, queryId: string): Promise<{ id: string; deleted: boolean }> {
  const { data } = await api.delete(`/matters/${matterId}/queries/${queryId}`)
  return data
}

// ============================================
// Document Delete API Function
// ============================================

export async function deleteDocument(matterId: string, documentId: string): Promise<{ id: string; deleted: boolean }> {
  const { data } = await api.delete(`/matters/${matterId}/documents/${documentId}`)
  return data
}

// ============================================
// SSE Progress Subscription
// ============================================

export function subscribeMatterProgress(matterId: string): EventSource {
  const baseURL = api.defaults.baseURL || ""
  return new EventSource(`${baseURL}/matters/${matterId}/progress`)
}

export async function listConversations(matterId: string): Promise<ConversationItem[]> {
  const { data } = await api.get<ConversationItem[]>(`/matters/${matterId}/conversations`)
  return data
}

export async function getConversation(
  matterId: string,
  conversationId: string,
): Promise<import("./types").ConversationDetail> {
  const { data } = await api.get<import("./types").ConversationDetail>(
    `/matters/${matterId}/conversations/${conversationId}`,
  )
  return data
}

export async function createConversation(
  matterId: string,
): Promise<{ id: string; title: string | null; created_at: string }> {
  const { data } = await api.post<{ id: string; title: string | null; created_at: string }>(
    `/matters/${matterId}/conversations`,
  )
  return data
}

export async function deleteConversation(
  matterId: string,
  conversationId: string,
): Promise<{ id: string; deleted: boolean }> {
  const { data } = await api.delete(`/matters/${matterId}/conversations/${conversationId}`)
  return data
}
