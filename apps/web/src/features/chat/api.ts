import api from "@/lib/api/client"
import type {
  AskResponse,
  ConversationDetail,
  ConversationSummary,
  CreatedConversation,
  Deleted,
  DeletedQueries,
  QueryRecord,
} from "@/lib/api/types"

export async function askQuestion(matterId: string, question: string, conversationId?: string): Promise<AskResponse> {
  const { data } = await api.post<AskResponse>(
    `/matters/${matterId}/ask`,
    { question, conversation_id: conversationId ?? null },
    { timeout: 120000 },
  )
  return data
}

export async function getQueryHistory(matterId: string, limit = 50): Promise<QueryRecord[]> {
  const { data } = await api.get<QueryRecord[]>(`/matters/${matterId}/queries`, { params: { limit } })
  return data
}

export async function deleteAllQueries(matterId: string): Promise<DeletedQueries> {
  const { data } = await api.delete<DeletedQueries>(`/matters/${matterId}/queries`)
  return data
}

export async function deleteQuery(matterId: string, queryId: string): Promise<Deleted> {
  const { data } = await api.delete<Deleted>(`/matters/${matterId}/queries/${queryId}`)
  return data
}

export async function listConversations(matterId: string): Promise<ConversationSummary[]> {
  const { data } = await api.get<ConversationSummary[]>(`/matters/${matterId}/conversations`)
  return data
}

export async function getConversation(matterId: string, conversationId: string): Promise<ConversationDetail> {
  const { data } = await api.get<ConversationDetail>(`/matters/${matterId}/conversations/${conversationId}`)
  return data
}

export async function createConversation(matterId: string): Promise<CreatedConversation> {
  const { data } = await api.post<CreatedConversation>(`/matters/${matterId}/conversations`)
  return data
}

export async function deleteConversation(matterId: string, conversationId: string): Promise<Deleted> {
  const { data } = await api.delete<Deleted>(`/matters/${matterId}/conversations/${conversationId}`)
  return data
}
