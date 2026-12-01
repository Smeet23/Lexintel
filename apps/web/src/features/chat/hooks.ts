import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { queryKeys } from "@/lib/query-keys"
import {
  askQuestion,
  createConversation,
  deleteAllQueries,
  deleteConversation,
  deleteQuery,
  getQueryHistory,
  listConversations,
} from "./api"

/** Asking, deleting or clearing changes the matter's query count, its history and its conversations. */
function useInvalidateChat(matterId: string) {
  const queryClient = useQueryClient()
  return () => queryClient.invalidateQueries({ queryKey: queryKeys.matter(matterId) })
}

export function useAskQuestion(matterId: string) {
  const invalidate = useInvalidateChat(matterId)
  return useMutation({
    mutationFn: ({ question, conversationId }: { question: string; conversationId?: string }) =>
      askQuestion(matterId, question, conversationId),
    onSuccess: invalidate,
  })
}

export function useQueryHistory(matterId: string) {
  return useQuery({
    queryKey: queryKeys.queries(matterId),
    queryFn: () => getQueryHistory(matterId),
    enabled: !!matterId,
    staleTime: 30_000,
  })
}

export function useDeleteAllQueries(matterId: string) {
  const invalidate = useInvalidateChat(matterId)
  return useMutation({ mutationFn: () => deleteAllQueries(matterId), onSuccess: invalidate })
}

export function useDeleteQuery(matterId: string) {
  const invalidate = useInvalidateChat(matterId)
  return useMutation({ mutationFn: (queryId: string) => deleteQuery(matterId, queryId), onSuccess: invalidate })
}

export function useConversations(matterId: string) {
  return useQuery({
    queryKey: queryKeys.conversations(matterId),
    queryFn: () => listConversations(matterId),
    enabled: !!matterId,
    staleTime: 10_000,
  })
}

export function useCreateConversation(matterId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => createConversation(matterId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.conversations(matterId) }),
  })
}

export function useDeleteConversation(matterId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (conversationId: string) => deleteConversation(matterId, conversationId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.conversations(matterId) }),
  })
}
