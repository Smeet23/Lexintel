import { useCallback, useRef, useState } from "react"
import { getConversation } from "./api"
import { messagesFromHistory, toCitations } from "./citations"
import {
  useAskQuestion,
  useConversations,
  useCreateConversation,
  useDeleteAllQueries,
  useDeleteConversation,
  useDeleteQuery,
  useQueryHistory,
} from "./hooks"
import type { Citation, QueryMessage } from "./types"

/** The Ask AI tab's state: the open conversation, its messages and the citations on display. */
export function useChatSession(matterId: string) {
  const [messages, setMessages] = useState<QueryMessage[]>([])
  const [selectedCitations, setSelectedCitations] = useState<Citation[]>([])
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null)
  // The conversation whose messages are loaded; answers that arrive after a switch are dropped.
  const loadedConversationRef = useRef<string | null>(null)

  const conversations = useConversations(matterId)
  const queryHistory = useQueryHistory(matterId)
  const askQuestion = useAskQuestion(matterId)
  const deleteAllQueries = useDeleteAllQueries(matterId)
  const deleteQuery = useDeleteQuery(matterId)
  const createConversation = useCreateConversation(matterId)
  const deleteConversation = useDeleteConversation(matterId)

  const openConversation = useCallback((conversationId: string | null, loaded: QueryMessage[] = []) => {
    setActiveConversationId(conversationId)
    loadedConversationRef.current = conversationId
    setMessages(loaded)
    setSelectedCitations([])
  }, [])

  const selectConversation = useCallback(
    async (conversationId: string) => {
      if (loadedConversationRef.current === conversationId) return
      openConversation(conversationId)
      try {
        const detail = await getConversation(matterId, conversationId)
        if (loadedConversationRef.current === conversationId) {
          setMessages(messagesFromHistory(matterId, detail.queries))
        }
      } catch {
        if (loadedConversationRef.current === conversationId) setMessages([])
      }
    },
    [matterId, openConversation],
  )

  const newChat = useCallback(() => {
    createConversation.mutate(undefined, { onSuccess: (created) => openConversation(created.id) })
  }, [createConversation, openConversation])

  const send = useCallback(
    (content: string) => {
      const question: QueryMessage = {
        id: `msg-${Date.now()}`,
        role: "user",
        content,
        timestamp: new Date().toISOString(),
      }
      setMessages((previous) => [...previous, question])
      const reply = (message: Omit<QueryMessage, "id" | "role" | "timestamp">) => ({
        id: `msg-${Date.now() + 1}`,
        role: "assistant" as const,
        timestamp: new Date().toISOString(),
        ...message,
      })

      askQuestion.mutate(
        { question: content, conversationId: activeConversationId ?? undefined },
        {
          onSuccess: (result) => {
            if (loadedConversationRef.current !== activeConversationId) return
            const citations = toCitations(matterId, result.sources, result.citations)
            setMessages((previous) =>
              previous
                .map((message) => (message.id === question.id ? { ...message, queryId: result.query_id } : message))
                .concat([
                  reply({
                    content: result.answer,
                    citations,
                    queryId: result.query_id,
                    answerStatus: result.answer_status,
                  }),
                ]),
            )
            setSelectedCitations(citations)
            if (!activeConversationId) {
              setActiveConversationId(result.conversation_id)
              loadedConversationRef.current = result.conversation_id
            }
          },
          onError: (error: Error & { response?: { data?: { detail?: unknown } } }) => {
            if (loadedConversationRef.current !== activeConversationId) return
            const detail = error.response?.data?.detail
            setMessages((previous) => [
              ...previous,
              reply({
                content: typeof detail === "string" ? detail : error.message || "Could not search this matter.",
              }),
            ])
          },
        },
      )
    },
    [askQuestion, matterId, activeConversationId],
  )

  const clearHistory = useCallback(() => {
    deleteAllQueries.mutate(undefined, { onSuccess: () => openConversation(null) })
  }, [deleteAllQueries, openConversation])

  const removeConversation = useCallback(
    (conversationId: string) => {
      deleteConversation.mutate(conversationId, {
        onSuccess: () => {
          if (activeConversationId === conversationId) openConversation(null)
        },
      })
    },
    [deleteConversation, activeConversationId, openConversation],
  )

  const removeMessage = useCallback(
    (queryId: string) => {
      deleteQuery.mutate(queryId, {
        onSuccess: () => setMessages((previous) => previous.filter((message) => message.queryId !== queryId)),
      })
    },
    [deleteQuery],
  )

  return {
    messages,
    selectedCitations,
    setSelectedCitations,
    activeConversationId,
    conversations: conversations.data ?? [],
    hasHistory: (conversations.data?.length ?? 0) > 0 || (queryHistory.data?.length ?? 0) > 0,
    isAsking: askQuestion.isPending,
    isClearing: deleteAllQueries.isPending,
    isDeletingMessage: deleteQuery.isPending,
    isDeletingConversation: deleteConversation.isPending,
    selectConversation,
    newChat,
    send,
    clearHistory,
    removeConversation,
    removeMessage,
  }
}
