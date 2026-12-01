"use client"

import React, { useState, useCallback, useRef } from "react"
import { useParams, useRouter } from "next/navigation"
import { ArrowLeft, MessageSquare, FileText, Loader2 } from "lucide-react"
import { motion } from "framer-motion"
import AppLayout from "@/layouts/AppLayout"
import ChatPanel from "@/components/ChatPanel"
import ErrorState from "@/components/ErrorState"
import MultiStageProgress from "@/components/MultiStageProgress"
import ChatHistory from "@/components/ChatHistory"
import CitationPanel from "@/components/CitationPanel"
import DocumentTab from "@/components/DocumentTab"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { formatDate } from "@/lib/utils"
import {
  useMatter,
  useAskQuestion,
  useCancelMatterProcessing,
  useQueryHistory,
  useDeleteAllQueries,
  useDeleteQuery,
  useConversations,
  useCreateConversation,
  useDeleteConversation,
} from "@/hooks/use-matters"
import { useMatterProgress } from "@/hooks/use-progress"
import type { QueryMessage, Citation, AskSourceItem, GroundedCitation } from "@/lib/types"
import { getMatterDocumentPreviewUrl } from "@/lib/api-services"
import type { RawVerifiedCitation, RawVerifiedClaim, RawIssueItem } from "@/lib/api-services"

export default function MatterWorkspacePage() {
  const params = useParams()
  const router = useRouter()
  const matterId = params.id as string

  const [messages, setMessages] = useState<QueryMessage[]>([])
  const [selectedCitations, setSelectedCitations] = useState<Citation[]>([])
  const [chunkPreview, setChunkPreview] = useState<Citation | null>(null)
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null)
  const [historySearch, setHistorySearch] = useState("")
  // Track which conversation's messages are currently loaded so we can
  // avoid re-loading when the same conversation is already active.
  const loadedConversationRef = useRef<string | null>(null)

  const { data: matter, isLoading, isError, refetch } = useMatter(matterId)
  const { data: queryHistory } = useQueryHistory(matterId)
  const { data: conversations } = useConversations(matterId)
  const askQuestion = useAskQuestion(matterId)
  const cancelProcessing = useCancelMatterProcessing(matterId)
  const { progress } = useMatterProgress(matterId, matter?.status === "processing")
  const deleteAllQueries = useDeleteAllQueries(matterId)
  const deleteQueryMutation = useDeleteQuery(matterId)
  const createConversationMutation = useCreateConversation(matterId)
  const deleteConversationMutation = useDeleteConversation(matterId)
  const [historyCollapsed, setHistoryCollapsed] = useState(false)

  // Helper: build QueryMessage[] from a list of query history items
  const matterName = matter?.name
  const buildMessages = useCallback(
    (
      items: {
        id: string
        question: string
        answer: string
        citations?: AskSourceItem[] | null
        verified_citations?: GroundedCitation[]
        citation_verification?: any
        claim_verification?: any
        conflict_analysis?: any
        created_at: string
      }[],
    ) => {
      const restored: QueryMessage[] = []
      for (const item of items) {
        restored.push({
          id: `hist-q-${item.id}`,
          role: "user",
          content: item.question,
          timestamp: item.created_at,
          queryId: item.id,
        })
        const citations: Citation[] = (item.citations || []).map((s) => ({
          marker: item.verified_citations?.find((c) => c.chunk_id === s.chunk_id)?.marker,
          documentName: s.document_name || matterName || "Document",
          pageNumber: parseInt(s.page_num) || 0,
          pageLabel: s.page_label,
          retrievalMethod: s.retrieval_method,
          section: s.section_name || "",
          excerpt: s.content?.slice(0, 200) || "",
          relevanceScore: s.relevance_score || 0,
          content: s.content ?? undefined,
          sourceType: (s.source_type as "document" | "case_law") || "document",
          url: s.retrieval_method
            ? getMatterDocumentPreviewUrl(matterId, s.document_id) +
              (s.page_label ? `#page=${parseInt(s.page_num)}` : "")
            : s.url,
          courtLevel: s.court_level,
          jurisdictionCode: s.jurisdiction_code,
          authorityScore: s.authority_score,
          bindingAuthority: s.binding_authority,
          effectiveDate: s.effective_date,
          documentStatus: s.document_status,
        }))
        restored.push({
          id: `hist-a-${item.id}`,
          role: "assistant",
          content: item.answer,
          citations: citations.length > 0 ? citations : undefined,
          timestamp: item.created_at,
          queryId: item.id,
          verificationSummary: item.citation_verification?.summary
            ? {
                total: item.citation_verification.summary.total,
                verified: item.citation_verification.summary.verified,
                partial: item.citation_verification.summary.partial,
                unverified: item.citation_verification.summary.unverified,
                not_found: item.citation_verification.summary.not_found,
                unverifiable: item.citation_verification.summary.unverifiable ?? 0,
              }
            : undefined,
          verifiedCitations: item.citation_verification?.verified_citations?.map((c: RawVerifiedCitation) => ({
            index: c.index,
            rawText: c.raw_text,
            caseName: c.case_name,
            court: c.court,
            date: c.date,
            jurisdiction: c.jurisdiction,
            status: c.status,
            caseStatus: c.case_status,
            confidence: c.confidence,
            sourceUrl: c.source_url,
            citationCount: c.citation_count,
            quoteMatch: c.quote_match,
            matchedSourceIdx: c.matched_source_idx,
            verificationMethod: c.verification_method,
          })),
          claimVerificationSummary: item.claim_verification?.summary,
          verifiedClaims: item.claim_verification?.verified_claims?.map((c: RawVerifiedClaim) => ({
            claimText: c.claim_text,
            citedSources: c.cited_sources,
            status: c.status,
            confidence: c.confidence,
            verificationTier: c.verification_tier,
            issues: c.issues,
            sourceExcerpt: c.source_excerpt,
            requiresReview: c.requires_review,
          })),
          conflictAnalysis: item.conflict_analysis
            ? {
                has_conflicts: item.conflict_analysis.has_conflicts,
                conflicts: item.conflict_analysis.conflicts || [],
                summary: item.conflict_analysis.summary,
              }
            : undefined,
          // issue_analysis is not persisted in the Query model — not available from history
          issueAnalysis: undefined,
        })
      }
      return restored
    },
    [matterName, matterId],
  )

  // When a conversation is selected, load its messages from the backend
  const handleConversationSelect = useCallback(
    async (conversationId: string) => {
      if (loadedConversationRef.current === conversationId) return
      setActiveConversationId(conversationId)
      loadedConversationRef.current = conversationId
      setSelectedCitations([])

      try {
        const { getConversation } = await import("@/lib/api-services")
        const data = await getConversation(matterId, conversationId)
        if (loadedConversationRef.current === conversationId) {
          setMessages(buildMessages(data.queries ?? []))
        }
      } catch {
        if (loadedConversationRef.current === conversationId) setMessages([])
      }
    },
    [matterId, buildMessages],
  )

  // Create a new conversation and switch to it
  const handleNewChat = useCallback(() => {
    createConversationMutation.mutate(undefined, {
      onSuccess: (newConv) => {
        setActiveConversationId(newConv.id)
        loadedConversationRef.current = newConv.id
        setMessages([])
        setSelectedCitations([])
      },
    })
  }, [createConversationMutation])

  const handleSendMessage = useCallback(
    (content: string) => {
      const userMsg: QueryMessage = {
        id: `msg-${Date.now()}`,
        role: "user",
        content,
        timestamp: new Date().toISOString(),
      }
      setMessages((prev) => [...prev, userMsg])

      askQuestion.mutate(
        {
          question: content,
          conversationId: activeConversationId ?? undefined,
        },
        {
          onSuccess: (result) => {
            if (loadedConversationRef.current !== activeConversationId) return
            if (result.answer) {
              const citations: Citation[] = (result.sources || []).map((s, idx) => {
                // Cross-link verification data from citation_verification to each source
                const matchedVerification = result.citation_verification?.verified_citations?.find(
                  (vc: RawVerifiedCitation) =>
                    vc.matched_source_idx != null ? vc.matched_source_idx === idx : vc.index === idx + 1,
                )
                return {
                  marker: result.citations?.find((c) => c.chunk_id === s.chunk_id)?.marker,
                  documentName: s.document_name || matter?.name || "Document",
                  pageNumber: parseInt(s.page_num) || 0,
                  pageLabel: s.page_label,
                  retrievalMethod: s.retrieval_method,
                  section: s.section_name || "",
                  excerpt: s.content?.slice(0, 200) || "",
                  relevanceScore: s.relevance_score || 0,
                  content: s.content ?? undefined,
                  sourceType: (s.source_type as "document" | "case_law") || "document",
                  url: s.retrieval_method
                    ? getMatterDocumentPreviewUrl(matterId, s.document_id) +
                      (s.page_label ? `#page=${parseInt(s.page_num)}` : "")
                    : s.url,
                  courtLevel: s.court_level,
                  jurisdictionCode: s.jurisdiction_code,
                  authorityScore: s.authority_score,
                  bindingAuthority: s.binding_authority,
                  effectiveDate: s.effective_date,
                  documentStatus: s.document_status,
                  verification: matchedVerification
                    ? {
                        index: matchedVerification.index,
                        rawText: matchedVerification.raw_text,
                        caseName: matchedVerification.case_name,
                        court: matchedVerification.court,
                        date: matchedVerification.date,
                        jurisdiction: matchedVerification.jurisdiction,
                        status: matchedVerification.status,
                        caseStatus: matchedVerification.case_status,
                        confidence: matchedVerification.confidence,
                        sourceUrl: matchedVerification.source_url,
                        citationCount: matchedVerification.citation_count,
                        quoteMatch: matchedVerification.quote_match,
                        matchedSourceIdx: matchedVerification.matched_source_idx,
                        verificationMethod: matchedVerification.verification_method,
                      }
                    : undefined,
                }
              })

              const confidenceScore = result.confidence ? Math.round(result.confidence.score * 100) : undefined

              const aiMsg: QueryMessage = {
                id: `msg-${Date.now() + 1}`,
                role: "assistant",
                content: result.answer,
                citations,
                confidenceScore,
                timestamp: new Date().toISOString(),
                queryId: result.query_id,
                conflictAnalysis: result.conflict_analysis
                  ? {
                      has_conflicts: result.conflict_analysis.has_conflicts,
                      conflicts: (result.conflict_analysis.conflicts ?? []).map((c) => ({
                        ...c,
                        chunk_a: {
                          ...c.chunk_a,
                          credibility: c.chunk_a.credibility,
                        },
                        chunk_b: {
                          ...c.chunk_b,
                          credibility: c.chunk_b.credibility,
                        },
                      })),
                      summary: result.conflict_analysis.summary,
                    }
                  : undefined,
                verificationSummary: result.citation_verification?.summary
                  ? {
                      total: result.citation_verification.summary.total,
                      verified: result.citation_verification.summary.verified,
                      partial: result.citation_verification.summary.partial,
                      unverified: result.citation_verification.summary.unverified,
                      not_found: result.citation_verification.summary.not_found,
                      unverifiable: result.citation_verification.summary.unverifiable ?? 0,
                    }
                  : undefined,
                verifiedCitations: result.citation_verification?.verified_citations?.map((c: RawVerifiedCitation) => ({
                  index: c.index,
                  rawText: c.raw_text,
                  caseName: c.case_name,
                  court: c.court,
                  date: c.date,
                  jurisdiction: c.jurisdiction,
                  status: c.status,
                  caseStatus: c.case_status,
                  confidence: c.confidence,
                  sourceUrl: c.source_url,
                  citationCount: c.citation_count,
                  quoteMatch: c.quote_match,
                  matchedSourceIdx: c.matched_source_idx,
                  verificationMethod: c.verification_method,
                })),
                claimVerificationSummary: result.claim_verification?.summary,
                verifiedClaims: result.claim_verification?.verified_claims?.map((c: RawVerifiedClaim) => ({
                  claimText: c.claim_text,
                  citedSources: c.cited_sources,
                  status: c.status,
                  confidence: c.confidence,
                  verificationTier: c.verification_tier,
                  issues: c.issues,
                  sourceExcerpt: c.source_excerpt,
                  requiresReview: c.requires_review,
                })),
                issueAnalysis: result.issue_analysis
                  ? {
                      issues: (result.issue_analysis.issues || []).map((i: RawIssueItem) => ({
                        domain: i.domain,
                        issue: i.issue,
                        legalQuestion: i.legal_question,
                        confidence: i.confidence,
                        keyFacts: i.key_facts || [],
                      })),
                      missingInformation: result.issue_analysis.missing_information || [],
                    }
                  : undefined,
              }
              setMessages((prev) =>
                prev.map((m) => (m.id === userMsg.id ? { ...m, queryId: result.query_id } : m)).concat([aiMsg]),
              )
              setSelectedCitations(citations)
              if (result.conversation_id && !activeConversationId) {
                setActiveConversationId(result.conversation_id)
                loadedConversationRef.current = result.conversation_id
              }
            } else {
              const errorMsg: QueryMessage = {
                id: `msg-${Date.now() + 1}`,
                role: "assistant",
                content: result.error || "Sorry, I couldn't generate an answer. Please try rephrasing your question.",
                timestamp: new Date().toISOString(),
              }
              setMessages((prev) => [...prev, errorMsg])
            }
          },
          onError: (error: Error & { response?: { data?: { detail?: unknown } } }) => {
            if (loadedConversationRef.current !== activeConversationId) return
            const detail = error.response?.data?.detail
            const errorMsg: QueryMessage = {
              id: `msg-${Date.now() + 1}`,
              role: "assistant",
              content: typeof detail === "string" ? detail : error.message || "Could not search this matter.",
              timestamp: new Date().toISOString(),
            }
            setMessages((prev) => [...prev, errorMsg])
          },
        },
      )
    },
    [askQuestion, matter, matterId, activeConversationId],
  )

  const handleClearHistory = useCallback(() => {
    deleteAllQueries.mutate(undefined, {
      onSuccess: () => {
        setMessages([])
        setSelectedCitations([])
        setActiveConversationId(null)
        loadedConversationRef.current = null
      },
    })
  }, [deleteAllQueries])

  const handleDeleteConversation = useCallback(
    (conversationId: string) => {
      deleteConversationMutation.mutate(conversationId, {
        onSuccess: () => {
          if (activeConversationId === conversationId) {
            setActiveConversationId(null)
            loadedConversationRef.current = null
            setMessages([])
            setSelectedCitations([])
          }
        },
      })
    },
    [deleteConversationMutation, activeConversationId],
  )

  const handleDeleteMessage = useCallback(
    (queryId: string) => {
      deleteQueryMutation.mutate(queryId, {
        onSuccess: () => {
          setMessages((prev) => prev.filter((m) => m.queryId !== queryId))
        },
      })
    },
    [deleteQueryMutation],
  )

  if (isLoading) {
    return (
      <AppLayout title="Matter">
        <div className="flex items-center justify-center py-24">
          <Loader2 className="h-6 w-6 animate-spin text-muted" />
          <span className="ml-2 text-muted">Loading matter...</span>
        </div>
      </AppLayout>
    )
  }

  if (isError || !matter) {
    return (
      <AppLayout title="Matter">
        <div className="max-w-2xl mx-auto flex flex-col items-center">
          <ErrorState onRetry={() => refetch()} />
          <Button variant="outline" onClick={() => router.push("/matters")}>
            <ArrowLeft className="h-4 w-4" /> Back to Matters
          </Button>
        </div>
      </AppLayout>
    )
  }

  const statusBadgeVariant = matter.status === "ready" ? "active" : matter.status === "processing" ? "review" : "error"
  const statusLabel =
    matter.status === "ready"
      ? "Ready"
      : matter.status === "processing"
        ? "Processing"
        : matter.status === "cancelled"
          ? "Cancelled"
          : "Error"

  return (
    <AppLayout title={matter.name}>
      {/* Breadcrumb + Header */}
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
        className="mb-8"
      >
        <button
          onClick={() => router.push("/matters")}
          className="flex items-center gap-1 text-sm text-muted hover:text-foreground transition-colors mb-4 cursor-pointer"
        >
          <ArrowLeft className="h-4 w-4" /> Back to Matters
        </button>

        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
          <div className="min-w-0">
            <div className="flex items-center gap-3 flex-wrap">
              <h2 className="text-xl sm:text-2xl font-display font-semibold text-foreground">{matter.name}</h2>
              <Badge variant={statusBadgeVariant}>{statusLabel}</Badge>
            </div>
            <p className="text-xs sm:text-sm text-muted mt-1.5">
              {matter.file_type.toUpperCase()} &middot; {matter.documents_count}{" "}
              {matter.documents_count === 1 ? "document" : "documents"} &middot; {matter.queries_count}{" "}
              {matter.queries_count === 1 ? "query" : "queries"} &middot; Created {formatDate(matter.created_at)}
            </p>
          </div>
        </div>
      </motion.div>

      {/* Processing indicator with real-time progress */}
      {matter.status === "processing" && (
        <div className="mb-6">
          <MultiStageProgress
            progress={progress}
            onCancel={() => cancelProcessing.mutate()}
            isCancelling={cancelProcessing.isPending}
          />
        </div>
      )}

      {/* Tabs */}
      <Tabs defaultValue="ask-ai" className="space-y-6">
        <div className="overflow-x-auto -mx-4 px-4 sm:mx-0 sm:px-0">
          <TabsList className="w-max sm:w-auto">
            <TabsTrigger value="ask-ai">
              <MessageSquare className="h-4 w-4 mr-1.5" />
              <span className="hidden sm:inline">Ask AI</span>
              <span className="sm:hidden">AI</span>
            </TabsTrigger>
            <TabsTrigger value="documents">
              <FileText className="h-4 w-4 mr-1.5" />
              <span className="hidden sm:inline">Documents</span>
              <span className="sm:hidden">Docs</span>
            </TabsTrigger>
          </TabsList>
        </div>

        {/* Ask AI Tab */}
        <TabsContent value="ask-ai">
          <div className="flex flex-col lg:flex-row gap-4 lg:gap-6 h-auto lg:h-[calc(100vh-280px)]">
            {/* Conversation History Sidebar */}
            <div className="hidden lg:flex bg-white rounded-xl border border-border shadow-elevated overflow-hidden">
              <ChatHistory
                conversations={conversations ?? []}
                activeConversationId={activeConversationId}
                onSelect={handleConversationSelect}
                onNewChat={handleNewChat}
                onDelete={handleDeleteConversation}
                isDeleting={deleteConversationMutation.isPending}
                isCollapsed={historyCollapsed}
                onToggleCollapse={() => setHistoryCollapsed((p) => !p)}
                searchQuery={historySearch}
                onSearchChange={setHistorySearch}
              />
            </div>
            <div className="flex-1 min-h-[400px] lg:min-h-0 bg-white rounded-xl border border-border shadow-elevated overflow-hidden">
              <ChatPanel
                messages={messages}
                onSend={handleSendMessage}
                isLoading={askQuestion.isPending}
                onSelectCitation={setSelectedCitations}
                onCitationClick={setChunkPreview}
                onNewChat={handleNewChat}
                onClearHistory={handleClearHistory}
                onDeleteMessage={handleDeleteMessage}
                isClearingHistory={deleteAllQueries.isPending}
                isDeletingMessage={deleteQueryMutation.isPending}
                hasHistory={(conversations?.length ?? 0) > 0 || (queryHistory?.length ?? 0) > 0}
              />
            </div>
            <div className="w-full lg:w-80 bg-white rounded-xl border border-border shadow-elevated p-5 overflow-y-auto max-h-[400px] lg:max-h-none">
              <CitationPanel citations={selectedCitations} onCitationClick={setChunkPreview} />
            </div>
          </div>

          {/* Chunk preview dialog (clickable sources) */}
          <Dialog open={!!chunkPreview} onOpenChange={(open) => !open && setChunkPreview(null)}>
            <DialogContent className="max-w-2xl max-h-[85vh] flex flex-col">
              <DialogHeader>
                <DialogTitle className="text-base">
                  {chunkPreview?.documentName}
                  {chunkPreview != null && (
                    <span className="text-muted-foreground font-normal ml-2">
                      {chunkPreview.pageLabel
                        ? `Page ${chunkPreview.pageLabel}`
                        : chunkPreview.retrievalMethod
                          ? undefined
                          : `Page ${chunkPreview.pageNumber}`}
                      {chunkPreview.section && ` · ${chunkPreview.section}`}
                    </span>
                  )}
                </DialogTitle>
              </DialogHeader>
              <div className="overflow-y-auto flex-1 pr-2 text-[13px] leading-relaxed text-foreground whitespace-pre-wrap border border-border rounded-lg p-4 bg-surface/50">
                {chunkPreview?.content || chunkPreview?.excerpt || "No content."}
              </div>
              {chunkPreview?.retrievalMethod && chunkPreview.url && (
                <a
                  href={chunkPreview.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="self-start text-sm font-medium text-primary underline"
                >
                  Open source document
                </a>
              )}
            </DialogContent>
          </Dialog>
        </TabsContent>

        {/* Documents Tab */}
        <TabsContent value="documents">
          <DocumentTab matterId={matterId} />
        </TabsContent>
      </Tabs>
    </AppLayout>
  )
}
