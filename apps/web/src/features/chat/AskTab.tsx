"use client"

import { useState } from "react"
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import ChatHistory from "./ChatHistory"
import ChatPanel from "./ChatPanel"
import CitationPanel from "./CitationPanel"
import type { Citation } from "./types"
import { useChatSession } from "./use-chat-session"

/** Ask questions about a matter: conversations on the left, the chat, and the cited passages on the right. */
export default function AskTab({ matterId }: { matterId: string }) {
  const session = useChatSession(matterId)
  const [preview, setPreview] = useState<Citation | null>(null)
  const [historyCollapsed, setHistoryCollapsed] = useState(false)
  const [historySearch, setHistorySearch] = useState("")

  return (
    <>
      <div className="flex flex-col lg:flex-row gap-4 lg:gap-6 h-auto lg:h-[calc(100vh-280px)]">
        <div className="hidden lg:flex bg-white rounded-xl border border-border shadow-elevated overflow-hidden">
          <ChatHistory
            conversations={session.conversations}
            activeConversationId={session.activeConversationId}
            onSelect={session.selectConversation}
            onNewChat={session.newChat}
            onDelete={session.removeConversation}
            isDeleting={session.isDeletingConversation}
            isCollapsed={historyCollapsed}
            onToggleCollapse={() => setHistoryCollapsed((collapsed) => !collapsed)}
            searchQuery={historySearch}
            onSearchChange={setHistorySearch}
          />
        </div>
        <div className="flex-1 min-h-[400px] lg:min-h-0 bg-white rounded-xl border border-border shadow-elevated overflow-hidden">
          <ChatPanel
            messages={session.messages}
            onSend={session.send}
            isLoading={session.isAsking}
            onSelectCitation={session.setSelectedCitations}
            onCitationClick={setPreview}
            onNewChat={session.newChat}
            onClearHistory={session.clearHistory}
            onDeleteMessage={session.removeMessage}
            isClearingHistory={session.isClearing}
            isDeletingMessage={session.isDeletingMessage}
            hasHistory={session.hasHistory}
          />
        </div>
        <div className="w-full lg:w-80 bg-white rounded-xl border border-border shadow-elevated p-5 overflow-y-auto max-h-[400px] lg:max-h-none">
          <CitationPanel citations={session.selectedCitations} onCitationClick={setPreview} />
        </div>
      </div>

      <Dialog open={!!preview} onOpenChange={(open) => !open && setPreview(null)}>
        <DialogContent className="max-w-2xl max-h-[85vh] flex flex-col">
          <DialogHeader>
            <DialogTitle className="text-base">
              {preview?.documentName}
              {preview && (preview.pageLabel || preview.section) && (
                <span className="text-muted-foreground font-normal ml-2">
                  {preview.pageLabel && `Page ${preview.pageLabel}`}
                  {preview.section && ` · ${preview.section}`}
                </span>
              )}
            </DialogTitle>
          </DialogHeader>
          <div className="overflow-y-auto flex-1 pr-2 text-[13px] leading-relaxed text-foreground whitespace-pre-wrap border border-border rounded-lg p-4 bg-surface/50">
            {preview?.content || preview?.excerpt || "No content."}
          </div>
          {preview?.url && (
            <a
              href={preview.url}
              target="_blank"
              rel="noopener noreferrer"
              className="self-start text-sm font-medium text-primary underline"
            >
              Open source document
            </a>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}
