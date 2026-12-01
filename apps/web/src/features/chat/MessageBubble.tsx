"use client"

import { useState } from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Loader2, Copy, Check, ChevronDown, ChevronUp, Scale, Trash2, AlertTriangle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import type { Citation, QueryMessage } from "./types"

export function DeleteConfirmInline({
  onConfirm,
  onCancel,
  isDeleting,
}: {
  onConfirm: () => void
  onCancel: () => void
  isDeleting?: boolean
}) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.95 }}
      transition={{ duration: 0.15 }}
      className="flex items-center gap-2 mt-2 p-2 rounded-lg bg-red-50 border border-red-200/60"
    >
      <AlertTriangle className="h-3.5 w-3.5 text-red-500 shrink-0" />
      <span className="text-[11px] text-red-700 flex-1">Delete this Q&A?</span>
      <Button
        variant="ghost"
        size="sm"
        className="h-5 text-[10px] px-1.5 text-muted-foreground hover:text-foreground"
        onClick={onCancel}
      >
        Cancel
      </Button>
      <Button
        size="sm"
        className="h-5 text-[10px] px-2 bg-red-600 hover:bg-red-700 text-white"
        onClick={onConfirm}
        disabled={isDeleting}
      >
        {isDeleting ? <Loader2 className="h-3 w-3 animate-spin" /> : "Delete"}
      </Button>
    </motion.div>
  )
}

// ─── Message Bubble ──────────────────────────────────────────

export function MessageBubble({
  message,
  onViewCitations,
  onCitationClick,
  onDelete,
  isDeletingMessage,
}: {
  message: QueryMessage
  onViewCitations?: (citations: Citation[]) => void
  onCitationClick?: (citation: Citation) => void
  onDelete?: () => void
  isDeletingMessage?: boolean
}) {
  const [copied, setCopied] = useState(false)
  const [showSources, setShowSources] = useState(() => Boolean(message.citations?.length))
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false)
  const isUser = message.role === "user"

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <motion.div
      id={message.queryId ? `msg-${message.queryId}` : undefined}
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
      className={cn("group transition-shadow duration-500", isUser ? "flex justify-end" : "")}
    >
      <div
        className={cn(
          "max-w-[85%] rounded-xl px-4 py-3 relative",
          isUser ? "bg-primary text-primary-foreground" : "bg-white border border-border shadow-sm",
        )}
      >
        {/* Delete button — top-right corner, hover only */}
        {!isUser && onDelete && message.queryId && !showDeleteConfirm && (
          <button
            type="button"
            className="absolute -top-2 -right-2 h-6 w-6 rounded-full bg-white border border-border shadow-sm flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity hover:bg-red-50 hover:border-red-200 hover:text-red-600 text-muted-foreground/50"
            onClick={() => setShowDeleteConfirm(true)}
            title="Delete this Q&A"
          >
            <Trash2 className="h-3 w-3" />
          </button>
        )}
        <div className="flex items-center gap-1.5 mb-2">
          {!isUser && (
            <div className="flex h-5 w-5 items-center justify-center rounded-md bg-surface shrink-0">
              <Scale className="h-3 w-3 text-foreground" />
            </div>
          )}
          <span
            className={cn(
              "text-[10px] font-semibold uppercase tracking-[0.08em]",
              isUser ? "text-white/60" : "text-muted",
            )}
          >
            {isUser ? "You" : "LexIntel"}
          </span>
          <span className={cn("text-[10px]", isUser ? "text-white/35" : "text-muted-foreground")}>
            {new Date(message.timestamp).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" })}
          </span>
        </div>

        <div
          className={cn(
            "text-[14px] leading-relaxed whitespace-pre-wrap",
            isUser ? "text-primary-foreground" : "text-foreground",
          )}
        >
          {message.content}
        </div>

        {!isUser && (
          <div className="mt-3 flex items-center gap-2 border-t border-border pt-3">
            {message.citations && message.citations.length > 0 && (
              <Button
                variant="ghost"
                size="sm"
                className="h-6 text-[11px] text-muted hover:text-foreground px-2"
                onClick={() => {
                  setShowSources(!showSources)
                  if (onViewCitations && message.citations) {
                    onViewCitations(message.citations)
                  }
                }}
              >
                {showSources ? <ChevronUp className="h-3 w-3 mr-1" /> : <ChevronDown className="h-3 w-3 mr-1" />}
                {message.citations.length} sources
              </Button>
            )}
            <Button variant="ghost" size="sm" className="h-6 text-[11px] text-muted ml-auto px-2" onClick={handleCopy}>
              {copied ? <Check className="h-3 w-3 mr-1" /> : <Copy className="h-3 w-3 mr-1" />}
              {copied ? "Copied" : "Copy"}
            </Button>
          </div>
        )}

        {/* Inline delete confirmation */}
        <AnimatePresence>
          {showDeleteConfirm && !isUser && (
            <DeleteConfirmInline
              onConfirm={() => {
                onDelete?.()
                setShowDeleteConfirm(false)
              }}
              onCancel={() => setShowDeleteConfirm(false)}
              isDeleting={isDeletingMessage}
            />
          )}
        </AnimatePresence>

        <AnimatePresence>
          {showSources && message.citations && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.25 }}
              className="mt-2 space-y-1 overflow-hidden"
            >
              {message.citations.map((c, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => onCitationClick?.(c)}
                  className="w-full flex items-center gap-2 rounded-lg bg-surface px-3 py-2 text-[12px] text-left hover:bg-surface-hover transition-colors cursor-pointer border border-transparent hover:border-border"
                >
                  <span className="font-medium text-foreground">
                    {c.marker != null ? `[${c.marker}] ` : ""}
                    {c.documentName}
                  </span>
                  {c.pageLabel && <span className="text-muted">p. {c.pageLabel}</span>}
                  {c.section && <span className="text-muted">&middot; {c.section}</span>}
                </button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  )
}

// ─── Main Chat Panel ─────────────────────────────────────────
