"use client"

import { useMemo, useState } from "react"
import { Check, FileSearch, Loader2, Pencil, RefreshCw } from "lucide-react"
import { Button } from "@/components/ui/button"
import ErrorState from "@/components/common/ErrorState"
import { cn } from "@/lib/utils"
import { useCorrectDocumentMetadata, useDocumentMetadata, useDocumentSchemas, useRerunDocumentMetadata } from "./hooks"
import type { SourceSpan } from "@/lib/api/types"
import { humanize } from "./metadata-values"
import { FieldRow } from "./FieldRow"

const GROUPS: [string, string][] = [
  ["identity", "Identity"],
  ["court", "Court"],
  ["parties", "Parties"],
  ["dates", "Dates"],
  ["terms", "Terms"],
  ["outcome", "Outcome"],
  ["references", "References"],
]

// ---------- field row ----------

interface DocumentDetailsProps {
  matterId: string
  documentId: string
  onJumpToEvidence: (span: SourceSpan) => void
}

export default function DocumentDetails({ matterId, documentId, onJumpToEvidence }: DocumentDetailsProps) {
  const { data, isLoading, isError, refetch } = useDocumentMetadata(matterId, documentId)
  const { data: schemas } = useDocumentSchemas()
  const correct = useCorrectDocumentMetadata(matterId, documentId)
  const rerun = useRerunDocumentMetadata(matterId, documentId)
  const [showEmpty, setShowEmpty] = useState(false)
  const [editingType, setEditingType] = useState(false)
  const [typeDraft, setTypeDraft] = useState("")
  const [subtypeDraft, setSubtypeDraft] = useState("")

  const groups = useMemo(() => {
    if (!data) return []
    return GROUPS.map(([key, label]) => {
      const fields = data.fields.filter((field) => field.group === key && field.key !== "language")
      const visible = showEmpty
        ? fields
        : fields.filter((field) => {
            const entry = data.values[field.key]
            return entry && entry.status !== "not_found"
          })
      return { key, label, fields: visible, hidden: fields.length - visible.length }
    }).filter((group) => group.fields.length > 0 || group.hidden > 0)
  }, [data, showEmpty])

  if (isLoading) {
    return (
      <div className="flex-1 flex items-center justify-center py-16">
        <Loader2 className="h-5 w-5 animate-spin text-muted mr-2" />
        <span className="text-sm text-muted">Loading details…</span>
      </div>
    )
  }
  if (isError || !data) {
    return <ErrorState onRetry={() => refetch()} className="flex-1" />
  }

  const schemaLabel = (key: string) => schemas?.find((schema) => schema.key === key)?.label ?? humanize(key)
  const classification = data.classification
  const method = classification?.method ?? "rule"
  const extraction = data.extraction
  const running = extraction?.status === "running" || rerun.isPending
  const hiddenTotal = groups.reduce((sum, group) => sum + group.hidden, 0)
  const typeOptions = schemas ?? []
  const subtypeOptions = typeOptions.find((schema) => schema.key === typeDraft)?.subtypes ?? []

  const saveType = async () => {
    await correct.mutateAsync({ type: typeDraft, subtype: subtypeDraft || null })
    setEditingType(false)
  }

  return (
    <div className="flex-1 overflow-y-auto">
      {/* Classification header */}
      <div className="px-4 py-3 border-b border-border bg-white">
        {editingType ? (
          <div className="flex flex-wrap items-end gap-2">
            <label className="text-xs text-muted">
              Type
              <select
                className="mt-1 block h-8 rounded-lg border border-input bg-white px-2 text-[13px] text-foreground"
                value={typeDraft}
                onChange={(e) => {
                  setTypeDraft(e.target.value)
                  setSubtypeDraft("")
                }}
              >
                {typeOptions.map((schema) => (
                  <option key={schema.key} value={schema.key}>
                    {schema.label}
                  </option>
                ))}
              </select>
            </label>
            {subtypeOptions.length > 0 && (
              <label className="text-xs text-muted">
                Subtype
                <select
                  className="mt-1 block h-8 rounded-lg border border-input bg-white px-2 text-[13px] text-foreground"
                  value={subtypeDraft}
                  onChange={(e) => setSubtypeDraft(e.target.value)}
                >
                  <option value="">None</option>
                  {subtypeOptions.map((subtype) => (
                    <option key={subtype} value={subtype}>
                      {humanize(subtype)}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <Button size="sm" onClick={saveType} disabled={correct.isPending}>
              {correct.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
              Save type
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setEditingType(false)} disabled={correct.isPending}>
              Cancel
            </Button>
            {typeDraft !== data.type && (
              <p className="basis-full text-[11px] text-muted">
                Changing the type rebuilds the document’s sections and re-indexes its passages.
              </p>
            )}
            {correct.isError && (
              <p className="basis-full text-xs text-red-600" role="alert">
                Could not change the type.
              </p>
            )}
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-semibold text-foreground">{schemaLabel(data.type)}</span>
            {data.subtype && <span className="text-xs text-muted">· {humanize(data.subtype)}</span>}
            <span
              className={cn(
                "text-[10px] px-1.5 py-0.5 rounded border",
                method === "user"
                  ? "bg-foreground text-white border-foreground"
                  : "bg-surface text-muted border-border",
              )}
            >
              {method === "user"
                ? "Corrected"
                : method === "model"
                  ? "Detected by model"
                  : classification?.confident
                    ? "Detected"
                    : "Low confidence"}
            </span>
            {classification?.evidence?.[0] && (
              <button
                type="button"
                onClick={() => onJumpToEvidence(classification.evidence[0])}
                className="text-[11px] text-muted hover:text-foreground underline-offset-2 hover:underline cursor-pointer"
                title={classification.evidence[0].text}
              >
                why?
              </button>
            )}
            <div className="ml-auto flex items-center gap-1">
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  setTypeDraft(data.type)
                  setSubtypeDraft(data.subtype ?? "")
                  setEditingType(true)
                }}
              >
                <Pencil className="h-3.5 w-3.5" /> Change type
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={() => rerun.mutate()}
                disabled={running}
                title="Ask the model to fill fields again. Corrected fields are kept."
              >
                {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                {running ? "Extracting…" : "Re-extract"}
              </Button>
            </div>
          </div>
        )}
        <p className="mt-1.5 text-[11px] text-muted-foreground" role="status">
          {running
            ? "Reading the document with the model. Values update when it finishes."
            : extraction?.status === "partial"
              ? "Only rule-based fields are available: the extraction model could not be reached."
              : extraction?.status === "rules"
                ? "Rule-based fields only. Re-extract to fill the rest with the model."
                : extraction?.model
                  ? "Every value links to the text it was read from."
                  : null}
        </p>
        {rerun.isError && (
          <p className="mt-1 text-xs text-red-600" role="alert">
            Could not start extraction.
          </p>
        )}
      </div>

      {/* Field groups */}
      {groups.length === 0 ? (
        <div className="flex flex-col items-center justify-center gap-2 py-12 text-center px-6">
          <FileSearch className="h-6 w-6 text-muted" />
          <p className="text-sm text-foreground">No details found yet</p>
          <p className="text-xs text-muted">Re-extract, or show empty fields to fill them in yourself.</p>
        </div>
      ) : (
        groups.map(
          (group) =>
            group.fields.length > 0 && (
              <section key={group.key} aria-labelledby={`group-${group.key}`}>
                <h3
                  id={`group-${group.key}`}
                  className="px-4 pt-3 pb-1 font-sans text-[10px] font-semibold text-muted uppercase tracking-wider bg-surface/50 border-b border-border/60"
                >
                  {group.label}
                </h3>
                {group.fields.map((field) => (
                  <FieldRow
                    key={field.key}
                    field={field}
                    entry={data.values[field.key]}
                    onJump={onJumpToEvidence}
                    saving={correct.isPending}
                    onSave={(value) => correct.mutateAsync({ fields: { [field.key]: value } })}
                  />
                ))}
              </section>
            ),
        )
      )}
      {(hiddenTotal > 0 || showEmpty) && (
        <div className="px-4 py-3">
          <button
            type="button"
            onClick={() => setShowEmpty((v) => !v)}
            className="text-xs text-muted hover:text-foreground underline-offset-2 hover:underline cursor-pointer"
          >
            {showEmpty ? "Hide empty fields" : `Show ${hiddenTotal} empty field${hiddenTotal === 1 ? "" : "s"}`}
          </button>
        </div>
      )}
    </div>
  )
}
