"use client"

import { useState } from "react"
import { Check, Loader2, Pencil, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import type { FieldDefinition, FieldStatus, MetadataValue, SourceSpan } from "@/lib/api/types"
import { humanize, formatOne, asList, toDraft, fromDraft } from "./metadata-values"

const STATUS_LABEL: Partial<Record<FieldStatus, string>> = {
  not_found: "Not in document",
  ambiguous: "Ambiguous",
  conflicting: "Check: sources disagree",
  conditional: "Conditional",
  unreadable: "Page unreadable",
  not_applicable: "Not applicable",
}

const METHOD_LABEL: Record<string, string> = {
  rule: "Rule",
  "rule+model": "Rule + model",
  model: "Model",
  user: "Corrected",
  derived: "Derived",
  detected: "Detected",
  recognized_court: "Rule",
}

const EDIT_HINT: Partial<Record<FieldDefinition["value_type"], string>> = {
  party: "One per line: Name | role",
  money: "e.g. 25000 INR",
  duration: "e.g. 11 months",
}

export interface FieldRowProps {
  field: FieldDefinition
  entry?: MetadataValue
  onJump: (span: SourceSpan) => void
  onSave: (value: unknown) => Promise<unknown>
  saving: boolean
}

export function FieldRow({ field, entry, onJump, onSave, saving }: FieldRowProps) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState("")
  const [error, setError] = useState<string | null>(null)
  const found = entry && (entry.status === "found" || entry.status === "conflicting")
  const values = found ? asList(entry.value) : []
  const sources = entry?.sources ?? []

  const start = () => {
    setDraft(toDraft(field, found ? entry?.value : null))
    setError(null)
    setEditing(true)
  }
  const save = async () => {
    try {
      await onSave(fromDraft(field, draft))
      setEditing(false)
    } catch (err: unknown) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail
      setError(typeof detail === "string" ? detail : "Could not save this value.")
    }
  }

  return (
    <div className="group grid grid-cols-[minmax(110px,34%)_1fr] gap-3 px-4 py-2.5 border-b border-border/60 last:border-b-0">
      <div className="min-w-0">
        <p className="text-xs font-medium text-foreground" title={field.description}>
          {field.label}
        </p>
        {entry?.method && METHOD_LABEL[entry.method] && (
          <p className="text-[10px] text-muted-foreground mt-0.5">{METHOD_LABEL[entry.method]}</p>
        )}
      </div>
      <div className="min-w-0">
        {editing ? (
          <div className="space-y-1.5">
            {field.value_type === "label" ? (
              <select
                className="h-8 w-full rounded-lg border border-input bg-white px-2 text-[13px]"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                aria-label={field.label}
              >
                <option value="">Not stated</option>
                {field.choices.map((choice) => (
                  <option key={choice} value={choice}>
                    {humanize(choice)}
                  </option>
                ))}
              </select>
            ) : field.value_type === "date" && !field.multiple ? (
              <Input
                type="date"
                className="h-8"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                aria-label={field.label}
              />
            ) : field.multiple ? (
              <textarea
                className="w-full min-h-[72px] rounded-lg border border-input bg-white px-3 py-2 text-[13px] focus:outline-none focus:ring-2 focus:ring-foreground/10"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={EDIT_HINT[field.value_type] ?? "One per line"}
                aria-label={field.label}
              />
            ) : (
              <Input
                className="h-8"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={EDIT_HINT[field.value_type]}
                aria-label={field.label}
              />
            )}
            {error && (
              <p className="text-xs text-red-600" role="alert">
                {error}
              </p>
            )}
            <div className="flex gap-1.5">
              <Button size="sm" onClick={save} disabled={saving}>
                {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
                Save
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setEditing(false)} disabled={saving}>
                <X className="h-3.5 w-3.5" /> Cancel
              </Button>
            </div>
          </div>
        ) : (
          <div className="flex items-start gap-2">
            <div className="min-w-0 flex-1">
              {values.length > 0 ? (
                <ul className="space-y-1">
                  {values.map((value, index) => {
                    const span = sources[index] ?? (values.length === 1 ? sources[0] : undefined)
                    return (
                      <li key={index} className="text-[13px] text-foreground leading-snug break-words">
                        {formatOne(field, value)}
                        {span && (
                          <button
                            type="button"
                            onClick={() => onJump(span)}
                            className="ml-1.5 inline-flex items-center gap-0.5 text-[11px] text-muted hover:text-foreground underline-offset-2 hover:underline cursor-pointer"
                            title={span.text}
                          >
                            p.{span.page_number}
                          </button>
                        )}
                      </li>
                    )
                  })}
                </ul>
              ) : (
                <p className="text-[13px] text-muted-foreground">
                  {entry ? (STATUS_LABEL[entry.status] ?? "—") : "Not extracted yet"}
                </p>
              )}
              {entry?.status === "conflicting" && entry.candidates && (
                <p className="mt-1 text-[11px] text-amber-700">
                  Also found:{" "}
                  {entry.candidates
                    .slice(1)
                    .map((c) => formatOne(field, c))
                    .join("; ")}
                </p>
              )}
              {entry?.status === "ambiguous" && entry.candidates && entry.candidates.length > 0 && (
                <p className="mt-1 text-[11px] text-amber-700">
                  Candidates: {entry.candidates.map((c) => formatOne(field, c)).join("; ")}
                </p>
              )}
              {entry?.status === "ambiguous" && !entry.candidates?.length && sources.length > 0 && (
                <button
                  type="button"
                  onClick={() => onJump(sources[0])}
                  className="mt-1 text-[11px] text-amber-700 underline-offset-2 hover:underline cursor-pointer"
                >
                  See p.{sources[0].page_number}
                </button>
              )}
              {entry?.method === "user" && entry.previous && (
                <p className="mt-1 text-[11px] text-muted-foreground">
                  Was:{" "}
                  {asList(entry.previous.value)
                    .map((v) => formatOne(field, v))
                    .join("; ") || "not found"}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={start}
              className="h-6 w-6 shrink-0 inline-flex items-center justify-center rounded-md text-muted opacity-0 group-hover:opacity-100 focus:opacity-100 hover:bg-surface hover:text-foreground transition-opacity cursor-pointer"
              aria-label={`Edit ${field.label}`}
            >
              <Pencil className="h-3 w-3" />
            </button>
          </div>
        )}
      </div>
    </div>
  )
}

// ---------- panel ----------
