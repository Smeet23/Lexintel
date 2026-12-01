"use client"

import React, { useMemo, useState } from "react"
import { Check, FileSearch, Loader2, Pencil, RefreshCw, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import ErrorState from "@/components/ErrorState"
import { cn } from "@/lib/utils"
import {
  useCorrectDocumentMetadata,
  useDocumentMetadata,
  useDocumentSchemas,
  useRerunDocumentMetadata,
} from "@/hooks/use-matters"
import type { FieldStatus, MetadataFieldDefinition, MetadataValue, SourceSpan } from "@/lib/api-services"

const GROUPS: [string, string][] = [
  ["identity", "Identity"],
  ["court", "Court"],
  ["parties", "Parties"],
  ["dates", "Dates"],
  ["terms", "Terms"],
  ["outcome", "Outcome"],
  ["references", "References"],
]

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

function humanize(value: string) {
  return value.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase())
}

function formatDate(iso: string) {
  const date = new Date(`${iso}T00:00:00`)
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" })
}

function formatOne(field: MetadataFieldDefinition, value: unknown): string {
  if (value === null || value === undefined) return ""
  if (typeof value === "string") {
    if (field.value_type === "date") return formatDate(value)
    if (field.value_type === "label") return humanize(value)
    return value
  }
  if (typeof value === "object") {
    const v = value as Record<string, unknown>
    if ("amount" in v) {
      const amount = Number(v.amount)
      const currency = (v.currency as string) || ""
      const locale = currency === "INR" ? "en-IN" : "en-US"
      return `${currency} ${amount.toLocaleString(locale)}`.trim()
    }
    if ("unit" in v) return `${v.value} ${v.unit}`
    if ("name" in v) return v.role ? `${v.name} (${humanize(String(v.role))})` : String(v.name)
  }
  return JSON.stringify(value)
}

function asList(value: unknown): unknown[] {
  if (value === null || value === undefined) return []
  return Array.isArray(value) ? value : [value]
}

// ---------- editing helpers ----------

function toDraft(field: MetadataFieldDefinition, value: unknown): string {
  const items = asList(value)
  return items
    .map((item) => {
      if (item && typeof item === "object") {
        const v = item as Record<string, unknown>
        if ("amount" in v) return `${v.amount} ${v.currency ?? ""}`.trim()
        if ("unit" in v) return `${v.value} ${v.unit}`
        if ("name" in v) return v.role ? `${v.name} | ${v.role}` : String(v.name)
      }
      return String(item ?? "")
    })
    .join("\n")
}

function fromDraft(field: MetadataFieldDefinition, draft: string): unknown {
  const lines = draft
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
  const parse = (line: string): unknown => {
    switch (field.value_type) {
      case "party": {
        const [name, role] = line.split("|").map((part) => part.trim())
        return { name, role: role || null }
      }
      case "money": {
        const match = line.match(/([\d.,]+)\s*([A-Za-z]{3})?/)
        return { amount: match ? Number(match[1].replace(/,/g, "")) : NaN, currency: match?.[2]?.toUpperCase() ?? null }
      }
      case "duration": {
        const match = line.match(/(\d+)\s*(day|week|month|year)s?/i)
        return { value: match ? Number(match[1]) : NaN, unit: match ? `${match[2].toLowerCase()}s` : "" }
      }
      default:
        return line
    }
  }
  if (field.multiple) return lines.map(parse)
  return lines.length ? parse(lines[0]) : null
}

const EDIT_HINT: Partial<Record<MetadataFieldDefinition["value_type"], string>> = {
  party: "One per line: Name | role",
  money: "e.g. 25000 INR",
  duration: "e.g. 11 months",
}

// ---------- field row ----------

interface FieldRowProps {
  field: MetadataFieldDefinition
  entry?: MetadataValue
  onJump: (span: SourceSpan) => void
  onSave: (value: unknown) => Promise<unknown>
  saving: boolean
}

function FieldRow({ field, entry, onJump, onSave, saving }: FieldRowProps) {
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
