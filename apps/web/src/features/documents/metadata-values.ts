import type { FieldDefinition } from "@/lib/api/types"

export function humanize(value: string) {
  return value.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase())
}

export function formatDate(iso: string) {
  const date = new Date(`${iso}T00:00:00`)
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" })
}

export function formatOne(field: FieldDefinition, value: unknown): string {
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

export function asList(value: unknown): unknown[] {
  if (value === null || value === undefined) return []
  return Array.isArray(value) ? value : [value]
}

// ---------- editing helpers ----------

export function toDraft(field: FieldDefinition, value: unknown): string {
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

export function fromDraft(field: FieldDefinition, draft: string): unknown {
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
