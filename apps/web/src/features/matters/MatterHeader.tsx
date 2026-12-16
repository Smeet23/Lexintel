"use client"

import { motion } from "framer-motion"
import { ArrowLeft } from "lucide-react"
import { useRouter } from "next/navigation"
import { Badge } from "@/components/ui/badge"
import type { Matter } from "@/lib/api/types"
import { formatDate } from "@/lib/utils"

const STATUS = {
  ready: { label: "Ready", variant: "active" },
  processing: { label: "Processing", variant: "review" },
  cancelled: { label: "Cancelled", variant: "error" },
  error: { label: "Error", variant: "error" },
} as const

const plural = (count: number, word: string) => `${count} ${count === 1 ? word : `${word}s`}`

export default function MatterHeader({ matter }: { matter: Matter }) {
  const router = useRouter()
  const status = STATUS[matter.status]
  return (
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
      <div className="min-w-0">
        <div className="flex items-center gap-3 flex-wrap">
          <h2 className="text-xl sm:text-2xl font-display font-semibold text-foreground">{matter.name}</h2>
          <Badge variant={status.variant}>{status.label}</Badge>
        </div>
        <p className="text-xs sm:text-sm text-muted mt-1.5">
          {matter.file_type.toUpperCase()} &middot; {plural(matter.documents_count, "document")} &middot;{" "}
          {matter.queries_count === 1 ? "1 query" : `${matter.queries_count} queries`} &middot; Created{" "}
          {formatDate(matter.created_at)}
        </p>
      </div>
    </motion.div>
  )
}
