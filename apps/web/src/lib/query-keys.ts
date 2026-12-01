import type { DocumentFilters } from "@/lib/api/types"

/** React Query cache keys. Everything about a matter sits under ["matters", id] so it can be refreshed together. */
export const queryKeys = {
  matters: ["matters"] as const,
  matter: (matterId: string) => ["matters", matterId] as const,
  documents: (matterId: string) => ["matters", matterId, "documents"] as const,
  filteredDocuments: (matterId: string, filters: DocumentFilters) =>
    ["matters", matterId, "documents", "filtered", filters] as const,
  metadata: (matterId: string, documentId: string) =>
    ["matters", matterId, "documents", documentId, "metadata"] as const,
  chunks: (matterId: string, documentId?: string) => ["matters", matterId, "chunks", documentId ?? "all"] as const,
  allChunks: (matterId: string) => ["matters", matterId, "chunks"] as const,
  queries: (matterId: string) => ["matters", matterId, "queries"] as const,
  conversations: (matterId: string) => ["matters", matterId, "conversations"] as const,
  schemas: ["document-schemas"] as const,
}
