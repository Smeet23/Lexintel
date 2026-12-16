import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type { DocumentFilters, DocumentMetadata, MetadataCorrection } from "@/lib/api/types"
import { queryKeys } from "@/lib/query-keys"
import {
  correctDocumentMetadata,
  deleteDocument,
  fetchMatterChunks,
  getDocumentMetadata,
  listDocumentSchemas,
  listMatterDocuments,
  rerunDocumentMetadata,
  retryMatterDocument,
  uploadMatterDocument,
} from "./api"

export function useMatterDocuments(matterId: string) {
  return useQuery({
    queryKey: queryKeys.documents(matterId),
    queryFn: () => listMatterDocuments(matterId),
    enabled: !!matterId,
    refetchInterval: 10_000, // processing status
  })
}

export function useFilteredMatterDocuments(matterId: string, filters: DocumentFilters) {
  return useQuery({
    queryKey: queryKeys.filteredDocuments(matterId, filters),
    queryFn: () => listMatterDocuments(matterId, filters),
    enabled: !!matterId && Object.values(filters).some(Boolean),
  })
}

export function useMatterChunks(matterId: string, documentId?: string) {
  return useQuery({
    queryKey: queryKeys.chunks(matterId, documentId),
    queryFn: () => fetchMatterChunks(matterId, documentId),
    enabled: !!matterId,
    staleTime: 5 * 60 * 1000, // passages only change when a document is re-processed
  })
}

/** Refresh the matters list and everything under each matter: counts, status, documents. */
function useInvalidateMatters() {
  const queryClient = useQueryClient()
  return () => queryClient.invalidateQueries({ queryKey: queryKeys.matters })
}

export function useUploadMatterDocument(matterId: string) {
  const invalidate = useInvalidateMatters()
  return useMutation({
    mutationFn: ({ file, signal }: { file: File; signal?: AbortSignal }) =>
      uploadMatterDocument(matterId, file, signal),
    onSuccess: invalidate,
  })
}

export function useDeleteDocument(matterId: string) {
  const invalidate = useInvalidateMatters()
  return useMutation({
    mutationFn: (documentId: string) => deleteDocument(matterId, documentId),
    onSuccess: invalidate,
  })
}

export function useRetryMatterDocument(matterId: string) {
  const invalidate = useInvalidateMatters()
  return useMutation({
    mutationFn: (documentId: string) => retryMatterDocument(matterId, documentId),
    onSuccess: invalidate,
  })
}

export function useDocumentSchemas() {
  return useQuery({
    queryKey: queryKeys.schemas,
    queryFn: listDocumentSchemas,
    staleTime: Infinity,
  })
}

export function useDocumentMetadata(matterId: string, documentId: string, enabled = true) {
  return useQuery({
    queryKey: queryKeys.metadata(matterId, documentId),
    queryFn: () => getDocumentMetadata(matterId, documentId),
    enabled: !!matterId && !!documentId && enabled,
    refetchInterval: (query) => (query.state.data?.extraction?.status === "running" ? 4000 : false),
  })
}

function useMetadataMutation<T>(matterId: string, documentId: string, fn: (input: T) => Promise<DocumentMetadata>) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSuccess: (data) => {
      queryClient.setQueryData(queryKeys.metadata(matterId, documentId), data)
      queryClient.invalidateQueries({ queryKey: queryKeys.documents(matterId) })
      queryClient.invalidateQueries({ queryKey: queryKeys.allChunks(matterId) })
    },
  })
}

export function useCorrectDocumentMetadata(matterId: string, documentId: string) {
  return useMetadataMutation(matterId, documentId, (correction: MetadataCorrection) =>
    correctDocumentMetadata(matterId, documentId, correction),
  )
}

export function useRerunDocumentMetadata(matterId: string, documentId: string) {
  return useMetadataMutation(matterId, documentId, () => rerunDocumentMetadata(matterId, documentId))
}
