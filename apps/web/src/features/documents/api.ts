import api, { API_URL } from "@/lib/api/client"
import type {
  Chunk,
  Deleted,
  DocumentFilters,
  DocumentMetadata,
  DocumentSchema,
  MatterDocument,
  MetadataCorrection,
} from "@/lib/api/types"

export async function listMatterDocuments(matterId: string, filters?: DocumentFilters): Promise<MatterDocument[]> {
  const params = Object.fromEntries(Object.entries(filters ?? {}).filter(([, value]) => value))
  const { data } = await api.get<MatterDocument[]>(`/matters/${matterId}/documents`, { params })
  return data
}

export async function uploadMatterDocument(
  matterId: string,
  file: File,
  signal?: AbortSignal,
): Promise<MatterDocument> {
  const formData = new FormData()
  formData.append("file", file)
  const { data } = await api.post<MatterDocument>(`/matters/${matterId}/documents`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
  })
  return data
}

export async function retryMatterDocument(matterId: string, documentId: string): Promise<MatterDocument> {
  const { data } = await api.post<MatterDocument>(`/matters/${matterId}/documents/${documentId}/retry`)
  return data
}

export async function deleteDocument(matterId: string, documentId: string): Promise<Deleted> {
  const { data } = await api.delete<Deleted>(`/matters/${matterId}/documents/${documentId}`)
  return data
}

export async function fetchMatterChunks(matterId: string, documentId?: string): Promise<Chunk[]> {
  const params = documentId ? { document_id: documentId } : {}
  const { data } = await api.get<Chunk[]>(`/matters/${matterId}/chunks`, { params })
  return data
}

export function documentDownloadUrl(matterId: string, documentId: string): string {
  return `${API_URL}/matters/${matterId}/documents/${documentId}/download`
}

/** The original, or the rendered PDF for Word documents. */
export function documentPreviewUrl(matterId: string, documentId: string): string {
  return `${API_URL}/matters/${matterId}/documents/${documentId}/preview`
}

export async function listDocumentSchemas(): Promise<DocumentSchema[]> {
  const { data } = await api.get<DocumentSchema[]>("/schemas")
  return data
}

export async function getDocumentMetadata(matterId: string, documentId: string): Promise<DocumentMetadata> {
  const { data } = await api.get<DocumentMetadata>(`/matters/${matterId}/documents/${documentId}/metadata`)
  return data
}

export async function correctDocumentMetadata(
  matterId: string,
  documentId: string,
  correction: MetadataCorrection,
): Promise<DocumentMetadata> {
  const { data } = await api.patch<DocumentMetadata>(
    `/matters/${matterId}/documents/${documentId}/metadata`,
    correction,
  )
  return data
}

export async function rerunDocumentMetadata(matterId: string, documentId: string): Promise<DocumentMetadata> {
  const { data } = await api.post<DocumentMetadata>(`/matters/${matterId}/documents/${documentId}/metadata/rerun`)
  return data
}
