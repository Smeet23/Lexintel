import api from "@/lib/api/client"
import type { CancelResult, CreatedMatter, Deleted, Matter } from "@/lib/api/types"

export async function listMatters(): Promise<Matter[]> {
  const { data } = await api.get<Matter[]>("/matters")
  return data
}

export async function getMatter(id: string): Promise<Matter> {
  const { data } = await api.get<Matter>(`/matters/${id}`)
  return data
}

export async function createMatter(name: string, files: File[], signal?: AbortSignal): Promise<CreatedMatter> {
  const formData = new FormData()
  formData.append("name", name)
  for (const file of files) {
    formData.append("files", file)
  }
  const { data } = await api.post<CreatedMatter>("/matters", formData, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
  })
  return data
}

export async function deleteMatter(id: string): Promise<Deleted> {
  const { data } = await api.delete<Deleted>(`/matters/${id}`)
  return data
}

export async function cancelMatterProcessing(matterId: string): Promise<CancelResult> {
  const { data } = await api.post<CancelResult>(`/matters/${matterId}/cancel`)
  return data
}
