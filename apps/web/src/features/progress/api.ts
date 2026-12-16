import { API_URL } from "@/lib/api/client"

/** One server-sent event from GET /matters/{id}/progress (not part of the OpenAPI schema). */
export interface ProgressEvent {
  stage: "uploaded" | "chunking" | "embedding" | "ready" | "error"
  step: number
  total_steps: number
  progress: number
  overall_progress: number
  message: string
  current: number
  total: number
  error: string | null
}

export function subscribeMatterProgress(matterId: string): EventSource {
  return new EventSource(`${API_URL}/matters/${matterId}/progress`)
}
