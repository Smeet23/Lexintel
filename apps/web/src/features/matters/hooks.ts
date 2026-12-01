import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { queryKeys } from "@/lib/query-keys"
import { cancelMatterProcessing, createMatter, deleteMatter, getMatter, listMatters } from "./api"

export function useMatters() {
  return useQuery({
    queryKey: queryKeys.matters,
    queryFn: listMatters,
    refetchInterval: 10_000, // status changes while documents are processed
  })
}

export function useMatter(matterId: string) {
  return useQuery({
    queryKey: queryKeys.matter(matterId),
    queryFn: () => getMatter(matterId),
    enabled: !!matterId,
  })
}

export function useCreateMatter() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ name, files, signal }: { name: string; files: File[]; signal?: AbortSignal }) =>
      createMatter(name, files, signal),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.matters }),
  })
}

export function useDeleteMatter() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (matterId: string) => deleteMatter(matterId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.matters }),
  })
}

export function useCancelMatterProcessing(matterId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => cancelMatterProcessing(matterId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: queryKeys.matters }),
  })
}
