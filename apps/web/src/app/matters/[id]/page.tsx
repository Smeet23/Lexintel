"use client"

import { ArrowLeft, FileText, Loader2, MessageSquare } from "lucide-react"
import { useParams, useRouter } from "next/navigation"
import ErrorState from "@/components/common/ErrorState"
import AppLayout from "@/components/layout/AppLayout"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import AskTab from "@/features/chat/AskTab"
import DocumentTab from "@/features/documents/DocumentTab"
import { useCancelMatterProcessing, useMatter } from "@/features/matters/hooks"
import MatterHeader from "@/features/matters/MatterHeader"
import MultiStageProgress from "@/features/progress/MultiStageProgress"
import { useMatterProgress } from "@/features/progress/use-progress"

export default function MatterWorkspacePage() {
  const matterId = useParams().id as string
  const router = useRouter()
  const { data: matter, isLoading, isError, refetch } = useMatter(matterId)
  const cancelProcessing = useCancelMatterProcessing(matterId)
  const { progress } = useMatterProgress(matterId, matter?.status === "processing")

  if (isLoading) {
    return (
      <AppLayout title="Matter">
        <div className="flex items-center justify-center py-24">
          <Loader2 className="h-6 w-6 animate-spin text-muted" />
          <span className="ml-2 text-muted">Loading matter...</span>
        </div>
      </AppLayout>
    )
  }

  if (isError || !matter) {
    return (
      <AppLayout title="Matter">
        <div className="max-w-2xl mx-auto flex flex-col items-center">
          <ErrorState onRetry={() => refetch()} />
          <Button variant="outline" onClick={() => router.push("/matters")}>
            <ArrowLeft className="h-4 w-4" /> Back to Matters
          </Button>
        </div>
      </AppLayout>
    )
  }

  return (
    <AppLayout title={matter.name}>
      <MatterHeader matter={matter} />

      {matter.status === "processing" && (
        <div className="mb-6">
          <MultiStageProgress
            progress={progress}
            onCancel={() => cancelProcessing.mutate()}
            isCancelling={cancelProcessing.isPending}
          />
        </div>
      )}

      <Tabs defaultValue="ask-ai" className="space-y-6">
        <TabsList>
          <TabsTrigger value="ask-ai">
            <MessageSquare className="h-4 w-4 mr-1.5" />
            Ask AI
          </TabsTrigger>
          <TabsTrigger value="documents">
            <FileText className="h-4 w-4 mr-1.5" />
            Documents
          </TabsTrigger>
        </TabsList>
        <TabsContent value="ask-ai">
          <AskTab matterId={matterId} />
        </TabsContent>
        <TabsContent value="documents">
          <DocumentTab matterId={matterId} />
        </TabsContent>
      </Tabs>
    </AppLayout>
  )
}
