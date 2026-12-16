"use client"

import { FileText, MessageSquare, BookOpen, Brain, Search, ListChecks, ChevronRight } from "lucide-react"
import { FadeIn } from "./FadeIn"

export default function Platform() {
  const capabilities = [
    {
      icon: MessageSquare,
      title: "AI-Powered Research",
      description:
        "Ask natural language questions across your entire document corpus. Get precise answers with inline citations and confidence scores.",
    },
    {
      icon: FileText,
      title: "Contract Review",
      description:
        "Automated risk analysis identifies high-risk clauses, missing provisions, and compliance gaps across any agreement.",
    },
    {
      icon: Brain,
      title: "Draft Assistant",
      description:
        "Generate legal documents with inline source references. Every assertion traced back to your uploaded authorities.",
    },
    {
      icon: BookOpen,
      title: "Precedent Library",
      description: "Build a firm-wide knowledge base of approved outputs, research memos, and analytical frameworks.",
    },
    {
      icon: Search,
      title: "Document Intelligence",
      description: "Process PDFs, DOCX, and text files with automatic indexing and semantic search.",
    },
    {
      icon: ListChecks,
      title: "Audit Trail",
      description:
        "Complete transparency into every query, response, and citation. Full audit logging for compliance and quality control.",
    },
  ]

  return (
    <section id="platform" className="py-32 px-6">
      <div className="max-w-[1200px] mx-auto">
        <FadeIn>
          <div className="max-w-2xl mb-16">
            <p className="text-[12px] font-medium text-muted uppercase tracking-[0.12em] mb-4">Platform</p>
            <h2 className="font-display text-[2.5rem] md:text-[3rem] text-foreground tracking-tight leading-[1.1]">
              Built for the complexity
              <br />
              of legal work
            </h2>
            <p className="mt-5 text-[16px] text-muted leading-relaxed">
              A comprehensive platform that combines AI research, contract analysis, and document drafting — all with
              verifiable citations.
            </p>
          </div>
        </FadeIn>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {capabilities.map((cap, i) => (
            <FadeIn key={cap.title} delay={i * 0.08}>
              <div className="bg-white rounded-xl border border-border p-8 md:p-9 group hover:shadow-elevated-lg hover:border-border-strong transition-all duration-400">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-surface group-hover:bg-surface-hover transition-colors">
                  <cap.icon className="h-5 w-5 text-foreground" strokeWidth={1.5} />
                </div>
                <h3 className="font-display text-[18px] text-foreground mt-5 mb-3">{cap.title}</h3>
                <p className="text-[14px] text-muted leading-relaxed">{cap.description}</p>
                <div className="mt-6 flex items-center gap-1 text-[13px] font-medium text-foreground opacity-0 group-hover:opacity-100 transition-all duration-300 translate-y-1 group-hover:translate-y-0">
                  Learn more <ChevronRight className="h-3.5 w-3.5" />
                </div>
              </div>
            </FadeIn>
          ))}
        </div>
      </div>
    </section>
  )
}
