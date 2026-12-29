"use client"

import { FileText, MessageSquare, BookOpen, Brain, Search, ListChecks, ChevronRight } from "lucide-react"
import { FadeIn } from "./FadeIn"

export default function Platform() {
  const capabilities = [
    {
      icon: MessageSquare,
      title: "Ask Your Documents",
      description:
        "Ask questions about a matter in plain language. Answers cite the source page and quote the passage they rely on.",
    },
    {
      icon: FileText,
      title: "Key Details",
      description:
        "Parties, dates, courts, case numbers and more are extracted for each document type, and you can correct any of them.",
    },
    {
      icon: Brain,
      title: "Checked Quotes",
      description:
        "Every quote in an answer is checked against its source. When the documents don't answer a question, LexIntel says so.",
    },
    {
      icon: BookOpen,
      title: "Organized by Matter",
      description: "Keep the files and saved conversations of each matter together, and search one matter at a time.",
    },
    {
      icon: Search,
      title: "Document Intelligence",
      description: "Upload PDF, Word and text files. Scanned pages in English and Hindi are read automatically.",
    },
    {
      icon: ListChecks,
      title: "Find by Detail",
      description: "Filter a matter's documents by type, date and party, and read each one passage by passage.",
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
              Search, key details and answers for the documents in your matters, with sources you can check.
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
