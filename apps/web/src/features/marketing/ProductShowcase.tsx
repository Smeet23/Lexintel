"use client"

import { Scale, FileText, MessageSquare, Shield, BookOpen, Search, Home, Send, Paperclip, Settings } from "lucide-react"
import { FadeIn } from "./FadeIn"

export default function ProductShowcase() {
  return (
    <section className="px-6 pb-24 -mt-4">
      <div className="max-w-[1200px] mx-auto">
        <div className="grid grid-cols-1 lg:grid-cols-[380px_1fr] gap-12 items-start">
          <FadeIn delay={0.1}>
            <div className="pt-8">
              <p className="text-[15px] text-muted leading-relaxed">
                LexIntel helps you search, review, and work with your legal documents.
              </p>
            </div>
          </FadeIn>

          <FadeIn delay={0.2}>
            <div className="bg-white rounded-xl border border-border shadow-elevated-lg overflow-hidden transition-shadow duration-500 hover:shadow-glow">
              <div className="flex h-[520px]">
                {/* Sidebar */}
                <div className="w-[190px] bg-surface/80 border-r border-border p-4 hidden md:flex flex-col">
                  <div className="flex items-center gap-2 mb-6">
                    <div className="flex h-6 w-6 items-center justify-center rounded-md bg-foreground">
                      <Scale className="h-3 w-3 text-primary-foreground" />
                    </div>
                    <span className="font-display text-[15px] text-foreground">LexIntel</span>
                  </div>

                  <nav className="space-y-1 text-[13px]">
                    <div className="flex items-center gap-2.5 px-2.5 py-2 rounded-md bg-white text-foreground font-medium shadow-sm">
                      <Home className="h-4 w-4" /> Dashboard
                    </div>
                    {[
                      { icon: FileText, label: "Matters" },
                      { icon: BookOpen, label: "Precedents" },
                      { icon: Search, label: "Team" },
                      { icon: Settings, label: "Settings" },
                    ].map((item) => (
                      <div key={item.label} className="flex items-center gap-2.5 px-2.5 py-2 rounded-md text-muted">
                        <item.icon className="h-4 w-4" /> {item.label}
                      </div>
                    ))}
                  </nav>

                  <div className="mt-6 pt-4 border-t border-border">
                    <p className="text-[10px] font-medium text-muted/50 uppercase tracking-[0.1em] px-2.5 mb-2">
                      Recent Matters
                    </p>
                    <div className="space-y-1.5 text-[12px] text-muted pl-2.5">
                      <p className="truncate">Acme vs Global Corp</p>
                      <p className="truncate">Smith Estate Planning</p>
                      <p className="truncate">TechStart IP Review</p>
                      <p className="truncate">Nordic Data Privacy</p>
                    </div>
                  </div>
                </div>

                {/* Main content area */}
                <div className="flex-1 flex flex-col items-center justify-center p-8 bg-white">
                  <h2 className="font-display text-[28px] text-foreground mb-4">LexIntel</h2>
                  <div className="flex items-center gap-4 mb-10">
                    {[
                      { icon: MessageSquare, label: "Ask AI" },
                      { icon: FileText, label: "Draft document" },
                      { icon: Shield, label: "Review contract" },
                    ].map((item) => (
                      <button
                        key={item.label}
                        className="flex items-center gap-1.5 text-[13px] text-muted hover:text-foreground transition-colors"
                      >
                        <item.icon className="h-3.5 w-3.5" /> {item.label}
                      </button>
                    ))}
                  </div>

                  <div className="w-full max-w-xl">
                    <div className="border border-border rounded-xl bg-white shadow-elevated">
                      <div className="px-4 py-4">
                        <p className="text-[14px] text-muted/50">Ask a question about your documents...</p>
                      </div>
                      <div className="flex items-center gap-3 px-4 py-3 border-t border-border">
                        <button className="flex items-center gap-1.5 text-[12px] text-muted">
                          <Paperclip className="h-3.5 w-3.5" /> Upload files
                        </button>
                        <button className="flex items-center gap-1.5 text-[12px] text-muted">
                          <BookOpen className="h-3.5 w-3.5" /> Citations
                        </button>
                        <div className="ml-auto">
                          <button className="h-7 w-7 rounded-md bg-foreground flex items-center justify-center text-white">
                            <Send className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>

                    <p className="text-center text-[11px] text-muted/50 mt-3">
                      Every answer includes source citations and confidence scores
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </FadeIn>
        </div>
      </div>
    </section>
  )
}
