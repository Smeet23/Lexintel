"use client"

import { ChevronRight } from "lucide-react"
import { FadeIn } from "./FadeIn"

export default function Faq() {
  const faqs = [
    {
      q: "How are answers supported?",
      a: "Answers can include references to source documents, page numbers, and confidence scores to help you review the supporting material.",
    },
    {
      q: "Where is my data hosted and processed?",
      a: "Your documents are associated with the matters you add them to. Contact us if you need details about infrastructure or data handling.",
    },
    {
      q: "Does LexIntel train on my data?",
      a: "Data handling depends on the service configuration. Review your applicable terms before adding sensitive documents.",
    },
    {
      q: "What file formats are supported?",
      a: "Available formats depend on the document processing service. Check the upload flow for the formats accepted by your workspace.",
    },
    {
      q: "How does access control work?",
      a: "Workspace access controls are still being developed. Avoid adding documents that require access restrictions until those controls are available.",
    },
  ]

  return (
    <section id="faq" className="py-32 px-6 bg-surface/60">
      <div className="max-w-[800px] mx-auto">
        <FadeIn>
          <p className="text-[12px] font-medium text-muted uppercase tracking-[0.12em] mb-4">Resources</p>
          <h2 className="font-display text-[2.5rem] md:text-[3rem] text-foreground tracking-tight leading-[1.1] mb-14">
            Frequently Asked
            <br />
            Questions
          </h2>
        </FadeIn>

        <div className="space-y-0">
          {faqs.map((faq, i) => (
            <FadeIn key={faq.q} delay={i * 0.06}>
              <details className="group border-b border-border">
                <summary className="flex items-center justify-between py-6 cursor-pointer list-none">
                  <h3 className="text-[16px] font-medium text-foreground pr-8">{faq.q}</h3>
                  <ChevronRight className="h-4 w-4 text-muted shrink-0 transition-transform duration-300 group-open:rotate-90" />
                </summary>
                <p className="text-[14px] text-muted leading-relaxed pb-6 pr-12">{faq.a}</p>
              </details>
            </FadeIn>
          ))}
        </div>
      </div>
    </section>
  )
}
