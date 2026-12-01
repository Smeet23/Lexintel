"use client"

import { Lock } from "lucide-react"
import { FadeIn } from "./FadeIn"

export default function Security() {
  const features = [
    {
      icon: Lock,
      title: "Matter-scoped documents",
      description: "Your documents stay scoped to your matters.",
    },
  ]

  return (
    <section id="security" className="py-32 px-6">
      <div className="max-w-[1200px] mx-auto">
        <FadeIn>
          <div className="max-w-2xl mb-16">
            <p className="text-[12px] font-medium text-muted uppercase tracking-[0.12em] mb-4">Security</p>
            <h2 className="font-display text-[2.5rem] md:text-[3rem] text-foreground tracking-tight leading-[1.1]">
              Designed for
              <br />
              Sensitive Matters
            </h2>
          </div>
        </FadeIn>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {features.map((f, i) => (
            <FadeIn key={f.title} delay={i * 0.1}>
              <div className="bg-white border border-border rounded-xl p-8 hover:shadow-elevated-lg hover:border-border-strong transition-all duration-400 group">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-surface group-hover:bg-surface-hover transition-colors">
                  <f.icon className="h-5 w-5 text-foreground" strokeWidth={1.5} />
                </div>
                <h3 className="font-display text-[18px] text-foreground mt-5 mb-2">{f.title}</h3>
                <p className="text-[14px] text-muted leading-relaxed">{f.description}</p>
              </div>
            </FadeIn>
          ))}
        </div>
      </div>
    </section>
  )
}
