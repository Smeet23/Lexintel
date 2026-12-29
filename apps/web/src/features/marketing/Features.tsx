"use client"

import Link from "next/link"
import { ArrowRight, ArrowUpRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { FadeIn } from "./FadeIn"

export default function Features() {
  const solutions = [
    {
      title: "Litigation",
      description: "Find facts, orders and arguments across the filings and judgments in a matter.",
    },
    {
      title: "Transactional",
      description: "Pull parties, dates and key terms from agreements, and find the clause you need.",
    },
    {
      title: "In-House",
      description: "Streamline work and shift focus to strategy and speed for legal teams.",
    },
    {
      title: "Regulatory",
      description: "Search acts, rules, notifications and circulars, with their numbers and dates extracted.",
    },
    {
      title: "Knowledge Management",
      description: "Keep each matter's documents, details and answers in one place.",
    },
  ]

  return (
    <section id="features" className="py-32 px-6 bg-primary text-white">
      <div className="max-w-[1200px] mx-auto">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-16 items-start">
          <FadeIn direction="right">
            <div>
              <p className="text-[12px] font-medium text-white/40 uppercase tracking-[0.12em] mb-4">Solutions</p>
              <h2 className="font-display text-[2.5rem] md:text-[3rem] text-white tracking-tight leading-[1.1]">
                Purpose-built for
                <br />
                every practice area
              </h2>
              <p className="mt-5 text-[16px] text-white/50 leading-relaxed max-w-md">
                Whether you are litigating, closing deals, or advising on regulatory matters — LexIntel adapts to how
                your team works.
              </p>
              <Link href="/dashboard" className="mt-8 inline-block">
                <Button
                  variant="outline"
                  size="lg"
                  className="text-[14px] bg-transparent border-white/20 text-white hover:bg-white/10 hover:text-white rounded-lg"
                >
                  Explore Platform
                  <ArrowRight className="h-4 w-4 ml-1" />
                </Button>
              </Link>
            </div>
          </FadeIn>

          <FadeIn direction="left" delay={0.15}>
            <div className="space-y-0 border-t border-white/10">
              {solutions.map((s) => (
                <div key={s.title} className="py-6 border-b border-white/10 group cursor-pointer">
                  <div className="flex items-center justify-between">
                    <h3 className="text-[17px] font-medium text-white group-hover:text-white/80 transition-colors">
                      {s.title}
                    </h3>
                    <ArrowUpRight className="h-4 w-4 text-white/30 group-hover:text-white/70 transition-all group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
                  </div>
                  <p className="text-[14px] text-white/40 mt-2 leading-relaxed max-w-md group-hover:text-white/50 transition-colors">
                    {s.description}
                  </p>
                </div>
              ))}
            </div>
          </FadeIn>
        </div>
      </div>
    </section>
  )
}
