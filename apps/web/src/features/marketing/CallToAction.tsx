"use client"

import Link from "next/link"
import { ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { FadeIn } from "./FadeIn"

export default function CallToAction() {
  return (
    <section className="py-32 px-6 bg-primary relative overflow-hidden">
      {/* Ambient glow */}
      <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[400px] rounded-full bg-white/[0.03] blur-[100px]" />

      <div className="max-w-[800px] mx-auto text-center relative">
        <FadeIn>
          <h2 className="font-display text-[2.5rem] md:text-[3.5rem] text-white tracking-tight leading-[1.08]">
            Ready to transform
            <br />
            your legal workflow?
          </h2>
          <p className="mt-6 text-[17px] text-white/40 leading-relaxed max-w-md mx-auto">
            Explore a workspace for searching, reviewing, and working with legal documents.
          </p>
          <div className="mt-10 flex flex-col sm:flex-row gap-4 justify-center">
            <Link href="/dashboard">
              <Button
                size="lg"
                className="bg-white text-foreground hover:bg-white/90 text-[15px] h-12 px-8 rounded-lg group"
              >
                Enter Platform
                <ArrowRight className="h-4 w-4 ml-1 transition-transform group-hover:translate-x-0.5" />
              </Button>
            </Link>
            <Button
              variant="outline"
              size="lg"
              className="bg-transparent border-white/20 text-white hover:bg-white/10 hover:text-white text-[15px] h-12 px-8 rounded-lg"
            >
              Request a Demo
            </Button>
          </div>
        </FadeIn>
      </div>
    </section>
  )
}
