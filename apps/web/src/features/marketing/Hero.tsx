"use client"

import { useRef } from "react"
import Link from "next/link"
import { motion, useScroll, useTransform } from "framer-motion"
import { ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ease } from "./FadeIn"

export default function Hero() {
  const ref = useRef(null)
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start start", "end start"],
  })
  const y = useTransform(scrollYProgress, [0, 1], [0, 100])
  const opacity = useTransform(scrollYProgress, [0, 0.8], [1, 0])

  return (
    <section ref={ref} className="relative pt-40 pb-28 px-6 overflow-hidden">
      {/* Ambient gradient background */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute top-[-20%] right-[-10%] w-[700px] h-[700px] rounded-full bg-gradient-to-br from-surface via-surface-hover to-transparent blur-[100px] opacity-80" />
        <div className="absolute bottom-[-10%] left-[-5%] w-[500px] h-[500px] rounded-full bg-surface blur-[120px] opacity-50" />
        {/* Subtle grid pattern */}
        <div className="absolute inset-0 opacity-[0.03] grid-pattern-light" />
      </div>

      <motion.div style={{ y, opacity }} className="max-w-[1200px] mx-auto relative">
        <div className="max-w-3xl">
          <motion.p
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1, ease }}
            className="text-[13px] font-medium text-muted uppercase tracking-[0.12em] mb-6"
          >
            Legal Intelligence Platform
          </motion.p>
          <motion.h1
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.2, ease }}
            className="font-display text-[3.5rem] md:text-[4.5rem] lg:text-[5.5rem] leading-[1.02] tracking-tight text-foreground"
          >
            Engineered for
            <br />
            <span className="text-gradient">Every Task</span>
          </motion.h1>
          <motion.p
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.4, ease }}
            className="mt-8 text-[18px] md:text-[20px] text-muted leading-relaxed max-w-xl"
          >
            Every answer backed by source documents, page numbers, and confidence scores.
          </motion.p>
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.55, ease }}
            className="mt-10 flex flex-col sm:flex-row gap-4"
          >
            <Link href="/dashboard">
              <Button size="lg" className="text-[15px] h-12 px-8 rounded-lg group">
                Enter Platform
                <ArrowRight className="h-4 w-4 ml-1 transition-transform group-hover:translate-x-0.5" />
              </Button>
            </Link>
            <a href="#platform">
              <Button variant="outline" size="lg" className="text-[15px] h-12 px-8 rounded-lg">
                Learn More
              </Button>
            </a>
          </motion.div>
        </div>
      </motion.div>
    </section>
  )
}
