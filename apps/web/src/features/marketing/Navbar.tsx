"use client"

import { useState, useEffect } from "react"
import Link from "next/link"
import { motion } from "framer-motion"
import { Scale, Menu, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ease } from "./FadeIn"

export default function Navbar() {
  const [scrolled, setScrolled] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20)
    window.addEventListener("scroll", onScroll)
    return () => window.removeEventListener("scroll", onScroll)
  }, [])

  return (
    <motion.header
      initial={{ y: -20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.6, ease }}
      className={`fixed top-0 left-0 right-0 z-50 transition-all duration-500 ${
        scrolled ? "glass border-b border-border/60 shadow-elevated" : "bg-transparent"
      }`}
    >
      <nav className="max-w-[1200px] mx-auto flex items-center justify-between px-6 h-16">
        <Link href="/" className="flex items-center gap-2.5 group">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-foreground transition-transform duration-300 group-hover:scale-105">
            <Scale className="h-4 w-4 text-primary-foreground" />
          </div>
          <span className="font-display text-[19px] text-foreground tracking-tight">LexIntel</span>
        </Link>

        {/* Desktop nav */}
        <div className="hidden md:flex items-center gap-8">
          {["Platform", "Solutions", "Security", "Resources"].map((item, i) => (
            <a
              key={item}
              href={`#${["platform", "features", "security", "faq"][i]}`}
              className="text-[14px] text-muted hover:text-foreground transition-colors relative after:absolute after:bottom-0 after:left-0 after:w-0 after:h-px after:bg-foreground after:transition-all hover:after:w-full"
            >
              {item}
            </a>
          ))}
        </div>

        <div className="hidden md:flex items-center gap-3">
          <Link href="/dashboard">
            <Button variant="ghost" size="sm" className="text-[14px]">
              Login
            </Button>
          </Link>
          <Link href="/dashboard">
            <Button size="sm" className="text-[13px] rounded-lg">
              Request a Demo
            </Button>
          </Link>
        </div>

        {/* Mobile menu button */}
        <button onClick={() => setMobileOpen(!mobileOpen)} className="md:hidden text-foreground">
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </nav>

      {/* Mobile menu */}
      {mobileOpen && (
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="md:hidden glass border-b border-border px-6 py-6 space-y-4"
        >
          <a href="#platform" className="block text-[15px] text-foreground" onClick={() => setMobileOpen(false)}>
            Platform
          </a>
          <a href="#features" className="block text-[15px] text-foreground" onClick={() => setMobileOpen(false)}>
            Solutions
          </a>
          <a href="#security" className="block text-[15px] text-foreground" onClick={() => setMobileOpen(false)}>
            Security
          </a>
          <a href="#faq" className="block text-[15px] text-foreground" onClick={() => setMobileOpen(false)}>
            Resources
          </a>
          <div className="pt-4 border-t border-border">
            <Link href="/dashboard">
              <Button className="w-full rounded-lg">Enter Platform</Button>
            </Link>
          </div>
        </motion.div>
      )}
    </motion.header>
  )
}
