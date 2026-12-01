"use client"

import { Scale } from "lucide-react"

export default function Footer() {
  return (
    <footer className="border-t border-border bg-white py-16 px-6">
      <div className="max-w-[1200px] mx-auto">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-10">
          <div className="col-span-2 md:col-span-1">
            <div className="flex items-center gap-2 mb-4">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-foreground">
                <Scale className="h-3.5 w-3.5 text-primary-foreground" />
              </div>
              <span className="font-display text-[16px] text-foreground">LexIntel</span>
            </div>
            <p className="text-[13px] text-muted leading-relaxed">
              Legal intelligence,
              <br />
              verified.
            </p>
          </div>
        </div>

        <div className="mt-14 pt-6 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-4">
          <p className="text-[12px] text-muted">&copy; 2026 LexIntel. All rights reserved.</p>
        </div>
      </div>
    </footer>
  )
}
