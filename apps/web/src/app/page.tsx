import CallToAction from "@/features/marketing/CallToAction"
import Faq from "@/features/marketing/Faq"
import Features from "@/features/marketing/Features"
import Footer from "@/features/marketing/Footer"
import Hero from "@/features/marketing/Hero"
import Navbar from "@/features/marketing/Navbar"
import Platform from "@/features/marketing/Platform"
import ProductShowcase from "@/features/marketing/ProductShowcase"
import Security from "@/features/marketing/Security"

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      <Hero />
      <ProductShowcase />
      <Platform />
      <Features />
      <Security />
      <Faq />
      <CallToAction />
      <Footer />
    </div>
  )
}
