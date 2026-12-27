import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { Toaster } from "@/components/ui/sonner";
import { Analytics } from "@vercel/analytics/react";
import Link from "next/link";
import { SiteNav } from "@/components/SiteNav";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  metadataBase: new URL("https://www.nn-visual.com"),
  title: {
    template: "%s | Neural Network Visual",
    default: "Neural Network Visual — Interactive ML Visualizations",
  },
  description:
    "Free interactive visualizations to help students understand neural networks, backpropagation, and transformer attention.",
  authors: [{ name: "Grant Wasserman", url: "https://grantwasserman.com" }],
  creator: "Grant Wasserman",
  openGraph: {
    type: "website",
    siteName: "Neural Network Visual",
    locale: "en_US",
  },
  twitter: {
    card: "summary_large_image",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased`}
      >
        <header className="print:hidden w-full bg-white/90 dark:bg-[hsl(224,40%,5%)]/90 backdrop-blur-md sticky top-0 z-50 border-b border-indigo-100 dark:border-indigo-950">
          <div className="max-w-6xl mx-auto px-4 py-3 flex items-center justify-between">
            <Link href="/" className="flex items-center gap-2.5 group">
              <span className="inline-flex h-6 w-6 rounded-md bg-indigo-500 items-center justify-center shrink-0">
                <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">
                  <circle cx="3" cy="7" r="2" fill="white" />
                  <circle cx="11" cy="4" r="1.5" fill="white" fillOpacity="0.7" />
                  <circle cx="11" cy="10" r="1.5" fill="white" fillOpacity="0.7" />
                  <line x1="5" y1="6.5" x2="9.5" y2="4.5" stroke="white" strokeWidth="1" strokeOpacity="0.6" />
                  <line x1="5" y1="7.5" x2="9.5" y2="9.5" stroke="white" strokeWidth="1" strokeOpacity="0.6" />
                </svg>
              </span>
              <span className="text-base font-semibold tracking-tight">Neural Network Visual</span>
            </Link>
            <SiteNav />
          </div>
        </header>

        <main className="pt-6 sm:px-4">
          {children}
        </main>

        <footer className="print:hidden mt-12 border-t border-border py-6 pb-28 sm:pb-10">
          <nav
            aria-label="Explore visualizations"
            className="mx-auto flex max-w-6xl flex-wrap items-center px-4 gap-x-4 gap-y-1 text-sm text-muted-foreground sm:text-xs [&>a]:py-1.5"
          >
            <Link href="/" className="underline-offset-4 hover:text-foreground hover:underline">
              Neural Network Simulator
            </Link>
            <Link href="/attention" className="underline-offset-4 hover:text-foreground hover:underline">
              Self-Attention Visualization
            </Link>
            <Link href="/transformers" className="underline-offset-4 hover:text-foreground hover:underline">
              Transformer Architecture Visualization
            </Link>
            <Link href="/cnn" className="underline-offset-4 hover:text-foreground hover:underline">
              CNN Visualization
            </Link>
            <Link href="/diagram" className="underline-offset-4 hover:text-foreground hover:underline">
              Neural Network Diagram
            </Link>
            <Link href="/teach" className="underline-offset-4 hover:text-foreground hover:underline">
              For Teachers
            </Link>
            <Link href="/about" className="underline-offset-4 hover:text-foreground hover:underline">
              About
            </Link>
            <Link href="/about#contact" className="underline-offset-4 hover:text-foreground hover:underline">
              Contact
            </Link>
          </nav>
        </footer>

        {/* On phones, sit above the simulator's docked training controls */}
        <Toaster position="bottom-left" mobileOffset={{ bottom: 76 }} />
        <Analytics />
      </body>
    </html>
  );
}
