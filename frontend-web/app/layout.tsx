import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Colophon — Docs Search That Shows Receipts",
  description:
    "Ask questions across Stripe, FastAPI, Cloudflare, Hugging Face, Next.js & Anthropic docs. Every claim cited to real pages, or an honest 'I don't know.'",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable}`}>
      <body className="bg-canvas text-ink min-h-screen flex flex-col">
        {/* Glassmorphic Navigation */}
        <nav className="fixed top-0 w-full z-50 flex items-center justify-between px-8 py-4 backdrop-blur-md bg-canvas/60 border-b border-hairline">
          {/* Wordmark - Left */}
          <Link href="/" className="text-xl font-display font-bold tracking-tight text-ink hover:text-white/80 transition-colors">
            Colophon
          </Link>

          {/* Navigation Links (Right) */}
          <div className="flex items-center gap-6">
            <Link href="/ask" className="font-medium text-sm text-muted hover:text-ink transition-colors">
              Ask
            </Link>
            <Link href="/evaluation" className="font-medium text-sm text-muted hover:text-ink transition-colors">
              Evaluation
            </Link>
            <Link href="/architecture" className="font-medium text-sm text-muted hover:text-ink transition-colors">
              Architecture
            </Link>
          </div>
        </nav>

        {/* Main Content */}
        <main className="flex-1 w-full">{children}</main>

        {/* Modern Footer */}
        <footer className="w-full bg-canvas/80 border-t border-hairline py-12 px-8 mt-auto backdrop-blur-md">
          <div className="max-w-6xl mx-auto flex flex-col md:flex-row items-center justify-between gap-6">
            <p className="font-text text-sm text-muted leading-relaxed max-w-md text-center md:text-left">
              Built by a dev who got tired of hallucinated API flags. Indexes Stripe, FastAPI,
              Cloudflare, Hugging Face, Next.js &amp; Anthropic docs — with receipts.
            </p>
            <div className="flex items-center justify-between gap-4">
              <a
                href="https://github.com/nikitasachan2004/colophon"
                target="_blank"
                rel="noopener noreferrer"
                className="font-mono text-xs text-muted hover:text-ink transition-colors"
              >
                GitHub &rarr;
              </a>
              <div className="font-medium text-xs text-muted-soft">
                © 2026 · Built by Nikita Sachan
              </div>
              <div className="font-display font-bold text-sm text-ink/50 bg-white/5 rounded-full w-8 h-8 flex items-center justify-center">
                C
              </div>
            </div>
          </div>
        </footer>
      </body>
    </html>
  );
}
