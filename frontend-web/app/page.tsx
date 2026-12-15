"use client"

import Link from "next/link";
import { PrismHero } from "@/components/ui/prism-hero";
import { motion } from "motion/react";
import { PROJECT_STATS, INDEXED_SOURCES } from "@/lib/data";

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-canvas text-ink selection:bg-white/20">
      {/* Hero Section using PrismHero */}
      <PrismHero
        topInset
        eyebrow="Hybrid Search → Reranker → Receipts"
        headline="Grounded"
        description="Ask questions across Stripe, FastAPI, Cloudflare, Hugging Face, Next.js, and Anthropic docs. You get the actual answer with source links — or an honest 'I don't know' when it's not in the index."
        meta={[`${PROJECT_STATS.chunksIndexed.toLocaleString()} Chunks`, `${PROJECT_STATS.sourcesCount} Dev Sources`, "Zero Made-Up Flags"]}
        action={
          <Link href="/ask" className="btn-primary">
            Ask the Docs
          </Link>
        }
        secondaryAction={
          <Link
            href="/evaluation"
            className="inline-flex items-center justify-center h-12 px-8 rounded-full border border-white/20 font-medium text-sm text-white/80 transition-all hover:bg-white/10 hover:border-white/50 backdrop-blur-md"
          >
            See Benchmarks
          </Link>
        }
        background="#09090b"
        foreground="#ffffff"
        accent="#3b82f6"
        dispersion={0.8}
        tint="#e0f2fe"
        displayFont="var(--font-sans)"
      />

      {/* Divider */}
      <div className="w-full h-px bg-gradient-to-r from-transparent via-white/10 to-transparent" />

      {/* Benchmarks Section - Glassmorphic */}
      <section className="relative w-full py-32 px-8 overflow-hidden">
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-blue-900/20 via-canvas to-canvas -z-10" />
        <div className="max-w-6xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="text-center mb-16"
          >
            <h2 className="text-sm font-mono tracking-widest text-accent-blue uppercase mb-4">Benchmarks</h2>
            <p className="text-xl text-muted max-w-2xl mx-auto">
              Not vibes. Actual numbers from a 25-question held-out RAGAS eval, plus live index stats.
            </p>
          </motion.div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
            {[
              { label: "Chunks", value: PROJECT_STATS.chunksIndexed.toLocaleString(), caption: `${PROJECT_STATS.pagesIndexed} pages · ${PROJECT_STATS.sourcesCount} companies` },
              { label: "Faithfulness", value: PROJECT_STATS.faithfulness.toString(), caption: "RAGAS score" },
              { label: "Context", value: PROJECT_STATS.contextPrecision.toString(), caption: "Precision@5" },
              { label: "Infra Bill", value: PROJECT_STATS.costToBuild, caption: "Free tier stack" },
            ].map((stat, i) => (
              <motion.div
                key={stat.label}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="glass-card p-8 flex flex-col items-center justify-center text-center group"
              >
                <div className="text-4xl sm:text-5xl font-display font-bold text-white mb-2 group-hover:scale-110 transition-transform duration-500">
                  {stat.value}
                </div>
                <div className="text-sm font-semibold tracking-wider text-accent-blue uppercase mb-1">
                  {stat.label}
                </div>
                <div className="text-xs text-muted-soft">
                  {stat.caption}
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      <div className="w-full h-px bg-gradient-to-r from-transparent via-white/10 to-transparent" />

      {/* What's Inside / Indexed Sources */}
      <section className="w-full py-28 px-8 relative">
        <div className="max-w-6xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="text-center mb-16"
          >
            <h2 className="text-sm font-mono tracking-widest text-accent-blue uppercase mb-4">What&apos;s In The Box</h2>
            <p className="text-xl text-muted max-w-2xl mx-auto">
              Six real engineering docs indexed under one roof. Click any source to pre-fill a question on <span className="font-mono text-white/80">/ask</span>.
            </p>
          </motion.div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            {INDEXED_SOURCES.map((src, i) => (
              <motion.div
                key={src.name}
                initial={{ opacity: 0, y: 16 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.06 }}
              >
                <Link
                  href={`/ask?q=${encodeURIComponent(src.sampleQuestion)}`}
                  className="glass-card p-6 flex flex-col justify-between h-full group hover:-translate-y-1 transition-all duration-300 block"
                >
                  <div>
                    <div className="flex items-center justify-between mb-3">
                      <h3 className="text-lg font-display font-semibold text-white group-hover:text-blue-400 transition-colors">
                        {src.name}
                      </h3>
                      <span className="font-mono text-[10px] uppercase tracking-wider text-blue-300/80 bg-blue-500/10 px-2.5 py-1 rounded-full">
                        {src.tag}
                      </span>
                    </div>
                    <p className="text-sm text-muted leading-relaxed mb-4">
                      {src.covers}
                    </p>
                  </div>
                  <div className="pt-3 border-t border-hairline font-mono text-xs text-white/60 group-hover:text-white transition-colors truncate">
                    &rarr; &ldquo;{src.sampleQuestion}&rdquo;
                  </div>
                </Link>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      <div className="w-full h-px bg-gradient-to-r from-transparent via-white/10 to-transparent" />

      {/* The Pipeline Section */}
      <section className="w-full py-32 px-8 relative">
        <div className="max-w-4xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="text-center mb-16"
          >
            <h2 className="text-sm font-mono tracking-widest text-accent-purple uppercase mb-4">Under The Hood</h2>
            <p className="text-xl text-muted max-w-2xl mx-auto">
              Four stages from your question to a cited answer — no magic, just clean retrieval math.
            </p>
          </motion.div>

          <div className="space-y-6">
            {[
              {
                number: "01",
                title: "Structure-Aware Ingestion",
                description: "Docs get scraped, split along markdown headings (never mid-codeblock), and embedded with all-MiniLM-L6-v2.",
              },
              {
                number: "02",
                title: "Hybrid Retrieval (Dense + BM25)",
                description: "Vectors catch semantic meaning; BM25 catches exact symbols like Stripe-Signature or Depends(). Reciprocal Rank Fusion merges both.",
              },
              {
                number: "03",
                title: "Cross-Encoder Reranking",
                description: "An ONNX-quantized cross-encoder scores every candidate pair and drops anything below the confidence cutoff.",
              },
              {
                number: "04",
                title: "Strict Grounded Generation",
                description: "Groq generates an answer using ONLY the top-5 chunks with [1][2] citations. Low signal? It refuses instead of winging it.",
              },
            ].map((stage, i) => (
              <motion.div
                key={stage.number}
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="glass-card p-6 sm:p-8 flex flex-col sm:flex-row gap-6 items-start"
              >
                <div className="shrink-0 text-3xl font-mono font-bold text-white/20">
                  {stage.number}
                </div>
                <div>
                  <h3 className="text-xl font-display font-semibold text-white mb-2">
                    {stage.title}
                  </h3>
                  <p className="text-muted leading-relaxed">
                    {stage.description}
                  </p>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      <div className="w-full h-px bg-gradient-to-r from-transparent via-white/10 to-transparent" />

      {/* Capabilities Section */}
      <section className="w-full py-32 px-8 relative overflow-hidden">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_bottom,_var(--tw-gradient-stops))] from-blue-900/10 via-canvas to-canvas -z-10" />
        <div className="max-w-6xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="text-center mb-16"
          >
            <h2 className="text-sm font-mono tracking-widest text-blue-400 uppercase mb-4">Capabilities</h2>
          </motion.div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            {[
              { title: "Hybrid Search", desc: "Semantic vectors + BM25 exact-match, fused with RRF (k=60)" },
              { title: "INT8 ONNX Reranker", desc: "Cross-encoder reranking squeezed into Render's 512MB RAM cap" },
              { title: "Honest Refusals", desc: "Confidence gate says 'I don't know' instead of inventing flags" },
              { title: "RAGAS Benchmarked", desc: "25 held-out questions, 4 ablation stages, zero guesswork" },
              { title: "$0 Cloud Stack", desc: "Vercel + Render Docker + Groq free tier — zero credit card" },
              { title: "Open & Forkable", desc: "Drop your own URLs in config.py and re-index in one command" },
            ].map((feature, i) => (
              <motion.div
                key={feature.title}
                initial={{ opacity: 0, scale: 0.95 }}
                whileInView={{ opacity: 1, scale: 1 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="glass-card p-8 group hover:-translate-y-1"
              >
                <h3 className="text-lg font-display font-semibold text-white mb-2 group-hover:text-blue-400 transition-colors">
                  {feature.title}
                </h3>
                <p className="text-sm text-muted">
                  {feature.desc}
                </p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Final CTA */}
      <section className="w-full py-32 px-8 relative">
        <div className="max-w-3xl mx-auto text-center space-y-8 glass-card p-12 sm:p-16">
          <h2 className="text-4xl sm:text-5xl font-display font-bold text-white leading-tight text-gradient">
            Don&apos;t take my word for it.
          </h2>
          <p className="text-lg text-muted">
            Throw a real dev question at it — or try an out-of-domain one like &ldquo;best pizza in NYC&rdquo; and watch the confidence gate shut it down.
          </p>
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4 pt-4">
            <Link href="/ask" className="btn-primary">
              Ask a Question
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
