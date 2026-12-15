"use client";

import { motion } from "motion/react";
import { CheckCircle2, TrendingUp, Target, Shield } from "lucide-react";
import { PROJECT_STATS, ABLATION_RESULTS } from "@/lib/data";

export default function EvaluationPage() {
  const metrics = [
    { label: "Recall@5", value: PROJECT_STATS.recallAtFive, unit: "chunks retrieved", icon: Target },
    { label: "Faithfulness", value: PROJECT_STATS.faithfulness, unit: "claims grounded", icon: CheckCircle2 },
    { label: "Context Precision", value: PROJECT_STATS.contextPrecision, unit: "relevant in top-5", icon: TrendingUp },
    { label: "OOD Refusal Accuracy", value: PROJECT_STATS.oodAccuracy, unit: "out-of-domain", icon: Shield },
  ];

  const ablationStages = [
    {
      stage: "1. Baseline (naive chunks)",
      desc: "Fixed-size 512 tok, vector-only, no reranker",
      metrics: [
        { name: "Recall@5", value: ABLATION_RESULTS[0].recallAt5 },
        { name: "Faithfulness", value: ABLATION_RESULTS[0].faithfulness },
      ],
    },
    {
      stage: "2. + Structure-Aware Chunking",
      desc: "Heading-split, code-atomic, 12% overlap",
      metrics: [
        { name: "Recall@5", value: ABLATION_RESULTS[1].recallAt5 },
        { name: "Faithfulness", value: ABLATION_RESULTS[1].faithfulness },
      ],
    },
    {
      stage: "3. + Hybrid (RRF)",
      desc: "Dense + BM25 with Reciprocal Rank Fusion",
      metrics: [
        { name: "Recall@5", value: ABLATION_RESULTS[2].recallAt5 },
        { name: "Faithfulness", value: ABLATION_RESULTS[2].faithfulness },
      ],
    },
    {
      stage: "4. + Reranking (Production)",
      desc: "Cross-encoder reranking + confidence threshold",
      metrics: [
        { name: "Recall@5", value: ABLATION_RESULTS[3].recallAt5 },
        { name: "Faithfulness", value: ABLATION_RESULTS[3].faithfulness },
      ],
    },
  ];

  const benchmarkDetails = [
    {
      metric: "Recall@5",
      definition: "% of relevant chunks in top-5 retrieved candidates",
      ragas: true,
      value: PROJECT_STATS.recallAtFive,
    },
    {
      metric: "Faithfulness",
      definition: "% of generated claims grounded in retrieved context",
      ragas: true,
      value: PROJECT_STATS.faithfulness,
    },
    {
      metric: "Context Precision",
      definition: "% of retrieved chunks that are answer-relevant",
      ragas: true,
      value: PROJECT_STATS.contextPrecision,
    },
    {
      metric: "OOD Accuracy",
      definition: "% of out-of-domain questions correctly refused",
      ragas: false,
      value: PROJECT_STATS.oodAccuracy,
    },
  ];

  const containerVariants = {
    hidden: { opacity: 0 },
    show: {
      opacity: 1,
      transition: { staggerChildren: 0.1 }
    }
  };

  const itemVariants = {
    hidden: { opacity: 0, y: 20 },
    show: { opacity: 1, y: 0 }
  };

  return (
    <div className="min-h-screen bg-canvas text-ink pt-32 pb-24 selection:bg-white/20">
      {/* Hero Header */}
      <section className="w-full px-8 pb-16 border-b border-hairline">
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="max-w-4xl mx-auto text-center space-y-6"
        >
          <h1 className="font-display text-5xl sm:text-6xl font-bold tracking-tight leading-tight bg-gradient-to-br from-white to-white/50 bg-clip-text text-transparent">
            The Receipts
          </h1>
          <p className="font-text text-lg text-muted leading-relaxed max-w-2xl mx-auto">
            RAGAS benchmarks on 25 held-out questions across all 4 ablation stages — zero generation errors, zero hand-waving.
          </p>
        </motion.div>
      </section>

      {/* Main Content */}
      <section className="w-full py-16 px-8">
        <div className="max-w-6xl mx-auto space-y-24">
          {/* Key Metrics - Production Config */}
          <motion.div 
            variants={containerVariants}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-100px" }}
            className="space-y-8"
          >
            <div className="space-y-2">
              <h2 className="font-display text-3xl font-semibold tracking-tight">
                Production Metrics
              </h2>
              <p className="font-text text-lg text-muted">
                Final stage configuration with all four components active.
              </p>
            </div>

            <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
              {metrics.map((metric) => (
                <motion.div
                  key={metric.label}
                  variants={itemVariants}
                  className="glass-card p-8 group relative overflow-hidden"
                >
                  <div className="absolute inset-0 bg-gradient-to-br from-blue-500/5 to-purple-500/5 opacity-0 group-hover:opacity-100 transition-opacity" />
                  <metric.icon className="w-6 h-6 text-blue-500 mb-4 opacity-70 group-hover:opacity-100 transition-opacity" />
                  <div className="font-display text-4xl font-bold tracking-tight text-ink mb-2">
                    {(metric.value * 100).toFixed(0)}<span className="text-2xl text-muted ml-1">%</span>
                  </div>
                  <div className="font-mono text-[10px] uppercase tracking-widest text-muted mb-1">
                    {metric.label}
                  </div>
                  <div className="font-text text-sm text-muted-soft">
                    {metric.unit}
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          {/* Ablation Study */}
          <motion.div 
            variants={containerVariants}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-100px" }}
            className="space-y-8 pt-12 border-t border-hairline"
          >
            <div className="space-y-2">
              <h2 className="font-display text-3xl font-semibold tracking-tight">
                Ablation Study
              </h2>
              <p className="font-text text-lg text-muted">
                Impact of each pipeline component on RAGAS metrics.
              </p>
            </div>

            <div className="grid md:grid-cols-2 gap-6">
              {ablationStages.map((stage, idx) => (
                <motion.div
                  key={idx}
                  variants={itemVariants}
                  className="glass-card p-8 space-y-6"
                >
                  <div className="flex items-start justify-between">
                    <div>
                      <h3 className="font-display text-xl font-medium tracking-tight mb-2 text-ink">
                        {stage.stage}
                      </h3>
                      <p className="font-text text-body">
                        {stage.desc}
                      </p>
                    </div>
                    <div className="text-right shrink-0">
                      <div className="w-8 h-8 rounded-full bg-white/5 flex items-center justify-center font-mono text-xs text-muted-soft">
                        {idx + 1}/4
                      </div>
                    </div>
                  </div>

                  <div className="space-y-5 pt-4">
                    {stage.metrics.map((m) => (
                      <div key={m.name} className="space-y-2">
                        <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-muted">
                          <span>{m.name}</span>
                          <span className="text-ink">{(m.value * 100).toFixed(0)}%</span>
                        </div>
                        <div className="w-full h-1.5 bg-white/5 rounded-full overflow-hidden">
                          <motion.div
                            initial={{ width: 0 }}
                            whileInView={{ width: `${m.value * 100}%` }}
                            transition={{ duration: 1, ease: "easeOut" }}
                            viewport={{ once: true }}
                            className="h-full bg-gradient-to-r from-blue-500 to-purple-500 rounded-full"
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          {/* Metric Definitions */}
          <motion.div 
            variants={containerVariants}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-100px" }}
            className="space-y-8 pt-12 border-t border-hairline"
          >
            <h2 className="font-display text-3xl font-semibold tracking-tight">
              Metric Definitions
            </h2>

            <div className="grid gap-4">
              {benchmarkDetails.map((metric) => (
                <motion.div
                  key={metric.metric}
                  variants={itemVariants}
                  className="glass-card p-6 flex flex-col md:flex-row md:items-center justify-between gap-6"
                >
                  <div>
                    <h3 className="font-display text-lg font-medium tracking-tight mb-2 text-ink">
                      {metric.metric}
                    </h3>
                    <p className="font-text text-body">
                      {metric.definition}
                    </p>
                  </div>
                  <div className="shrink-0 flex items-center gap-4 md:text-right">
                    <div className="font-display text-3xl font-bold tracking-tight text-ink">
                      {(metric.value * 100).toFixed(1)}<span className="text-xl text-muted">%</span>
                    </div>
                    <div className="w-px h-8 bg-hairline hidden md:block" />
                    <div className="font-mono text-[10px] uppercase tracking-wider text-muted px-3 py-1 bg-surface-soft rounded-full">
                      {metric.ragas ? "RAGAS Score" : "Custom"}
                    </div>
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          {/* Test Set Composition */}
          <motion.div 
            variants={containerVariants}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-100px" }}
            className="space-y-8 pt-12 border-t border-hairline"
          >
            <h2 className="font-display text-3xl font-semibold tracking-tight">
              Benchmark Composition
            </h2>

            <div className="grid md:grid-cols-3 gap-6">
              {[
                { title: "Total Questions", value: "25", subtitle: "Held-out eval set" },
                { title: "In-Domain", value: "20", subtitle: "Indexed developer docs" },
                { title: "Out-of-Domain", value: "5", subtitle: "Should trigger refusal" },
              ].map((item) => (
                <motion.div
                  key={item.title}
                  variants={itemVariants}
                  className="glass-card p-8 text-center"
                >
                  <div className="font-display text-5xl font-bold tracking-tight text-ink mb-4 bg-gradient-to-b from-white to-white/50 bg-clip-text text-transparent">
                    {item.value}
                  </div>
                  <div className="font-display text-lg font-medium tracking-tight mb-2 text-ink">
                    {item.title}
                  </div>
                  <div className="font-text text-sm text-muted">
                    {item.subtitle}
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          {/* Key Findings */}
          <motion.div 
            variants={containerVariants}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-100px" }}
            className="space-y-8 pt-12 border-t border-hairline"
          >
            <h2 className="font-display text-3xl font-semibold tracking-tight">
              Key Findings
            </h2>

            <div className="grid md:grid-cols-2 gap-6">
              {[
                { finding: "Hybrid Search Matters", detail: "Adding BM25 + RRF bumped Recall@5 from 80% to 90% over vector-only." },
                { finding: "Reranking Boosts Faithfulness", detail: "Cross-encoder reranking pushed grounded claims from 0.564 up to 0.706." },
                { finding: "Confidence Gate Holds", detail: "100% accuracy on out-of-domain refusal detection (5/5 caught)." },
                { finding: "Clean Eval Run", detail: "All 25 questions scored with local llama3.1:8b judge and zero errors." },
              ].map((item) => (
                <motion.div
                  key={item.finding}
                  variants={itemVariants}
                  className="glass-card p-8"
                >
                  <h3 className="font-display text-lg font-medium tracking-tight mb-3 text-ink">
                    {item.finding}
                  </h3>
                  <p className="font-text text-body">
                    {item.detail}
                  </p>
                </motion.div>
              ))}
            </div>
          </motion.div>
        </div>
      </section>
    </div>
  );
}
