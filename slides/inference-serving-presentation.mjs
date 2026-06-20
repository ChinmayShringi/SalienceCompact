import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const REPO_ROOT = process.env.REPO_ROOT;
const OUTPUT_DIR = process.env.OUTPUT_DIR;
const FINAL_PPTX = process.env.FINAL_PPTX;
const PREVIEW_DIR = process.env.PREVIEW_DIR;

const COLORS = {
  bg: "#f6efe7",
  panel: "#fffaf5",
  ink: "#182433",
  muted: "#5f6b7a",
  accent: "#c14e3a",
  accentSoft: "#f6d7ce",
  teal: "#1f7a7a",
  tealSoft: "#d9f0ee",
  gold: "#c79b3b",
  goldSoft: "#f6ebcc",
  line: "#d8ccb9",
  slate: "#e6e0d7",
  white: "#ffffff",
  navy: "#22354d",
};

const PAGE = { left: 72, top: 56, width: 1136, height: 608 };

async function writeBlob(filePath, blob) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

function addText(slide, text, position, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = style;
  return shape;
}

function addPanel(slide, position, fill, lineFill = COLORS.line) {
  return slide.shapes.add({
    geometry: "roundRect",
    position,
    fill,
    line: { style: "solid", fill: lineFill, width: 1 },
    borderRadius: "rounded-2xl",
  });
}

function addBadge(slide, text, position, fill, color) {
  const badge = slide.shapes.add({
    geometry: "roundRect",
    position,
    fill,
    line: { style: "solid", fill, width: 0 },
    borderRadius: "rounded-full",
  });
  badge.text = text;
  badge.text.style = {
    fontSize: 14,
    bold: true,
    color,
    alignment: "center",
  };
  return badge;
}

function addFooter(slide, slideNumber, label = "Etched Inference Hackathon") {
  addText(
    slide,
    label,
    {
      left: PAGE.left,
      top: 678,
      width: 350,
      height: 18,
    },
    { fontSize: 12, color: COLORS.muted },
  );
  addText(
    slide,
    String(slideNumber),
    {
      left: 1180,
      top: 678,
      width: 28,
      height: 18,
    },
    { fontSize: 12, color: COLORS.muted, alignment: "right" },
  );
}

function addSectionHeader(slide, eyebrow, title, subtitle) {
  addText(
    slide,
    eyebrow,
    { left: PAGE.left, top: PAGE.top, width: 260, height: 22 },
    { fontSize: 14, bold: true, color: COLORS.accent },
  );
  addText(
    slide,
    title,
    { left: PAGE.left, top: PAGE.top + 28, width: 860, height: 92 },
    { fontSize: 30, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    subtitle,
    { left: PAGE.left, top: PAGE.top + 116, width: 980, height: 42 },
    { fontSize: 16, color: COLORS.muted },
  );
}

function setNotes(slide, notes) {
  slide.speakerNotes.textFrame.setText(notes);
  slide.speakerNotes.setVisible(true);
}

function buildTitleSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;

  addBadge(
    slide,
    "INFERENCE SERVING PERFORMANCE",
    { left: PAGE.left, top: 84, width: 280, height: 28 },
    COLORS.accentSoft,
    COLORS.accent,
  );

  addText(
    slide,
    "Improving inference serving performance for long-context agents",
    { left: PAGE.left, top: 138, width: 700, height: 180 },
    { fontSize: 50, bold: true, color: COLORS.ink },
  );

  addText(
    slide,
    "Gemma 4 31B on vLLM, measured on a Prime Intellect H100 80GB pod.\nFocus: reduce TTFT and tail latency once the KV working set stops fitting comfortably in VRAM.",
    { left: PAGE.left, top: 332, width: 610, height: 100 },
    { fontSize: 22, color: COLORS.muted },
  );

  addPanel(slide, { left: 812, top: 132, width: 320, height: 388 }, COLORS.white);
  addBadge(
    slide,
    "CORE BET",
    { left: 840, top: 166, width: 120, height: 26 },
    COLORS.tealSoft,
    COLORS.teal,
  );
  addText(
    slide,
    "Cheaper KV misses without changing the model.",
    { left: 840, top: 214, width: 250, height: 108 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "Keep model and hardware fixed.\nImprove the miss path.\nMeasure TTFT and tail latency.",
    { left: 840, top: 346, width: 240, height: 120 },
    { fontSize: 17, color: COLORS.muted },
  );

  addText(
    slide,
    "Etched Inference Hackathon • June 2026",
    { left: PAGE.left, top: 624, width: 420, height: 24 },
    { fontSize: 16, color: COLORS.navy, bold: true },
  );

  addFooter(slide, 1);
  setNotes(slide, [
    "Open with the customer problem: serving and memory movement are now the limiting factors for strong open-weight models.",
    "State the benchmark setup up front: Gemma 4 31B on vLLM, measured on a Prime Intellect H100 80GB pod.",
    "The core claim is cheaper KV miss recovery without changing model weights.",
  ]);
}

function buildGoalSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "GOAL",
    "The bottleneck has moved from model quality to serving and memory movement",
    "Strong open-weight models already exist. The next gains come from reducing how often we recompute or move long-context KV state.",
  );

  const left = { left: PAGE.left, top: 190, width: 520, height: 340 };
  addPanel(slide, left, COLORS.white);
  addText(
    slide,
    "What we want to improve",
    { left: left.left + 28, top: left.top + 26, width: 260, height: 28 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "• Time to first token on long prompts\n• Tail latency at useful concurrency\n• Throughput under rotating-prefix traffic\n• Cost of recovering after a GPU KV miss",
    { left: left.left + 28, top: left.top + 78, width: 420, height: 180 },
    { fontSize: 22, color: COLORS.muted },
  );
  addText(
    slide,
    "Primary target case: weights + active KV working set exceed what fits comfortably in one H100.",
    { left: left.left + 28, top: left.top + 270, width: 430, height: 52 },
    { fontSize: 20, bold: true, color: COLORS.accent },
  );

  const right = { left: 650, top: 190, width: 490, height: 340 };
  addPanel(slide, right, COLORS.panel);
  addText(
    slide,
    "System view",
    { left: right.left + 28, top: right.top + 26, width: 180, height: 28 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );

  const lanes = [
    {
      title: "ULTRA-FAST / SMALLEST",
      body: "HBM or DDRx\nfastest hot path for active KV",
      fill: COLORS.goldSoft,
      color: COLORS.gold,
      top: right.top + 64,
    },
    {
      title: "SUPER-FAST / MODEST",
      body: "DDR DRAM warm tier\ncheap miss recovery target",
      fill: COLORS.tealSoft,
      color: COLORS.teal,
      top: right.top + 132,
    },
    {
      title: "FAST / LARGE",
      body: "NVMe + RDMA lower tier\nQLC-friendly disaggregated spill",
      fill: COLORS.accentSoft,
      color: COLORS.accent,
      top: right.top + 200,
    },
    {
      title: "Weights stay fixed",
      body: "Context KV evolves continuously during inference",
      fill: COLORS.white,
      color: COLORS.navy,
      top: right.top + 268,
    },
  ];

  for (const lane of lanes) {
    addPanel(
      slide,
      { left: right.left + 28, top: lane.top, width: 434, height: 48 },
      lane.fill,
      lane.fill,
    );
    addText(
      slide,
      lane.title,
      { left: right.left + 46, top: lane.top + 8, width: 190, height: 24 },
      { fontSize: 18, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      lane.body,
      { left: right.left + 256, top: lane.top + 8, width: 184, height: 30 },
      { fontSize: 14, color: COLORS.muted },
    );
  }

  addText(
    slide,
    "Thesis: reuse helps, but long-context miss recovery is still the remaining bottleneck.",
    { left: PAGE.left, top: 564, width: 840, height: 32 },
    { fontSize: 22, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 2);
  setNotes(slide, [
    "Walk through the hierarchy from ultra-fast smallest down to fast large.",
    "Clarify that weights stay fixed during inference, but request KV state is constantly created and updated as prompts and decode progress.",
    "That means inference both reads and writes the serving-side KV tiers.",
  ]);
}

function buildMethodSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "METHODOLOGY",
    "Keep the model fixed, vary the cache pressure, measure the recovery path",
    "We use the same Gemma 4 31B model and H100 hardware, then change workload reuse and KV-tier tunables to isolate where stock vLLM already wins and where a better warm tier could help.",
  );

  const cardWidth = 348;
  const top = 190;
  const gap = 22;
  const titles = [
    ["Fixed", "Model: Gemma 4 31B\nGPU: 1x H100 80GB\nServing stack: vLLM\nDtype and output length stay fixed"],
    ["Varied", "Traffic mode and prefix reuse\nPrefix-set size\nCPU offload budget\nKV miss-pressure profile"],
    ["Metrics", "TTFT p95\nLatency p95\nAvg tokens/sec\nExternal prefix miss rate\nOffload and reload bytes"],
  ];

  for (let i = 0; i < titles.length; i += 1) {
    const left = PAGE.left + i * (cardWidth + gap);
    addPanel(slide, { left, top, width: cardWidth, height: 240 }, COLORS.white);
    addText(
      slide,
      titles[i][0],
      { left: left + 24, top: top + 24, width: 120, height: 28 },
      { fontSize: 24, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      titles[i][1],
      { left: left + 24, top: top + 74, width: 280, height: 130 },
      { fontSize: 20, color: COLORS.muted },
    );
  }

  addPanel(slide, { left: PAGE.left, top: 460, width: 548, height: 118 }, COLORS.panel);
  addText(
    slide,
    "Stock baseline",
    { left: PAGE.left + 24, top: 484, width: 220, height: 24 },
    { fontSize: 21, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "Plain vLLM serving with no external KV tier turned on. This is the clean before-state for latency and throughput.",
    { left: PAGE.left + 24, top: 518, width: 490, height: 52 },
    { fontSize: 18, color: COLORS.muted },
  );

  addPanel(slide, { left: 660, top: 460, width: 480, height: 118 }, COLORS.panel);
  addText(
    slide,
    "Stock offload path",
    { left: 684, top: 484, width: 250, height: 24 },
    { fontSize: 21, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "Current vLLM OffloadingConnector behavior with no custom warm-tier policy from us yet. This is the starting point for DRAM-tier work.",
    { left: 684, top: 518, width: 420, height: 52 },
    { fontSize: 18, color: COLORS.muted },
  );

  addFooter(slide, 3);
  setNotes(slide, [
    "Define stock succinctly: unmodified vLLM behavior.",
    "Stock baseline means plain vLLM with no custom warm-tier policy from us. Stock offload path means vLLM's existing built-in offload behavior, still without our selective caching or eviction changes.",
    "Explain why this is the right comparison: it is the real default starting point, it already includes useful built-in optimizations like prefix caching, and it lets us compare against a credible production-grade baseline rather than a strawman.",
    "Emphasize that we keep model and hardware fixed, then vary workload reuse and KV-tier pressure.",
  ]);
}

function buildReuseResultsSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "RESULTS",
    "Stock prefix reuse is powerful, but only when the prompt really stays stable",
    "This three-way comparison uses the hardest stock case at 22k tokens and concurrency 4, then compares it with two reuse-heavy controls.",
  );

  addPanel(slide, { left: PAGE.left, top: 184, width: 690, height: 356 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 26, top: 220, width: 630, height: 266 },
    categories: ["Stock", "System prompt reuse", "Aggressive prefix reuse"],
    series: [
      {
        name: "Latency p95 (s)",
        values: [44.89, 10.01, 6.3],
        fill: COLORS.accent,
      },
    ],
    hasLegend: false,
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 16, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "bar", gapWidth: 40 },
    xAxis: {
      min: 0,
      max: 50,
      majorUnit: 10,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });

  const cards = [
    {
      title: "Stock",
      body: "TTFT p95 37.71s\nPrefix hit 0.0%",
      fill: COLORS.accentSoft,
      top: 188,
    },
    {
      title: "System prompt reuse",
      body: "TTFT p95 1.91s\nPrefix hit 90.0%",
      fill: COLORS.tealSoft,
      top: 312,
    },
    {
      title: "Aggressive reuse",
      body: "TTFT p95 0.18s\nPrefix hit 99.99%",
      fill: COLORS.goldSoft,
      top: 436,
    },
  ];

  for (const card of cards) {
    addPanel(slide, { left: 800, top: card.top, width: 332, height: 96 }, card.fill, card.fill);
    addText(
      slide,
      card.title,
      { left: 824, top: card.top + 16, width: 260, height: 24 },
      { fontSize: 20, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      card.body,
      { left: 824, top: card.top + 48, width: 250, height: 34 },
      { fontSize: 18, color: COLORS.muted },
    );
  }

  addText(
    slide,
    "Post-TTFT generation p95: stock 7.18s | system-prompt reuse 9.11s | aggressive reuse 6.13s",
    { left: PAGE.left + 12, top: 536, width: 1040, height: 20 },
    { fontSize: 16, color: COLORS.muted, bold: true },
  );

  addText(
    slide,
    "Takeaway: reuse is a valuable control, but the real opportunity is the low-reuse long-context case where stock prefix caching cannot rescue tail latency.",
    { left: PAGE.left, top: 570, width: 1000, height: 36 },
    { fontSize: 22, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 4);
  setNotes(slide, [
    "Answer the obvious question directly: the original deck did not show post-TTFT generation latency explicitly. It does now.",
    "These generation-phase numbers come from per-request latency minus TTFT on the same request.",
    "Reuse changes TTFT dramatically, while post-first-token behavior is more mixed and worth separating.",
  ]);
}

function buildMissSweepSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "WARM-TIER PRESSURE",
    "The calibrated mid-band miss profile is the right before/after benchmark",
    "We tuned stock vLLM’s existing CPU offload path until the external miss band clearly exercised recovery traffic instead of only local GPU reuse, then stopped the headline sweep at the useful `90%` upper bound.",
  );

  addPanel(slide, { left: PAGE.left, top: 184, width: 650, height: 362 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 24, top: 216, width: 600, height: 280 },
    categories: ["10 stock", "50 stock", "50 calibrated", "90 stock"],
    series: [
      {
        name: "External miss rate (%)",
        values: [25.74, 35.69, 45.65, 93.35],
        fill: COLORS.teal,
      },
    ],
    hasLegend: false,
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 14, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "bar", gapWidth: 34 },
    xAxis: {
      min: 0,
      max: 100,
      majorUnit: 20,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });

  addPanel(slide, { left: 760, top: 184, width: 380, height: 174 }, COLORS.panel);
  addText(
    slide,
    "Chosen profile",
    { left: 786, top: 208, width: 280, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "50 calibrated\n8 prefixes / 14 GiB CPU offload budget\n45.65% external miss rate",
    { left: 786, top: 252, width: 300, height: 84 },
    { fontSize: 18, color: COLORS.muted },
  );

  addPanel(slide, { left: 760, top: 376, width: 380, height: 170 }, COLORS.panel);
  addText(
    slide,
    "Why this one",
    { left: 786, top: 398, width: 180, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "447,732 external prefix queries\n243,360 external hits\nClearly exercises the miss path without jumping straight to worst-case cold behavior",
    { left: 786, top: 440, width: 310, height: 96 },
    { fontSize: 18, color: COLORS.muted },
  );

  addText(
    slide,
    "This gives us a credible stock reference before we start changing vLLM’s warm-tier policy, without over-indexing on near-100% cold-path torture tests.",
    { left: PAGE.left, top: 570, width: 980, height: 32 },
    { fontSize: 21, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 5);
  setNotes(slide, [
    "Explain why the main miss-rate sweep stops at 90 percent.",
    "The calibrated 50 percent profile is the main before-and-after benchmark because it clearly exercises the warm-tier path.",
    "Near-100 percent miss rates are still useful as stress tests, but they are not the main product story.",
  ]);
}

function buildNextStepsSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "FOCUS NOW + FUTURE WORK",
    "Prototype selective caching now, defer broader serving work",
    "The submission win is a real warm-tier policy change inside vLLM. Broader serving and data-plane ideas stay in future work unless the core benchmark is already stable.",
  );

  const colWidth = 350;
  const gap = 22;
  const cols = [
    {
      title: "Prototype now",
      fill: COLORS.accentSoft,
      left: PAGE.left,
      body:
        "• Selective caching: store reusable prompt-prefix KV first\n• Reuse-biased probabilistic eviction, not strict LRU\n• Benchmark against the calibrated 50% profile first\n• Keep 90% as the upper-bound stress case\n• Separate warm-tier gains from reuse gains",
    },
    {
      title: "Future: serving",
      fill: COLORS.tealSoft,
      left: PAGE.left + colWidth + gap,
      body:
        "• Add support for SQL in addition to the KV store\n• Explore distributed low-latency / high-QPS serving\n• Push toward disaggregated prefill/decode where useful\n• Keep the interface friendly to agent workloads",
    },
    {
      title: "Future: data plane",
      fill: COLORS.goldSoft,
      left: PAGE.left + (colWidth + gap) * 2,
      body:
        "• Disaggregated NVMe lower tier using cheaper QLC media\n• Optimize for RDMA and GPUDirect\n• Thread-per-core architecture\n• SPDK / DPDK I/O path\n• Property-based deterministic simulation testing",
    },
  ];

  for (const col of cols) {
    addPanel(slide, { left: col.left, top: 196, width: colWidth, height: 336 }, col.fill, col.fill);
    addText(
      slide,
      col.title,
      { left: col.left + 24, top: 222, width: 220, height: 28 },
      { fontSize: 22, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      col.body,
      { left: col.left + 24, top: 272, width: 286, height: 212 },
      { fontSize: 18, color: COLORS.muted },
    );
  }

  addText(
    slide,
    "Would love to validate on Etched when available, plus Nvidia DGX, Apple MLX, and AMD ROCm + Ryzen systems.",
    { left: PAGE.left, top: 570, width: 1040, height: 32 },
    { fontSize: 19, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 6);
  setNotes(slide, [
    "Near-term prototype focus is selective caching plus reuse-biased probabilistic eviction, not a full distributed system.",
    "Future work includes SQL support, distributed serving, and a disaggregated NVMe lower tier on cheaper QLC media.",
    "Mention the platform wishlist explicitly: Etched when available, Nvidia DGX, Apple MLX, and AMD ROCm plus Ryzen.",
  ]);
}

async function main() {
  if (!REPO_ROOT || !OUTPUT_DIR || !FINAL_PPTX || !PREVIEW_DIR) {
    throw new Error("REPO_ROOT, OUTPUT_DIR, FINAL_PPTX, and PREVIEW_DIR must be set");
  }

  const presentation = Presentation.create({
    slideSize: { width: 1280, height: 720 },
  });

  buildTitleSlide(presentation);
  buildGoalSlide(presentation);
  buildMethodSlide(presentation);
  buildReuseResultsSlide(presentation);
  buildMissSweepSlide(presentation);
  buildNextStepsSlide(presentation);

  await fs.mkdir(PREVIEW_DIR, { recursive: true });

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, "0")}`;
    const png = await presentation.export({ slide, format: "png", scale: 1 });
    await writeBlob(path.join(PREVIEW_DIR, `${stem}.png`), png);

    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(PREVIEW_DIR, `${stem}.layout.json`), await layout.text());
  }

  const montage = await presentation.export({
    format: "webp",
    montage: true,
    scale: 1,
  });
  await writeBlob(path.join(PREVIEW_DIR, "deck-montage.webp"), montage);

  await fs.mkdir(OUTPUT_DIR, { recursive: true });
  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(FINAL_PPTX);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
