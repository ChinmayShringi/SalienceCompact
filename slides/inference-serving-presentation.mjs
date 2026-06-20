import fs from "node:fs/promises";
import path from "node:path";

const artifactToolModule = await import(
  process.env.ARTIFACT_TOOL_MODULE ||
    "@oai/artifact-tool/dist/artifact_tool.mjs"
);
const { Presentation, PresentationFile } = artifactToolModule;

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
      left: 1160,
      top: 678,
      width: 48,
      height: 20,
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
    { left: PAGE.left, top: PAGE.top + 28, width: 860, height: 80 },
    { fontSize: 30, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    subtitle,
    { left: PAGE.left, top: PAGE.top + 100, width: 980, height: 20 },
    { fontSize: 14, color: COLORS.muted },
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
    "DRAM-backed KV miss recovery for long-context vLLM serving",
    { left: PAGE.left, top: 138, width: 730, height: 180 },
    { fontSize: 50, bold: true, color: COLORS.ink },
  );

  addText(
    slide,
    "Gemma 4 31B on vLLM, measured on a Prime Intellect H100 80GB pod.\nGoal: cut TTFT and token-generation latency once KV no longer fits cleanly in GPU memory.",
    { left: PAGE.left, top: 332, width: 640, height: 100 },
    { fontSize: 22, color: COLORS.muted },
  );

  addPanel(slide, { left: 812, top: 132, width: 320, height: 388 }, COLORS.white);
  addBadge(
    slide,
    "WHAT WE BUILT",
    { left: 840, top: 166, width: 150, height: 26 },
    COLORS.tealSoft,
    COLORS.teal,
  );
  addText(
    slide,
    "A prototype DRAM warm tier for KV misses inside vLLM.",
    { left: 840, top: 214, width: 250, height: 108 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "• Keep model and hardware fixed\n• Change only the KV miss path\n• Measure TTFT and post-TTFT token latency\n• Learn whether policy or plumbing is the limiter",
    { left: 840, top: 330, width: 250, height: 150 },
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
    "State the build succinctly: we prototyped a DRAM-backed warm tier for KV misses inside vLLM, measured on Gemma 4 31B on one H100.",
    "Tell the judges exactly what this project is about: cheaper KV miss recovery without changing the model.",
  ]);
}

function buildGoalSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "PROBLEM",
    "Long-context serving breaks down when KV state no longer fits comfortably on one GPU",
    "Open-weight models are already strong. The next bottleneck is serving efficiency: TTFT, token latency, and expensive recovery after GPU KV misses.",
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
    "• TTFT on long prompts\n• Post-TTFT token generation latency\n• Tail latency at useful concurrency\n• Cost of recovering after a GPU KV miss",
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
    "Core problem: once active KV spills off GPU, miss recovery becomes the serving bottleneck.",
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

function buildArchitectureSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "ARCHITECTURE",
    "Keep weights on GPU, keep hot KV on GPU, and spill colder KV state off GPU",
    "This is the serving shape we are optimizing: hot decode state stays close to compute, while misses restore from cheaper external tiers instead of recomputing long prefixes.",
  );

  const gpu = { left: PAGE.left, top: 182, width: 510, height: 394 };
  const offGpu = { left: 668, top: 182, width: 470, height: 394 };

  addPanel(slide, gpu, "#eef6ff", "#9ec5fe");
  addText(
    slide,
    "GPU node",
    { left: gpu.left + 24, top: gpu.top + 22, width: 180, height: 28 },
    { fontSize: 24, bold: true, color: COLORS.navy },
  );
  addText(
    slide,
    "Gemma 4 31B running on one H100-class accelerator",
    { left: gpu.left + 24, top: gpu.top + 54, width: 340, height: 20 },
    { fontSize: 16, color: COLORS.muted },
  );

  addPanel(
    slide,
    { left: gpu.left + 28, top: gpu.top + 94, width: 454, height: 112 },
    COLORS.teal,
    COLORS.teal,
  );
  addText(
    slide,
    "GPU weights",
    { left: gpu.left + 48, top: gpu.top + 124, width: 220, height: 30 },
    { fontSize: 28, bold: true, color: COLORS.white },
  );
  addText(
    slide,
    "FP8 / quantized model weights resident in HBM\nStable across requests",
    { left: gpu.left + 48, top: gpu.top + 158, width: 320, height: 42 },
    { fontSize: 18, color: "#d9f0ee" },
  );

  addPanel(
    slide,
    { left: gpu.left + 28, top: gpu.top + 228, width: 454, height: 152 },
    COLORS.navy,
    COLORS.navy,
  );
  addText(
    slide,
    "GPU KV cache",
    { left: gpu.left + 48, top: gpu.top + 258, width: 240, height: 30 },
    { fontSize: 28, bold: true, color: COLORS.white },
  );
  addText(
    slide,
    "Active prompt and decode state for in-flight sequences\nHot tier with the lowest latency and the tightest capacity budget\nThis is where long-context pressure becomes painful",
    { left: gpu.left + 48, top: gpu.top + 294, width: 360, height: 86 },
    { fontSize: 18, color: "#dbeafe" },
  );

  addPanel(slide, offGpu, "#fff7ed", "#fdba74");
  addText(
    slide,
    "Off-GPU KV store",
    { left: offGpu.left + 24, top: offGpu.top + 22, width: 240, height: 28 },
    { fontSize: 24, bold: true, color: COLORS.accent },
  );
  addText(
    slide,
    "Hierarchical spill and restore path for colder KV blocks",
    { left: offGpu.left + 24, top: offGpu.top + 54, width: 350, height: 20 },
    { fontSize: 16, color: COLORS.muted },
  );

  const tiers = [
    {
      top: offGpu.top + 92,
      fill: "#fed7aa",
      title: "Warm tier: DDR DRAM",
      body: "First recovery target for evicted KV blocks",
    },
    {
      top: offGpu.top + 186,
      fill: "#ffedd5",
      title: "Capacity tier: local NVMe",
      body: "Cheap larger spill tier below DRAM",
    },
    {
      top: offGpu.top + 280,
      fill: "#ffe4e6",
      title: "Shared tier: NVMe over RDMA",
      body: "RoCE v2-backed disaggregated capacity",
    },
  ];

  for (const tier of tiers) {
    addPanel(
      slide,
      { left: offGpu.left + 24, top: tier.top, width: 422, height: 74 },
      tier.fill,
      tier.fill,
    );
    addText(
      slide,
      tier.title,
      { left: offGpu.left + 44, top: tier.top + 16, width: 280, height: 24 },
      { fontSize: 21, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      tier.body,
      { left: offGpu.left + 44, top: tier.top + 42, width: 300, height: 18 },
      { fontSize: 16, color: COLORS.muted },
    );
  }

  slide.shapes.add({
    geometry: "rect",
    position: { left: 588, top: 348, width: 74, height: 8 },
    fill: COLORS.teal,
    line: { style: "solid", fill: COLORS.teal, width: 0 },
  });
  slide.shapes.add({
    geometry: "chevron",
    position: { left: 646, top: 334, width: 22, height: 36 },
    fill: COLORS.teal,
    line: { style: "solid", fill: COLORS.teal, width: 0 },
  });
  addText(
    slide,
    "Evict colder KV",
    { left: 534, top: 314, width: 140, height: 20 },
    { fontSize: 16, bold: true, color: COLORS.teal },
  );

  slide.shapes.add({
    geometry: "rect",
    position: { left: 592, top: 404, width: 70, height: 8 },
    fill: COLORS.accent,
    line: { style: "solid", fill: COLORS.accent, width: 0 },
  });
  slide.shapes.add({
    geometry: "chevron",
    position: { left: 586, top: 390, width: 22, height: 36 },
    fill: COLORS.accent,
    line: { style: "solid", fill: COLORS.accent, width: 0 },
    flipH: true,
  });
  addText(
    slide,
    "Restore on KV miss",
    { left: 510, top: 424, width: 166, height: 20 },
    { fontSize: 16, bold: true, color: COLORS.accent },
  );

  addText(
    slide,
    "Message: weights stay put, KV state keeps evolving, and the systems problem is making the miss path cheap enough that long-context decode still feels fast.",
    { left: PAGE.left, top: 596, width: 1050, height: 44 },
    { fontSize: 22, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 6);
  setNotes(slide, [
    "This is the serving architecture slide: weights remain fixed in GPU memory while KV state is constantly produced, evicted, and sometimes restored.",
    "The optimization target is not the weights path. It is the KV miss path between GPU HBM and the off-GPU tiers.",
    "Say explicitly that inference writes KV state too, not just reads it.",
  ]);
}

function buildMemoryTableSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "MEMORY TIERS",
    "The storage ladder is really a latency-versus-capacity table",
    "The point of the warm tier is to land in a much better part of this table than remote or colder storage, while still buying much more capacity than HBM alone.",
  );

  const table = { left: PAGE.left, top: 182, width: 1064, height: 414 };
  addPanel(slide, table, COLORS.white);

  const headers = [
    { text: "Memory type", left: table.left + 24, width: 180 },
    { text: "Technology / placement", left: table.left + 246, width: 360 },
    { text: "Avg latency", left: table.left + 666, width: 150 },
    { text: "Typical capacity", left: table.left + 856, width: 180 },
  ];

  slide.shapes.add({
    geometry: "roundRect",
    position: { left: table.left + 12, top: table.top + 14, width: table.width - 24, height: 56 },
    fill: COLORS.slate,
    line: { style: "solid", fill: COLORS.slate, width: 0 },
    borderRadius: "rounded-xl",
  });

  for (const header of headers) {
    addText(
      slide,
      header.text,
      { left: header.left, top: table.top + 30, width: header.width, height: 20 },
      { fontSize: 18, bold: true, color: COLORS.ink },
    );
  }

  const rows = [
    ["SRAM", "On-die SRAM / cache structures closest to compute", "~1-10 ns", "~MBs to low 100s MB"],
    ["HBM", "Accelerator-attached HBM holding weights and hot KV", "~100-500 ns", "~40-200 GB"],
    ["DDR", "Host DDR4 / DDR5 DRAM warm tier", "~50-150 ns local", "~128 GB to multi-TB"],
    ["NVMe", "Local PCIe flash spill tier", "~80-300 us", "~100+ TB"],
    ["NVMe-over-RDMA", "RoCE v2-backed remote NVMe capacity", "~100-500 us+", "multi-TB to PB-scale"],
  ];

  const rowFills = ["#ecfeff", "#eff6ff", "#f5f3ff", "#fff7ed", "#fff1f2"];
  const rowColors = ["#155e75", "#1d4ed8", "#6d28d9", "#c2410c", "#be123c"];

  for (const [index, row] of rows.entries()) {
    const top = table.top + 84 + index * 64;
    slide.shapes.add({
      geometry: "roundRect",
      position: { left: table.left + 12, top, width: table.width - 24, height: 52 },
      fill: rowFills[index],
      line: { style: "solid", fill: rowFills[index], width: 0 },
      borderRadius: "rounded-lg",
    });
    addText(
      slide,
      row[0],
      { left: table.left + 24, top: top + 14, width: 180, height: 20 },
      { fontSize: 19, bold: true, color: rowColors[index] },
    );
    addText(
      slide,
      row[1],
      { left: table.left + 246, top: top + 14, width: 360, height: 20 },
      { fontSize: 16, color: COLORS.ink },
    );
    addText(
      slide,
      row[2],
      { left: table.left + 666, top: top + 14, width: 150, height: 20 },
      { fontSize: 18, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      row[3],
      { left: table.left + 856, top: top + 14, width: 180, height: 20 },
      { fontSize: 18, bold: true, color: COLORS.ink },
    );
  }

  addPanel(slide, { left: PAGE.left, top: 614, width: 1064, height: 74 }, COLORS.panel);
  addText(
    slide,
    "Interpretation",
    { left: PAGE.left + 24, top: 638, width: 160, height: 24 },
    { fontSize: 22, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "HBM is where we want active KV to live. DDR is the first serious recovery tier. NVMe and NVMe-over-RDMA are capacity wins, but their miss costs are much less forgiving.",
    { left: PAGE.left + 220, top: 638, width: 810, height: 24 },
    { fontSize: 18, color: COLORS.muted },
  );

  addFooter(slide, 7);
  setNotes(slide, [
    "This slide should reduce confusion by turning the hierarchy into a table instead of a pyramid.",
    "Emphasize that the exact numbers vary, but the order of magnitude is what matters for the architecture decision.",
    "The key design idea is that DDR DRAM is much closer to HBM than NVMe is, while still being much larger than HBM.",
  ]);
}

function buildMethodSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "APPROACH",
    "Keep model and hardware fixed, then isolate the KV-miss recovery path",
    "Benchmark Gemma 4 31B on one H100, then compare stock vLLM against our DRAM-backed warm-tier policy on the same long-context workload.",
  );

  const cardWidth = 348;
  const top = 190;
  const gap = 22;
  const titles = [
    ["Fixed", "Model: Gemma 4 31B\nGPU: 1x H100 80GB\nServing stack: vLLM\nSame dtype and output length"],
    ["Change", "Turn on DRAM warm-tier KV storage\nApply a reuse-biased policy\nKeep the same long-context traffic"],
    ["Metrics", "TTFT p95\nEnd-to-end latency p95\nPost-TTFT token latency\nReload and spill volume"],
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
    "Unmodified vLLM behavior. This is the real production-grade before-state, not a strawman.",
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
    "Current vLLM offload connector plus our prototype DRAM-backed warm tier. This isolates whether smarter KV recovery helps.",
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
    "APPENDIX",
    "Prefix reuse is a strong control, but it is not the main warm-tier story",
    "Useful for discussion and Q&A: this shows what stock vLLM already gets for free when prompts become highly reusable.",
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

  addText(
    slide,
    "Units: seconds",
    { left: PAGE.left + 28, top: 194, width: 160, height: 18 },
    { fontSize: 14, color: COLORS.muted, bold: true },
  );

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

  addFooter(slide, 13, "Appendix");
  setNotes(slide, [
    "Answer the obvious question directly: the original deck did not show post-TTFT generation latency explicitly. It does now.",
    "These generation-phase numbers come from per-request latency minus TTFT on the same request.",
    "Reuse changes TTFT dramatically, while post-first-token behavior is more mixed and worth separating.",
  ]);
}

function buildGenerationLatencySlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "APPENDIX",
    "Post-TTFT generation latency is a supporting discussion metric",
    "Useful for Q&A: this isolates generation-phase latency after TTFT so we can separate first-token wins from the rest of decoding.",
  );

  addPanel(slide, { left: PAGE.left, top: 184, width: 690, height: 356 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 26, top: 220, width: 630, height: 266 },
    categories: ["Stock", "System prompt reuse", "Aggressive reuse"],
    series: [
      {
        name: "Post-TTFT generation p95 (s)",
        values: [7.18, 9.11, 6.13],
        fill: COLORS.teal,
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
      max: 10,
      majorUnit: 2,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });

  addText(
    slide,
    "Units: seconds",
    { left: PAGE.left + 28, top: 194, width: 160, height: 18 },
    { fontSize: 14, color: COLORS.muted, bold: true },
  );

  addPanel(slide, { left: 800, top: 184, width: 332, height: 148 }, COLORS.panel);
  addText(
    slide,
    "Definition",
    { left: 824, top: 208, width: 180, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "Generation latency = total request latency minus TTFT, measured per request and summarized at p95.",
    { left: 824, top: 248, width: 260, height: 64 },
    { fontSize: 18, color: COLORS.muted },
  );

  addPanel(slide, { left: 800, top: 352, width: 332, height: 196 }, COLORS.panel);
  addText(
    slide,
    "Takeaway",
    { left: 824, top: 376, width: 160, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "Prefix reuse changes TTFT much more dramatically than it changes the rest of decoding. That is exactly why the miss-path story should focus on long-context recovery, not only first-token wins.",
    { left: 824, top: 416, width: 264, height: 114 },
    { fontSize: 17, color: COLORS.muted },
  );

  addText(
    slide,
    "This is the missing companion metric to TTFT: how much latency remains after the request is already underway.",
    { left: PAGE.left, top: 570, width: 1000, height: 32 },
    { fontSize: 21, bold: true, color: COLORS.navy },
  );

  addText(
    slide,
    "Caveat: this includes queued decode time after the first token, so it is not a pure inter-token kernel metric.",
    { left: PAGE.left, top: 544, width: 1040, height: 18 },
    { fontSize: 14, color: COLORS.muted },
  );

  addFooter(slide, 14, "Appendix");
  setNotes(slide, [
    "This slide exists specifically to answer the question of additional token generation latency after TTFT.",
    "Define it plainly: total request latency minus TTFT on the same request, then summarized at p95.",
    "The point is that TTFT and post-TTFT latency are related but distinct; reuse helps TTFT the most, while decode-phase latency moves less dramatically.",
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

  addText(
    slide,
    "Units: percent",
    { left: PAGE.left + 28, top: 190, width: 160, height: 18 },
    { fontSize: 14, color: COLORS.muted, bold: true },
  );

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

  addFooter(slide, 8);
  setNotes(slide, [
    "Explain why the main miss-rate sweep stops at 90 percent.",
    "The calibrated 50 percent profile is the main before-and-after benchmark because it clearly exercises the warm-tier path.",
    "Near-100 percent miss rates are still useful as stress tests, but they are not the main product story.",
  ]);
}

function buildXLMissProfileOverviewSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "XL MISS PROFILE",
    "Use one slide for the headline metrics",
    "Same workload in all three cases: Gemma 4 31B, 26k context, concurrency 4, rotating-prefix reuse. The point is to show why the calibrated mid-band case is the best benchmark.",
  );

  addPanel(slide, { left: PAGE.left, top: 186, width: 520, height: 310 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 24, top: 220, width: 470, height: 220 },
    categories: ["10% target", "50% target", "99% target"],
    series: [
      {
        name: "TTFT p95 (s)",
        values: [1.08, 7.63, 8.45],
        fill: COLORS.accent,
      },
    ],
    hasLegend: false,
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 14, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "bar", gapWidth: 42 },
    xAxis: {
      min: 0,
      max: 10,
      majorUnit: 2,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });
  addText(
    slide,
    "TTFT p95 (seconds)",
    { left: PAGE.left + 26, top: 196, width: 220, height: 22 },
    { fontSize: 22, bold: true, color: COLORS.ink },
  );

  addPanel(slide, { left: 620, top: 186, width: 520, height: 310 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: 644, top: 220, width: 470, height: 220 },
    categories: ["10% target", "50% target", "99% target"],
    series: [
      {
        name: "Latency p95 (s)",
        values: [4.39, 10.85, 12.47],
        fill: COLORS.teal,
      },
    ],
    hasLegend: false,
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 14, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "bar", gapWidth: 42 },
    xAxis: {
      min: 0,
      max: 14,
      majorUnit: 2,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });
  addText(
    slide,
    "Latency p95 (seconds)",
    { left: 646, top: 196, width: 240, height: 22 },
    { fontSize: 22, bold: true, color: COLORS.ink },
  );

  addPanel(slide, { left: PAGE.left, top: 522, width: 1068, height: 120 }, COLORS.panel);
  addText(
    slide,
    "Throughput",
    { left: PAGE.left + 24, top: 546, width: 120, height: 24 },
    { fontSize: 22, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "10% target: 29.97 tok/s   |   50% target: 13.17 tok/s   |   99% target: 12.60 tok/s",
    { left: PAGE.left + 160, top: 548, width: 720, height: 22 },
    { fontSize: 19, color: COLORS.muted },
  );
  addText(
    slide,
    "Reading it: 10% is too easy, 99% is mostly stress, and 50% is the first profile that clearly shows the real miss-recovery penalty without turning into a cold-path torture test.",
    { left: PAGE.left + 24, top: 580, width: 980, height: 36 },
    { fontSize: 18, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 9);
  setNotes(slide, [
    "This is the cleaned-up headline slide: only TTFT, end-to-end latency, and throughput.",
    "Say the interpretation out loud: 10 percent is too soft, 99 percent is useful for stress, and 50 percent is the best decision-making benchmark.",
    "Do not explain offload bytes on this slide. Save that for the next slide.",
  ]);
}

function buildXLMissProfileStorageSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "MISS-PATH TRAFFIC",
    "Use a second slide for the storage behavior underneath those metrics",
    "This isolates the actual offload and reload movement so the audience can see why the mid-band case is the one we should optimize against.",
  );

  addPanel(slide, { left: PAGE.left, top: 186, width: 640, height: 360 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 24, top: 220, width: 590, height: 260 },
    categories: ["10% target", "50% target", "99% target"],
    series: [
      {
        name: "CPU→GPU load (GiB)",
        values: [0.0, 28.7, 2.2],
        fill: COLORS.teal,
      },
      {
        name: "GPU→CPU store (GiB)",
        values: [0.0, 77.0, 133.3],
        fill: COLORS.gold,
      },
    ],
    hasLegend: true,
    legend: {
      position: "bottom",
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 13, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "bar", gapWidth: 34 },
    xAxis: {
      min: 0,
      max: 150,
      majorUnit: 25,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });
  addText(
    slide,
    "KV offload volume (GiB)",
    { left: PAGE.left + 24, top: 196, width: 260, height: 22 },
    { fontSize: 22, bold: true, color: COLORS.ink },
  );

  addPanel(slide, { left: 736, top: 186, width: 404, height: 360 }, COLORS.panel);
  addText(
    slide,
    "Per-profile readout",
    { left: 760, top: 212, width: 220, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );

  const details = [
    {
      color: "#2563eb",
      name: "10% target",
      body: "External miss rate 100.0%\nNo meaningful offload traffic yet\nMostly a too-easy control case",
      top: 254,
    },
    {
      color: "#f59e0b",
      name: "50% target",
      body: "External miss rate 45.6%\n28.7 GiB reload / 77.0 GiB eviction\nThis is the main before/after benchmark",
      top: 344,
    },
    {
      color: "#dc2626",
      name: "99% target",
      body: "External miss rate 96.3%\n2.2 GiB reload / 133.3 GiB eviction\nGreat stress test, not the main product story",
      top: 434,
    },
  ];

  for (const item of details) {
    addPanel(
      slide,
      { left: 760, top: item.top, width: 352, height: 72 },
      COLORS.white,
      COLORS.white,
    );
    slide.shapes.add({
      geometry: "roundRect",
      position: { left: 778, top: item.top + 18, width: 14, height: 14 },
      fill: item.color,
      line: { style: "solid", fill: item.color, width: 0 },
      borderRadius: "rounded-sm",
    });
    addText(
      slide,
      item.name,
      { left: 806, top: item.top + 14, width: 160, height: 20 },
      { fontSize: 20, bold: true, color: COLORS.ink },
    );
    addText(
      slide,
      item.body,
      { left: 806, top: item.top + 38, width: 270, height: 30 },
      { fontSize: 14, color: COLORS.muted },
    );
  }

  addText(
    slide,
    "This is the hidden story under the benchmark: the calibrated 50% case is the first one with substantial bidirectional movement, so it is the best target for warm-tier policy work inside vLLM.",
    { left: PAGE.left, top: 574, width: 1040, height: 36 },
    { fontSize: 20, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 10);
  setNotes(slide, [
    "This slide exists to explain the storage traffic, not the user-visible latency.",
    "The key point is that 50 percent is the first balanced case with real reloads and real evictions.",
    "99 percent mostly increases stress and eviction volume, which is interesting technically but not the core benchmark we should lead with.",
  ]);
}

function buildWarmTierOutcomeSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "RESULTS",
    "Measured TTFT and end-to-end latency: the first DRAM warm-tier policy is tied with stock",
    "This is the key honest result from the real H100 benchmark: the warm-tier path is exercised heavily, but the first policy does not yet materially beat stock vLLM offload.",
  );

  addPanel(slide, { left: PAGE.left, top: 198, width: 650, height: 330 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 26, top: 230, width: 600, height: 232 },
    categories: ["Stock offload (lru)", "Warm-tier policy (reuse_lru)"],
    series: [
      {
        name: "Latency p95 (s)",
        values: [10.83, 10.84],
        fill: COLORS.accent,
      },
      {
        name: "TTFT p95 (s)",
        values: [7.66, 7.64],
        fill: COLORS.teal,
      },
    ],
    hasLegend: true,
    legend: {
      position: "bottom",
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 13, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "bar", gapWidth: 36 },
    xAxis: {
      min: 0,
      max: 12,
      majorUnit: 2,
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    yAxis: {
      textStyle: { fontSize: 16, fill: COLORS.ink },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });

  addText(
    slide,
    "Units: seconds",
    { left: PAGE.left + 28, top: 204, width: 160, height: 18 },
    { fontSize: 14, color: COLORS.muted, bold: true },
  );

  addPanel(slide, { left: 760, top: 198, width: 380, height: 128 }, COLORS.panel);
  addText(
    slide,
    "Proof",
    { left: 786, top: 220, width: 180, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "447k external queries\n243k external hits\n30.8 GB reload\n82.7 GB spill",
    { left: 786, top: 258, width: 240, height: 72 },
    { fontSize: 17, color: COLORS.muted },
  );

  addPanel(slide, { left: 760, top: 344, width: 380, height: 184 }, COLORS.panel);
  addText(
    slide,
    "Takeaway",
    { left: 786, top: 366, width: 180, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "The plumbing works.\nThe first policy is tied with stock.\nThe next win is smarter admission and eviction, not more plumbing.",
    { left: 786, top: 406, width: 300, height: 106 },
    { fontSize: 17, color: COLORS.muted },
  );

  addText(
    slide,
    "Bitter Lesson implication: handcrafted cache heuristics are often workload-fragile. The durable path is a scalable warm-tier mechanism plus adaptive policy on top.",
    { left: PAGE.left, top: 552, width: 1040, height: 44 },
    { fontSize: 21, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 4);
  setNotes(slide, [
    "Lead with honesty and credibility: we built the real path and exercised it heavily.",
    "Point to the hundreds of thousands of external queries and hits to show this is not a toy or mock benchmark.",
    "Then make the key judgment call: the limiting factor now appears to be policy quality, not whether the basic DRAM warm-tier path can exist.",
  ]);
}

function buildMissLatencyModelSlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "MISS-LATENCY MODEL",
    "We can simulate KV-miss latency with a calibrated random distribution",
    "If we know the target p50 and p99 miss penalty, we can sample per-miss restore latency and estimate how much a better DRAM path would help before the full implementation is ready.",
  );

  addPanel(slide, { left: PAGE.left, top: 184, width: 514, height: 340 }, COLORS.white);
  addText(
    slide,
    "Simple approach",
    { left: PAGE.left + 26, top: 210, width: 220, height: 28 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "1. Measure miss count per request\n2. Pick a miss-latency distribution\n3. Sample a penalty for each miss\n4. Add penalties into TTFT or decode path\n5. Compare baseline versus improved distribution",
    { left: PAGE.left + 26, top: 256, width: 430, height: 170 },
    { fontSize: 19, color: COLORS.muted },
  );
  addText(
    slide,
    "Good default: log-normal or two-mode mixture, because real miss costs are positive and heavy-tailed.",
    { left: PAGE.left + 26, top: 438, width: 440, height: 54 },
    { fontSize: 18, bold: true, color: COLORS.accent },
  );

  addPanel(slide, { left: 620, top: 184, width: 520, height: 340 }, COLORS.panel);
  addText(
    slide,
    "Example calibration",
    { left: 646, top: 210, width: 240, height: 56 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "Baseline miss penalty:\np50 = 45 ms, p99 = 220 ms\n\nCandidate improved path:\np50 = 18 ms, p99 = 70 ms\n\nThen simulate each request by:\nrequest latency = fixed work + sum(sampled miss penalties)",
    { left: 646, top: 290, width: 360, height: 150 },
    { fontSize: 17, color: COLORS.muted },
  );
  addText(
    slide,
    "Use this for scenario analysis, not for claiming measured production gains.",
    { left: 646, top: 472, width: 430, height: 28 },
    { fontSize: 16, color: COLORS.navy, bold: true },
  );

  addText(
    slide,
    "Best use: drive a Monte Carlo overlay on the real benchmark traces, using the observed miss counts and swapping only the miss-latency distribution.",
    { left: PAGE.left, top: 558, width: 1060, height: 34 },
    { fontSize: 20, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 11);
  setNotes(slide, [
    "Answer the natural next question: how do we estimate upside before the optimized path is fully built?",
    "The cleanest method is Monte Carlo over real traces: keep the measured request structure and miss counts, then replace the miss-penalty distribution with baseline and candidate assumptions.",
    "Stress that this is for scenario analysis and prioritization, not for claiming measured gains.",
  ]);
}

function buildDelaySensitivitySlide(presentation) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.bg;
  addSectionHeader(
    slide,
    "RESULTS",
    "Post-TTFT token generation latency is highly sensitive to restore-latency tails",
    "Synthetic miss-latency injection shows the next bottleneck: tail-heavy warm-tier restores hurt token generation much more than TTFT.",
  );

  addPanel(slide, { left: PAGE.left, top: 184, width: 720, height: 350 }, COLORS.white);
  slide.charts.add("bar", {
    position: { left: PAGE.left + 24, top: 222, width: 662, height: 244 },
    categories: ["fast_dram", "moderate_tail", "heavy_tail", "stress_tail"],
    series: [
      {
        name: "TTFT-like latency (ms)",
        values: [2752, 2752, 2752, 2752],
        fill: COLORS.teal,
      },
      {
        name: "Post-TTFT generation latency (ms)",
        values: [184, 583, 2031, 3628],
        fill: COLORS.accent,
      },
    ],
    hasLegend: true,
    legend: {
      position: "bottom",
      textStyle: { fontSize: 14, fill: COLORS.muted },
    },
    dataLabels: {
      showValue: true,
      position: "outEnd",
      textStyle: { fontSize: 12, fill: COLORS.ink, bold: true },
    },
    barOptions: { direction: "col", gapWidth: 40, overlap: 0 },
    xAxis: {
      textStyle: { fontSize: 14, fill: COLORS.ink },
    },
    yAxis: {
      min: 0,
      max: 4000,
      majorUnit: 1000,
      textStyle: { fontSize: 14, fill: COLORS.muted },
      majorGridlines: { style: "solid", fill: COLORS.slate, width: 1 },
    },
    plotAreaFill: COLORS.white,
    chartFill: COLORS.white,
  });
  addText(
    slide,
    "Units: milliseconds",
    { left: PAGE.left + 28, top: 190, width: 180, height: 18 },
    { fontSize: 14, color: COLORS.muted, bold: true },
  );

  addPanel(slide, { left: 826, top: 184, width: 314, height: 166 }, COLORS.panel);
  addText(
    slide,
    "Miss-tail model",
    { left: 850, top: 208, width: 220, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "From single-digit ms restores\nup to hundreds of ms at the tail.\n\nThis lets us ask how much token generation degrades as restore latency gets worse.",
    { left: 850, top: 248, width: 246, height: 110 },
    { fontSize: 15, color: COLORS.muted },
  );

  addPanel(slide, { left: 826, top: 370, width: 314, height: 164 }, COLORS.panel);
  addText(
    slide,
    "Takeaway",
    { left: 850, top: 394, width: 150, height: 24 },
    { fontSize: 24, bold: true, color: COLORS.ink },
  );
  addText(
    slide,
    "TTFT barely moves, but token-generation latency explodes once restores get tail-heavy. The real product requirement is low p99 restore latency.",
    { left: 850, top: 434, width: 246, height: 92 },
    { fontSize: 15, color: COLORS.muted },
  );

  addText(
    slide,
    "Result: the next optimization target is not just offloading KV, but keeping restore latency consistently low at the tail.",
    { left: PAGE.left, top: 560, width: 1020, height: 34 },
    { fontSize: 21, bold: true, color: COLORS.navy },
  );

  addFooter(slide, 5);
  setNotes(slide, [
    "Use this slide to make the next opportunity obvious.",
    "TTFT stays flat here because the injected delay only hits restores during revisits.",
    "What blows up is post-TTFT token generation latency, which is why low p99 restore latency should be the next optimization target.",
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

  addFooter(slide, 12);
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
  buildWarmTierOutcomeSlide(presentation);
  buildDelaySensitivitySlide(presentation);
  buildArchitectureSlide(presentation);
  buildMemoryTableSlide(presentation);
  buildMissSweepSlide(presentation);
  buildXLMissProfileOverviewSlide(presentation);
  buildXLMissProfileStorageSlide(presentation);
  buildMissLatencyModelSlide(presentation);
  buildNextStepsSlide(presentation);
  buildReuseResultsSlide(presentation);
  buildGenerationLatencySlide(presentation);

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
