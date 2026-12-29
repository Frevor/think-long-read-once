/* ============================================================================
   Swiss Monograph — Zero-Dependency Template Runtime
   Provides: Auto Sticky TOC, Figure Lightbox, BibTeX Copy, Declarative Lab Stage
   ============================================================================ */

document.addEventListener("DOMContentLoaded", () => {
  initStickyToc();
  initLightbox();
  initBibtexCopy();
  if (window.PAPER_LAB_DATA) {
    initLabStage(window.PAPER_LAB_DATA);
  }
});

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/* --- 1. Auto-generated Sticky Left TOC with ScrollSpy --- */
function initStickyToc() {
  const tocList = document.getElementById("tocList");
  if (!tocList) return;
  const headings = Array.from(document.querySelectorAll("main h2[id], main h3[id]"));
  const links = new Map();

  headings.forEach((h) => {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = `#${h.id}`;
    a.textContent = h.textContent.replace(/#$/, "").replace(/^\d+\s*/, "").trim();
    if (h.tagName === "H3") a.classList.add("toc-sub");
    li.appendChild(a);
    tocList.appendChild(li);
    links.set(h.id, a);
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((a) => a.classList.remove("active"));
        links.get(entry.target.id)?.classList.add("active");
      });
    },
    { rootMargin: "-12% 0px -72% 0px", threshold: 0 }
  );

  headings.forEach((h) => observer.observe(h));
  if (headings[0]) links.get(headings[0].id)?.classList.add("active");
}

/* --- 2. Click-to-Enlarge Figure Lightbox --- */
function initLightbox() {
  const lb = document.getElementById("lightbox");
  const stage = document.getElementById("lightboxStage");
  const closeBtn = document.getElementById("lightboxClose");
  if (!lb || !stage) return;

  document.querySelectorAll(".zoomable").forEach((el) => {
    el.addEventListener("click", () => {
      stage.innerHTML = el.innerHTML;
      lb.classList.add("open");
    });
  });

  const close = () => lb.classList.remove("open");
  closeBtn?.addEventListener("click", close);
  lb.addEventListener("click", (e) => { if (e.target === lb) close(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
}

/* --- 3. One-Click BibTeX Copy --- */
function initBibtexCopy() {
  const btn = document.getElementById("copyBibBtn");
  const code = document.getElementById("bibtexCode");
  if (!btn || !code) return;
  const isZh = (document.documentElement.lang || "").toLowerCase().startsWith("zh");
  const idleLabel = isZh ? "复制" : "Copy";
  const copiedLabel = isZh ? "已复制" : "Copied";

  btn.addEventListener("click", async () => {
    try {
      // Blog patch: some embedded browsers never settle the clipboard promise; time out so feedback still shows.
      await Promise.race([
        navigator.clipboard.writeText(code.textContent),
        new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), 800)),
      ]);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = code.textContent;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    btn.textContent = copiedLabel;
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = idleLabel;
      btn.classList.remove("copied");
    }, 1600);
  });
}

/* --- 4. Declarative Dual-Panel Interactive Lab Stage --- */
function initLabStage(data) {
  const switchEl = document.getElementById("methodSwitch");
  const sliderEl = document.getElementById("horizonSlider");
  const driftSvg = document.getElementById("driftSvg");
  const barSvg = document.getElementById("barSvg");
  if (!switchEl || !sliderEl || !driftSvg || !barSvg) return;

  const keys = Object.keys(data.series);
  let activeMethod = keys[0];
  let activeIdx = Math.min(data.defaultIdx ?? 0, data.horizons.length - 1);

  sliderEl.min = 0;
  sliderEl.max = data.horizons.length - 1;
  sliderEl.value = activeIdx;

  // Render method buttons from data
  switchEl.innerHTML = keys
    .map((k, idx) => `<button class="seg-btn${idx === 0 ? " active" : ""}" data-method="${k}">${data.series[k].label}</button>`)
    .join("");

  function render() {
    const m = data.series[activeMethod];
    const hLabel = data.horizons[activeIdx];
    const cMain = cssVar(m.colorVar);
    const cSafeBg = cssVar("--sem-2-bg");

    document.getElementById("horizonVal").textContent = hLabel;
    document.getElementById("driftBadge").textContent = `${data.curveUnitLabel}: ${m.curve[activeIdx].toFixed(2)}${data.curveSuffix || ""}`;
    document.getElementById("accBadge").textContent = `at ${hLabel}`;
    document.getElementById("labNarrative").textContent = m.narrative;
    document.getElementById("mPrimary").textContent = `${m.metric[activeIdx].toFixed(1)}${data.metricSuffix || "%"}`;
    document.getElementById("mSecondary").textContent = m.secondaryMetric;

    // Panel A: Frameless Trajectory SVG
    const W = 480, H = 210, padL = 44, padR = 18, padT = 18, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const [yMin, yMax] = data.yDomain;
    const xAt = (i) => padL + (i / (data.horizons.length - 1)) * plotW;
    const yAt = (v) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    const pathFor = (arr) => arr.map((v, i) => `${i === 0 ? "M" : "L"} ${xAt(i).toFixed(1)} ${yAt(v).toFixed(1)}`).join(" ");

    const xSplit = xAt(data.splitIdx);
    const [sLo, sHi] = data.safeBand;
    let svgL = `
      <rect x="${padL}" y="${yAt(sHi).toFixed(1)}" width="${plotW}" height="${(yAt(sLo) - yAt(sHi)).toFixed(1)}" fill="${cSafeBg}" rx="2"/>
      <text x="${padL + plotW - 4}" y="${(yAt(sHi) + 12).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="10" fill="${cssVar("--sem-2-text")}">${data.safeBandLabel}</text>
      <line x1="${xSplit.toFixed(1)}" y1="${padT}" x2="${xSplit.toFixed(1)}" y2="${padT + plotH}" stroke="#94A3B8" stroke-width="1" stroke-dasharray="3,3"/>
      <text x="${(xSplit + 5).toFixed(1)}" y="${padT + 10}" font-family="IBM Plex Mono, monospace" font-size="10" fill="#64748B">${data.splitLabel}</text>
      <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#111827" stroke-width="1"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#111827" stroke-width="1"/>
    `;

    if (activeMethod !== keys[0]) {
      svgL += `<path d="${pathFor(data.series[keys[0]].curve)}" fill="none" stroke="#CBD5E1" stroke-width="1.6" stroke-dasharray="4,3"/>`;
    }
    svgL += `<path d="${pathFor(m.curve)}" fill="none" stroke="${cMain}" stroke-width="2.4"/>`;
    m.curve.forEach((v, i) => {
      svgL += `<circle cx="${xAt(i).toFixed(1)}" cy="${yAt(v).toFixed(1)}" r="${i === activeIdx ? 5.2 : 3}" fill="${cMain}" stroke="${i === activeIdx ? "#FFFFFF" : "none"}" stroke-width="1.5"/>`;
    });

    data.horizons.forEach((lbl, i) => {
      svgL += `<text x="${xAt(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="11" font-weight="${i === activeIdx ? 600 : 400}" fill="${i === activeIdx ? "#111827" : "#64748B"}">${lbl}</text>`;
    });
    data.yTicks.forEach((val) => {
      svgL += `<text x="${padL - 8}" y="${(yAt(val) + 4).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748B">${val}${data.curveSuffix || ""}</text>`;
    });
    driftSvg.innerHTML = svgL;

    // Panel B: Frameless Comparison Bars SVG
    const BW = 340, BH = 210, bPadL = 34, bPadR = 14, bPadT = 22, bPadB = 34;
    const bW = BW - bPadL - bPadR, bH = BH - bPadT - bPadB;
    const barW = Math.min(56, Math.floor((bW - 24) / (keys.length * 1.45)));
    const gap = (bW - keys.length * barW) / (keys.length + 1);

    let svgR = `
      <line x1="${bPadL}" y1="${bPadT + bH}" x2="${bPadL + bW}" y2="${bPadT + bH}" stroke="#111827" stroke-width="1"/>
      <line x1="${bPadL}" y1="${bPadT}" x2="${bPadL}" y2="${bPadT + bH}" stroke="#111827" stroke-width="1"/>
    `;
    [0, 50, 100].forEach((tick) => {
      const y = bPadT + bH - (tick / 100) * bH;
      svgR += `<text x="${bPadL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748B">${tick}</text>`;
    });
    keys.forEach((k, idx) => {
      const s = data.series[k];
      const val = s.metric[activeIdx];
      const x = bPadL + gap + idx * (barW + gap);
      const h = (val / 100) * bH;
      const y = bPadT + bH - h;
      const isAct = k === activeMethod;
      svgR += `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${h.toFixed(1)}" fill="${isAct ? cssVar(s.colorVar) : "#D8DEE9"}" rx="2"/>
        <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="11.5" font-weight="${isAct ? 600 : 400}" fill="${isAct ? cssVar(s.textVar) : "#64748B"}">${val.toFixed(1)}${data.metricSuffix || "%"}</text>
        <text x="${(x + barW / 2).toFixed(1)}" y="${BH - 12}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="11" font-weight="${isAct ? 600 : 400}" fill="${isAct ? "#111827" : "#64748B"}">${s.label}</text>
      `;
    });
    barSvg.innerHTML = svgR;
  }

  switchEl.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-method]");
    if (!btn) return;
    switchEl.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeMethod = btn.dataset.method;
    render();
  });

  sliderEl.addEventListener("input", (e) => {
    activeIdx = Number(e.target.value);
    render();
  });

  render();
}
