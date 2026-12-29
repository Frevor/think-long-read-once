/* ============================================================================
   Think Long, Read Once — blog widgets
   Two small interactive explorers built on the template's .lab-stage shell.
   Every number below is copied from the paper (sources noted per block);
   nothing is simulated or interpolated.
   ============================================================================ */

(function () {
  "use strict";

  const LANG = (document.documentElement.lang || "en").toLowerCase().startsWith("zh") ? "zh" : "en";
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const MONO = "IBM Plex Mono, ui-monospace, monospace";
  const INK = "#111827", MUTED = "#64748B", GRID = "#E8EDF4";

  /* ------------------------------------------------------------------------
     DATA
     ------------------------------------------------------------------------ */

  // Appendix C.5, Table C.4(b): empirical post-hoc beta-sharpening on the same
  // N = 97 frozen hop-2+ misreads (82 negative-margin / 15 positive-margin).
  // beta = 1 is the unmodified static cache (every branch is a misread).
  // Reference: all-layer sparse K+V refresh repairs 86.6% (Table 2).
  const SHARPEN = {
    betas: ["1", "1.5", "2", "4", "8"],
    sparseKV: 86.6,
    modes: {
      all: {
        all: [0, 17.5, 21.6, 11.3, 7.2],
        neg: [0, 17.1, 19.5, 8.5, 6.1],
        pos: [0, 20.0, 33.3, 26.7, 13.3],
        attn: [14.3, 18.1, 18.8, 16.2, 13.1],
        margin: [-1.82, -2.51, -3.46, -8.34, -19.47],
      },
      calib9: {
        all: [0, 13.4, 16.5, 19.6, 18.6],
        neg: [0, 9.8, 11.0, 13.4, 12.2],
        pos: [0, 33.3, 46.7, 53.3, 53.3],
        attn: [14.3, 18.3, 20.1, 21.8, 22.4],
        margin: [-1.82, -2.75, -3.68, -7.44, -14.99],
      },
    },
  };

  // Section 5.2 + Appendix C.3: trailing replay span sweep on the same N = 97
  // branches with all-layer sparse K+V on the mentioned rows. "Full" replays the
  // whole reasoning prefix (458 tokens on average). Co-alignment = the
  // dq.dk interaction term of Eq. (4), +10.35 nats in total.
  const REPLAY = {
    spans: ["1", "8", "16", "32", "64", "Full"],
    repair: [3.1, 18.6, 19.6, 28.9, 50.5, 86.6],
    attn: [2.1, 8.0, 10.6, 15.8, 34.7, 64.8],
    margin: [-5.47, -3.75, -3.14, -2.5, -0.55, 2.28],
    direct: [0.35, 2.41, 3.13, 3.88, 6.29, 10.35],
    total: 10.35,
    tokens: [0, 7.0, 15.0, 31.0, 62.9, 458],
    fullTokens: 458,
  };

  /* ------------------------------------------------------------------------
     STRINGS
     ------------------------------------------------------------------------ */

  const T = {
    en: {
      modeAll: "All heads",
      modeCalib: "9 retrieval heads",
      neg: "Distractor",
      negN: "leads (82)",
      pos: "Target",
      posN: "leads (15)",
      allBar: "All",
      allN: "(97)",
      kv: "Sparse",
      kvN: "K+V (97)",
      kvRef: "Sparse K+V refresh 86.6%",
      xBeta: "sharpening β",
      yRepair: "repair %",
      legAll: "All 97 misreads",
      legNeg: "Distractor leads (margin < 0)",
      legPos: "Target leads (margin > 0)",
      legKV: "Sparse K+V refresh",
      badgeA: (b) => `β = ${b}`,
      badgeB: (b) => `at β = ${b}`,
      sharpenNarr: (mode, b, d, i) =>
        b === "1"
          ? "β = 1 is the frozen cache itself: by construction every one of these 97 branches is a misread. Drag right to sharpen attention."
          : `${mode} at β = ${b} repairs ${d.all[i].toFixed(1)}% of misreads: ${d.neg[i].toFixed(1)}% where a distractor already leads, ${d.pos[i].toFixed(1)}% where the target leads. Refreshing 0.23% of the cache repairs 86.6%.`,
      spanX: "replayed tokens w",
      legRepair: "Next-hop repair",
      legAttn: "9-head target attention",
      coTitle: "Co-alignment available (of +10.35 nats)",
      coIn: "built inside the window",
      coOut: "needs earlier tokens",
      costTitle: "Replay cost (tokens)",
      badgeSpan: (w) => (w === "Full" ? "full prefix" : `w = ${w}`),
      replayNarr: (w, i) => {
        if (w === "1") return "Overwrite the mentioned rows at the failing token and decode immediately: only 3.1% repaired (0% on Qwen3). Just +0.35 of the +10.35-nat co-alignment exists yet.";
        if (w === "64") return "Replay the last 64 tokens: 50.5% pooled, and 92.0% on Magistral-24B, whose bridge entities first appear about 38 tokens before the failing lookup. The query needs the hop onset to rotate.";
        if (w === "Full") return "Replay the whole reasoning prefix (458 tokens on average): 86.6% repaired. Native refresh at hop onset would get this for free, since that reasoning happens anyway.";
        return `Replay the last ${w} tokens: ${REPLAY.repair[i].toFixed(1)}% repaired. Co-alignment keeps building with every replayed reasoning token.`;
      },
      tok: (t, saved) => (t === 0 ? "0 tokens (no replay)" : t >= 458 ? "≈458 tokens (full prefix)" : `${t.toFixed(t % 1 ? 1 : 0)} tokens · ${saved}% less replay compute`),
    },
    zh: {
      modeAll: "全部注意力头",
      modeCalib: "9 个检索头",
      neg: "干扰项",
      negN: "领先 (82)",
      pos: "目标",
      posN: "领先 (15)",
      allBar: "全部",
      allN: "(97)",
      kv: "稀疏",
      kvN: "K+V (97)",
      kvRef: "稀疏 K+V 刷新 86.6%",
      xBeta: "锐化系数 β",
      yRepair: "修复率 %",
      legAll: "全部 97 个误读",
      legNeg: "干扰项领先（margin < 0）",
      legPos: "目标领先（margin > 0）",
      legKV: "稀疏 K+V 刷新",
      badgeA: (b) => `β = ${b}`,
      badgeB: (b) => `β = ${b} 时`,
      sharpenNarr: (mode, b, d, i) =>
        b === "1"
          ? "β = 1 就是冻结的缓存本身：这 97 个分支按定义全部误读。向右拖动以锐化注意力。"
          : `${mode}在 β = ${b} 时修复 ${d.all[i].toFixed(1)}% 的误读：干扰项已领先的分支仅 ${d.neg[i].toFixed(1)}%，目标领先的分支 ${d.pos[i].toFixed(1)}%。而只刷新 0.23% 的缓存可修复 86.6%。`,
      spanX: "重放 token 数 w",
      legRepair: "下一跳修复率",
      legAttn: "9 头目标注意力",
      coTitle: "已形成的协同对齐（总计 +10.35 nats）",
      coIn: "窗口内形成",
      coOut: "依赖更早的 token",
      costTitle: "重放开销（token）",
      badgeSpan: (w) => (w === "Full" ? "完整前缀" : `w = ${w}`),
      replayNarr: (w, i) => {
        if (w === "1") return "在出错的 token 处直接覆盖被提及的行、立即解码：只修复 3.1%（Qwen3 上为 0%）。此时 +10.35 nats 的协同对齐只形成了 +0.35。";
        if (w === "64") return "重放最后 64 个 token：总体修复 50.5%，Magistral-24B 达到 92.0%，因为它的桥接实体平均在出错前约 38 个 token 就已出现。query 需要覆盖这一跳的起点才能转过来。";
        if (w === "Full") return "重放整个推理前缀（平均 458 个 token）：修复 86.6%。如果在每一跳开始时原生刷新，这段推理本来就会发生，不需要额外重放。";
        return `重放最后 ${w} 个 token：修复 ${REPLAY.repair[i].toFixed(1)}%。每多重放一个推理 token，协同对齐就多形成一些。`;
      },
      tok: (t, saved) => (t === 0 ? "0 个 token（不重放）" : t >= 458 ? "约 458 个 token（完整前缀）" : `${t.toFixed(t % 1 ? 1 : 0)} 个 token · 重放计算减少 ${saved}%`),
    },
  }[LANG];

  /* ------------------------------------------------------------------------
     SVG HELPERS
     ------------------------------------------------------------------------ */

  const txt = (x, y, s, o = {}) =>
    `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" font-family="${o.font || MONO}" font-size="${o.size || 10.5}" ` +
    `font-weight="${o.weight || 400}" fill="${o.fill || MUTED}" text-anchor="${o.anchor || "start"}">${s}</text>`;
  const line = (x1, y1, x2, y2, stroke, w = 1, dash = "") =>
    `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="${w}"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
  const path = (pts, stroke, w, dash = "") =>
    `<path d="${pts.map((p, i) => `${i ? "L" : "M"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ")}" fill="none" stroke="${stroke}" stroke-width="${w}" stroke-linejoin="round"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;

  function axesFrame(W, H, pad, yTicks, yMax, yLabel) {
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const yAt = (v) => pad.t + ph - (v / yMax) * ph;
    let s = "";
    yTicks.forEach((v) => {
      s += line(pad.l, yAt(v), pad.l + pw, yAt(v), GRID, 1);
      s += txt(pad.l - 7, yAt(v) + 3.5, String(v), { anchor: "end" });
    });
    s += line(pad.l, pad.t + ph, pad.l + pw, pad.t + ph, INK, 1);
    s += line(pad.l, pad.t, pad.l, pad.t + ph, INK, 1);
    if (yLabel) s += txt(pad.l, pad.t - 8, yLabel, { size: 10 });
    return { s, pw, ph, yAt };
  }

  function segButtons(el, items, activeKey, onPick) {
    el.innerHTML = items.map(([k, label]) => `<button class="seg-btn${k === activeKey ? " active" : ""}" type="button" data-k="${k}">${label}</button>`).join("");
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-k]");
      if (!b) return;
      el.querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
      onPick(b.dataset.k);
    });
  }

  /* ------------------------------------------------------------------------
     WIDGET A — Sharpening vs. sparse refresh
     ------------------------------------------------------------------------ */

  function initSharpenLab() {
    const svgA = document.getElementById("sharpenSvgA");
    const svgB = document.getElementById("sharpenSvgB");
    const slider = document.getElementById("sharpenSlider");
    const modeEl = document.getElementById("sharpenMode");
    if (!svgA || !svgB || !slider || !modeEl) return;

    let mode = "all";
    let idx = slider.value !== "" ? Number(slider.value) : 2;
    const cRed = css("--sem-1"), cBlue = css("--sem-2"), cSlate = css("--sem-4");

    segButtons(modeEl, [["all", T.modeAll], ["calib9", T.modeCalib]], mode, (k) => { mode = k; render(); });

    document.getElementById("sharpenLegend").innerHTML =
      `<span style="color:${INK}"><i></i>${T.legAll}</span>` +
      `<span style="color:${cRed}"><i class="dash"></i>${T.legNeg}</span>` +
      `<span style="color:${cSlate}"><i class="dot"></i>${T.legPos}</span>` +
      `<span style="color:${cBlue}"><i class="dash"></i>${T.legKV}</span>`;

    function render() {
      const d = SHARPEN.modes[mode];
      const b = SHARPEN.betas[idx];
      document.getElementById("sharpenVal").textContent = b;
      document.getElementById("sharpenBadgeA").textContent = T.badgeA(b);
      document.getElementById("sharpenBadgeB").textContent = T.badgeB(b);
      document.getElementById("sharpenNarr").textContent = T.sharpenNarr(mode === "all" ? T.modeAll : T.modeCalib, b, d, idx);
      document.getElementById("sharpenMargin").textContent = (d.margin[idx] > 0 ? "+" : "") + d.margin[idx].toFixed(2);
      document.getElementById("sharpenAttn").textContent = d.attn[idx].toFixed(1) + "%";

      // Panel (a): repair vs beta
      const W = 480, H = 230, pad = { l: 40, r: 16, t: 22, b: 34 };
      const f = axesFrame(W, H, pad, [0, 25, 50, 75, 100], 100, T.yRepair);
      const xAt = (i) => pad.l + 18 + (i / (SHARPEN.betas.length - 1)) * (f.pw - 36);
      let s = f.s;
      s += line(xAt(idx), pad.t, xAt(idx), pad.t + f.ph, "#94A3B8", 1, "3,3");
      const yKV = f.yAt(SHARPEN.sparseKV);
      s += line(pad.l, yKV, pad.l + f.pw, yKV, cBlue, 1.6, "6,4");
      s += txt(pad.l + f.pw - 2, yKV - 6, T.kvRef, { anchor: "end", fill: cBlue, size: 10.5, weight: 600 });
      const series = [[d.pos, cSlate, 2, "2,3"], [d.neg, cRed, 2, "5,3"], [d.all, INK, 2.6, ""]];
      series.forEach(([arr, c, w, dash]) => {
        s += path(arr.map((v, i) => [xAt(i), f.yAt(v)]), c, w, dash);
        arr.forEach((v, i) => {
          const on = i === idx;
          s += `<circle cx="${xAt(i).toFixed(1)}" cy="${f.yAt(v).toFixed(1)}" r="${on ? 4.6 : 2.6}" fill="${c}" stroke="${on ? "#FFFFFF" : "none"}" stroke-width="1.4"/>`;
        });
      });
      SHARPEN.betas.forEach((lb, i) => {
        s += txt(xAt(i), H - 14, lb, { anchor: "middle", size: 11, weight: i === idx ? 600 : 400, fill: i === idx ? INK : MUTED });
      });
      s += txt(pad.l + f.pw, H - 1, T.xBeta, { anchor: "end", size: 10 });
      svgA.innerHTML = s;

      // Panel (b): bars at the chosen beta
      const BW = 340, BH = 230, bp = { l: 34, r: 10, t: 22, b: 40 };
      const g = axesFrame(BW, BH, bp, [0, 50, 100], 100, "");
      const bars = [
        [T.neg, T.negN, d.neg[idx], cRed],
        [T.pos, T.posN, d.pos[idx], cSlate],
        [T.allBar, T.allN, d.all[idx], "#374151"],
        [T.kv, T.kvN, SHARPEN.sparseKV, cBlue],
      ];
      const slot = g.pw / bars.length, bw = Math.min(46, slot * 0.58);
      let r = g.s;
      bars.forEach(([lab, n, v, c], i) => {
        const x = bp.l + slot * i + (slot - bw) / 2;
        const y = g.yAt(v), h = bp.t + g.ph - y;
        r += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(h, 0.8).toFixed(1)}" fill="${c}" rx="1.5"/>`;
        r += txt(x + bw / 2, y - 6, v.toFixed(1) + "%", { anchor: "middle", size: 11.5, weight: 600, fill: i === 3 ? css("--sem-2-text") : INK });
        r += txt(x + bw / 2, BH - 23, lab, { anchor: "middle", size: 10.2, fill: INK });
        r += txt(x + bw / 2, BH - 9, n, { anchor: "middle", size: 9.8, fill: INK });
      });
      svgB.innerHTML = r;
    }

    slider.addEventListener("input", (e) => { idx = Number(e.target.value); render(); });
    render();
  }

  /* ------------------------------------------------------------------------
     WIDGET B — How much reasoning must be replayed?
     ------------------------------------------------------------------------ */

  function initReplayLab() {
    const svgA = document.getElementById("replaySvgA");
    const svgB = document.getElementById("replaySvgB");
    const slider = document.getElementById("replaySlider");
    if (!svgA || !svgB || !slider) return;

    let idx = Number(slider.value) || 0;
    const cBlue = css("--sem-2"), cSlate = css("--sem-4");

    document.getElementById("replayLegend").innerHTML =
      `<span style="color:${cBlue}"><i></i>${T.legRepair}</span>` +
      `<span style="color:${cSlate}"><i class="dash"></i>${T.legAttn}</span>`;

    function render() {
      const w = REPLAY.spans[idx];
      document.getElementById("replayVal").textContent = w === "Full" ? (LANG === "zh" ? "完整" : "Full") : w;
      document.getElementById("replayBadgeA").textContent = T.badgeSpan(w);
      document.getElementById("replayNarr").textContent = T.replayNarr(w, idx);
      document.getElementById("replayRepair").textContent = REPLAY.repair[idx].toFixed(1) + "%";
      const m = REPLAY.margin[idx];
      document.getElementById("replayMargin").textContent = (m > 0 ? "+" : "") + m.toFixed(2);

      // Panel (a): repair + attention vs span
      const W = 480, H = 230, pad = { l: 40, r: 16, t: 22, b: 34 };
      const f = axesFrame(W, H, pad, [0, 25, 50, 75, 100], 100, "%");
      const xAt = (i) => pad.l + 18 + (i / (REPLAY.spans.length - 1)) * (f.pw - 36);
      let s = f.s;
      s += line(xAt(idx), pad.t, xAt(idx), pad.t + f.ph, "#94A3B8", 1, "3,3");
      [[REPLAY.attn, cSlate, 2, "5,3"], [REPLAY.repair, cBlue, 2.6, ""]].forEach(([arr, c, lw, dash]) => {
        s += path(arr.map((v, i) => [xAt(i), f.yAt(v)]), c, lw, dash);
        arr.forEach((v, i) => {
          const on = i === idx;
          s += `<circle cx="${xAt(i).toFixed(1)}" cy="${f.yAt(v).toFixed(1)}" r="${on ? 4.6 : 2.6}" fill="${c}" stroke="${on ? "#FFFFFF" : "none"}" stroke-width="1.4"/>`;
        });
      });
      const v = REPLAY.repair[idx];
      const last = idx === REPLAY.spans.length - 1;
      s += txt(xAt(idx) + (last ? -8 : 0), f.yAt(v) - (last ? 8 : 11), v.toFixed(1) + "%", {
        anchor: last ? "end" : "middle", size: 11.5, weight: 600, fill: css("--sem-2-text"),
      });
      REPLAY.spans.forEach((lb, i) => {
        const shown = lb === "Full" ? (LANG === "zh" ? "完整" : "Full") : lb;
        s += txt(xAt(i), H - 14, shown, { anchor: "middle", size: 11, weight: i === idx ? 600 : 400, fill: i === idx ? INK : MUTED });
      });
      s += txt(pad.l + f.pw, H - 1, T.spanX, { anchor: "end", size: 10 });
      svgA.innerHTML = s;

      // Panel (b): co-alignment split + replay cost
      const BW = 340, BH = 230, x0 = 14, bw = BW - 28;
      const dIn = REPLAY.direct[idx], dOut = REPLAY.total - dIn;
      const wIn = (dIn / REPLAY.total) * bw;
      let r = `<defs><pattern id="hatchR" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#FFFFFF"/><line x1="0" y1="0" x2="0" y2="6" stroke="#CBD5E1" stroke-width="3"/></pattern></defs>`;
      r += txt(x0, 22, T.coTitle, { size: 10.5, fill: INK, weight: 600 });
      r += `<rect x="${x0}" y="34" width="${bw}" height="30" fill="url(#hatchR)" stroke="#94A3B8" stroke-width="1" rx="2"/>`;
      r += `<rect x="${x0}" y="34" width="${Math.max(wIn, 1.5).toFixed(1)}" height="30" fill="${cBlue}" rx="2"/>`;
      r += txt(x0, 82, `■ +${dIn.toFixed(2)} ${T.coIn}`, { size: 10.5, fill: css("--sem-2-text"), weight: 600 });
      r += txt(x0, 98, dOut > 0.005 ? `□ +${dOut.toFixed(2)} ${T.coOut}` : "", { size: 10.5 });

      const tok = REPLAY.tokens[idx];
      // Compute-based savings reported in Appendix C.3 (replay TFLOPs vs. full replay).
      const savedPaper = { 1: "98.2", 2: "96.3", 3: "92.3", 4: "84.3" }[idx] || "";
      r += txt(x0, 140, T.costTitle, { size: 10.5, fill: INK, weight: 600 });
      r += `<rect x="${x0}" y="152" width="${bw}" height="16" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1" rx="2"/>`;
      const tw = (Math.min(tok, REPLAY.fullTokens) / REPLAY.fullTokens) * bw;
      if (tw > 0) r += `<rect x="${x0}" y="152" width="${Math.max(tw, 2).toFixed(1)}" height="16" fill="${cSlate}" rx="2"/>`;
      r += txt(x0, 186, T.tok(tok, savedPaper), { size: 10.5 });
      svgB.innerHTML = r;
    }

    slider.addEventListener("input", (e) => { idx = Number(e.target.value); render(); });
    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSharpenLab();
    initReplayLab();
  });
})();
