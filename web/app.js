const $ = (id) => document.getElementById(id);

let lastRouteData = null;
let selectedId = null;
let detailModalOpen = false;
let selectedTransferIdx = 0;
let selectedHistOutcome = 0;
let tripModalLegs = [];
let tripModalIdx = 0;
let paretoOnlyFilter = false;
let startMode = "now";
let winStartMin = null;
let winSpanMin = 999;
let loadedMinDepMin = null;
let sortMode = "best";
let selectedCaseId = "A";
let walkOffsetMin = 0;
let showDelayShadows = true;
let showRareCascades = false;
let showAllChartWhiskers = false;
let searchSeq = 0;
let sliderDebounceTimer = null;

function todayLocalISO() {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function currentLocalMin() {
  const d = new Date();
  return d.getHours() * 60 + d.getMinutes();
}

function getEffWinStart() {
  if (startMode === "now") return winSpanMin < 999 ? currentLocalMin() : null;
  if (startMode === "custom") return winStartMin;
  return null;
}

const mobileMql = window.matchMedia("(max-width: 640px)");
const isCompactView = () => mobileMql.matches;

const LEG_COLORS = ["var(--brand)", "var(--good)", "var(--mid)", "#8b5cf6"];

const HIST10_GROUPS = [
  [0],
  [1, 2],
  [3],
  [4, 5],
  [6],
  [7],
  [8],
  [9],
  [10],
  [11, 12, 13, 14],
];
const HIST10_CENTERS = [0, 1.5, 3.5, 7, 11.5, 16, 22, 30, 43, 58];

function collapsePmf10(pmf15) {
  if (!pmf15 || pmf15.length < 15) return null;
  return HIST10_GROUPS.map((idxs) => idxs.reduce((acc, idx) => acc + (pmf15[idx] || 0), 0));
}

function hist10Zone(tn, centerMin) {
  const maxCatch = tn.max_catch_delay_min ?? Math.max(0, tn.scheduled_buffer_min - tn.min_transfer_min);
  if (centerMin <= maxCatch) return { outcomeIdx: 0, tone: "var(--good)" };
  const fbs = tn.fallbacks || [];
  for (let fi = 0; fi < fbs.length; fi++) {
    const fb = fbs[fi];
    const maxD = fb.max_trigger_delay_min ?? 999;
    if (centerMin <= maxD || fi === fbs.length - 1) {
      return { outcomeIdx: fi + 1, tone: fi === 0 ? "var(--mid)" : "var(--bad)" };
    }
  }
  return { outcomeIdx: 1, tone: "var(--bad)" };
}

function renderTransferSparkSvg(it, tn, hi) {
  const pmf10 = collapsePmf10(it.legs?.[hi]?.arr_delay_pmf);
  if (!pmf10) return "";
  const W = 56, H = 18;
  const maxP = Math.max(0.26, ...pmf10);
  const step = W / pmf10.length;
  const maxCatch = tn.max_catch_delay_min ?? Math.max(0, tn.scheduled_buffer_min - tn.min_transfer_min);
  const pufX = Math.min(W - 1, Math.max(1, (Math.min(60, maxCatch) / 60) * W));
  const bars = pmf10
    .map((p, bi) => {
      const z = hist10Zone(tn, HIST10_CENTERS[bi]);
      const bh = Math.max(2, Math.round((p / maxP) * (H - 3)));
      return `<rect x="${(bi * step + 0.5).toFixed(1)}" y="${H - bh}" width="${Math.max(3, step - 1).toFixed(1)}" height="${bh}" rx="1" fill="${z.tone}" />`;
    })
    .join("");
  return `<svg class="tr-chip-spark" viewBox="0 0 ${W} ${H}" aria-hidden="true">${bars}<line x1="${pufX.toFixed(1)}" y1="0" x2="${pufX.toFixed(1)}" y2="${H}" stroke="var(--text)" stroke-width="1.3" stroke-dasharray="2 2" opacity="0.85" /></svg>`;
}

function matchPeakIdx(peaks, it, tn, outcomeIdx) {
  if (!peaks?.length) return 0;
  if (outcomeIdx === 0) {
    const idx = peaks.findIndex((p) => p.is_plan_a);
    return idx >= 0 ? idx : 0;
  }
  const fb = tn?.fallbacks?.[outcomeIdx - 1];
  if (!fb) return 0;
  let bestIdx = 0;
  let bestDiff = Infinity;
  peaks.forEach((p, pi) => {
    const diff = Math.abs(p.arr_min - fb.expected_final_arr_min);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = pi;
    }
  });
  return bestIdx;
}

function renderLinkedHistSplit(it, data, compact) {
  const peaks = it.metrics?.arrival_peaks || [];
  const tns = it.transfer_nodes || [];
  if (!peaks.length && !tns.length) return "";

  if (selectedTransferIdx >= tns.length) selectedTransferIdx = 0;
  const hi = selectedTransferIdx;
  const tn = tns[hi] || null;
  const maxOut = tn ? 1 + (tn.fallbacks?.length || 0) : 1;
  const activeOut = Math.min(Math.max(0, selectedHistOutcome), Math.max(0, maxOut - 1));
  const activePeak = matchPeakIdx(peaks, it, tn, activeOut);

  // Panel 1: Global arrival histogram at destination
  let arrPanel = "";
  if (peaks.length) {
    const W = compact ? 280 : 300;
    const H = 104;
    const pad = { top: 20, bot: 24, x: 10 };
    const pw = W - pad.x * 2;
    const ph = H - pad.top - pad.bot;
    const maxV = Math.max(0.35, ...peaks.map((p) => p.prob));
    const colW = pw / peaks.length;
    const barW = Math.min(36, Math.max(14, colW - 12));
    const barsHtml = peaks
      .map((pk, pi) => {
        const bh = Math.max(4, Math.round((pk.prob / maxV) * ph));
        const cx = pad.x + colW * (pi + 0.5);
        const bx = cx - barW / 2;
        const by = pad.top + ph - bh;
        const fill = pk.is_plan_a ? "var(--good)" : pk.is_tail ? "var(--bad)" : "var(--mid)";
        const lit = activePeak === pi;
        const pctLbl = pk.prob > 0 && pk.prob < 0.005 ? "<1%" : pct(pk.prob);
        const tLbl = pk.is_tail ? `${fmtTime(pk.arr_min)}+` : fmtTime(pk.arr_min);
        return `<g data-hist-peak="${pi}" style="cursor:pointer">
          <rect x="${(cx - colW / 2).toFixed(1)}" y="0" width="${colW.toFixed(1)}" height="${H}" fill="transparent" />
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh}" rx="3" fill="${fill}" fill-opacity="${lit ? 0.95 : 0.36}" stroke="${lit ? "var(--brand)" : fill}" stroke-width="${lit ? 2 : 0}" />
          <text x="${cx.toFixed(1)}" y="${Math.max(12, by - 4).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="${lit ? 700 : 500}" fill="var(--text)">${pctLbl}</text>
          <text x="${cx.toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="11.5" fill="${lit ? "var(--text)" : "var(--muted)"}">${esc(tLbl)}</text>
        </g>`;
      })
      .join("");
    const selPk = peaks[activePeak] || peaks[0];
    arrPanel = `
      <div class="hist-panel">
        <div class="hist-head">
          <span>Arrival at ${esc(shortHubName(data.dest_name || "Dest"))}</span>
          <span class="muted">Mean ${fmtTime(it.metrics.expected_arr_min)} · CVaR₉₀ ${fmtTime(it.metrics.cvar90_arr_min)}</span>
        </div>
        <svg class="hist-svg" viewBox="0 0 ${W} ${H}" aria-label="Destination arrival distribution">${barsHtml}</svg>
        <div class="muted">${selPk.is_plan_a ? "Plan A window" : selPk.is_tail ? "Severe fallback tail" : "Fallback arrival"}: ${pct(selPk.prob)} arrive around ${fmtTime(selPk.arr_min)} (${fmtDur(selPk.dur_min)})</div>
      </div>`;
  }

  // Panel 2: Active transfer incoming delay histogram + catch likelihood of each next train
  let trPanel = "";
  if (tn) {
    const pmf10 = collapsePmf10(it.legs?.[hi]?.arr_delay_pmf);
    const maxCatch = tn.max_catch_delay_min ?? Math.max(0, tn.scheduled_buffer_min - tn.min_transfer_min);
    const incLeg = it.legs[hi];
    const missLeg = it.legs[hi + 1];
    const subtabs =
      tns.length > 1
        ? `<div class="hist-subtabs">${tns
            .map(
              (n, idx) =>
                `<button type="button" class="win-btn" data-tr-idx="${idx}" aria-pressed="${idx === hi}">${esc(shortHubName(n.station_name))} ${pct(n.catch_prob)}</button>`
            )
            .join("")}</div>`
        : "";

    let delaySvgHtml = "";
    if (pmf10) {
      const W = 320;
      const H = 104;
      const pad = { top: 20, bot: 22, x: 10 };
      const pw = W - pad.x * 2;
      const ph = H - pad.top - pad.bot;
      const xOf = (m) => pad.x + (Math.min(60, Math.max(0, m)) / 60) * pw;
      const maxP = Math.max(0.26, ...pmf10);
      const colW = pw / pmf10.length;
      const barW = Math.max(10, colW - 4);
      const bars = pmf10
        .map((p, bi) => {
          const z = hist10Zone(tn, HIST10_CENTERS[bi]);
          const bh = Math.max(3, Math.round((p / maxP) * ph));
          const bx = pad.x + bi * colW + (colW - barW) / 2;
          const by = pad.top + ph - bh;
          const lit = activeOut === z.outcomeIdx;
          return `<g data-hist-outcome="${z.outcomeIdx}" style="cursor:pointer">
            <rect x="${(pad.x + bi * colW).toFixed(1)}" y="0" width="${colW.toFixed(1)}" height="${H - 18}" fill="transparent" />
            <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh}" rx="2" fill="${z.tone}" fill-opacity="${lit ? 0.94 : 0.28}" />
          </g>`;
        })
        .join("");

      const pufX = xOf(maxCatch);
      const pufLblX = Math.min(W - 34, Math.max(30, pufX));
      let fbTick = "";
      const fb0Max = tn.fallbacks?.[0]?.max_trigger_delay_min;
      if (fb0Max != null && fb0Max < 58 && Math.abs(xOf(fb0Max) - pufX) >= 12) {
        const fx = xOf(fb0Max);
        fbTick = `<line x1="${fx.toFixed(1)}" y1="18" x2="${fx.toFixed(1)}" y2="${H - pad.bot + 2}" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="2 3" />`;
      }
      delaySvgHtml = `<svg class="hist-svg" viewBox="0 0 ${W} ${H}" aria-label="${esc(tn.station_name)} incoming delay histogram">
        ${bars}
        <line x1="${pufX.toFixed(1)}" y1="15" x2="${pufX.toFixed(1)}" y2="${H - pad.bot + 2}" stroke="var(--text)" stroke-width="1.6" stroke-dasharray="3 3" />
        <text x="${pufLblX.toFixed(1)}" y="12" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--text)">Puf ${maxCatch}m</text>
        ${fbTick}
        <text x="${pad.x}" y="${H - 4}" text-anchor="start" font-size="11.5" fill="var(--muted)">0m</text>
        <text x="${xOf(15).toFixed(1)}" y="${H - 4}" text-anchor="middle" font-size="11.5" fill="var(--muted)">15m</text>
        <text x="${xOf(30).toFixed(1)}" y="${H - 4}" text-anchor="middle" font-size="11.5" fill="var(--muted)">30m</text>
        <text x="${xOf(45).toFixed(1)}" y="${H - 4}" text-anchor="middle" font-size="11.5" fill="var(--muted)">45m</text>
        <text x="${(pad.x + pw).toFixed(1)}" y="${H - 4}" text-anchor="end" font-size="11.5" fill="var(--muted)">60m+</text>
      </svg>`;
    }

    const planBtn = `
      <button type="button" class="next-train-btn" data-hist-outcome="0" data-sync-case="A" aria-pressed="${activeOut === 0}">
        <div class="next-train-left">
          <strong>${esc(missLeg?.route_short || "Next")} ${fmtTime(missLeg?.dep_min || 0)} · Plan A</strong>
          <span class="muted">If ${esc(incLeg?.route_short || "train")} &le; +${maxCatch}m late</span>
        </div>
        <div class="next-train-right">
          <strong style="color:var(--good)">${pct(tn.catch_prob)} catch</strong>
          <span class="muted">&rarr; ${fmtTime(it.scheduled_arr_min)}</span>
        </div>
      </button>`;
    const fbBtns = (tn.fallbacks || [])
      .map((fb, fi) => {
        const oid = fi + 1;
        const cProb = fb.catch_prob ?? 1.0;
        const jProb = fb.joint_prob ?? fb.trigger_prob ?? 0;
        const jTxt = jProb > 0 && jProb < 0.005 ? "<1%" : pct(jProb);
        const clr = cProb >= 0.85 ? "var(--good)" : cProb >= 0.5 ? "var(--mid)" : "var(--bad)";
        const rngTxt = fb.max_trigger_delay_min != null && fb.max_trigger_delay_min < 200 && fi < (tn.fallbacks.length - 1)
          ? `If +${fb.min_trigger_delay_min}..${fb.max_trigger_delay_min}m`
          : `If &ge; +${fb.min_trigger_delay_min}m`;
        return `<button type="button" class="next-train-btn" data-hist-outcome="${oid}" data-sync-case="T${hi}F${fi}" aria-pressed="${activeOut === oid}">
          <div class="next-train-left">
            <strong>${esc(fb.next_route_short)} ${fmtTime(fb.next_dep_min)} · Fallback ${fi + 1}</strong>
            <span class="muted">${rngTxt} · ${jTxt} use</span>
          </div>
          <div class="next-train-right">
            <strong style="color:${clr}">${pct(cProb)} catch</strong>
            <span class="muted">&rarr; ${fmtTime(fb.expected_final_arr_min)}</span>
          </div>
        </button>`;
      })
      .join("");

    trPanel = `
      <div class="hist-panel">
        <div class="hist-head">
          <span>${esc(shortHubName(tn.station_name))}: ${esc(incLeg?.route_short || "")} delay &rarr; next train</span>
          <span class="muted">${maxCatch}m Puffer</span>
        </div>
        ${subtabs}
        ${delaySvgHtml}
        <div class="next-trains-list">${planBtn}${fbBtns}</div>
      </div>`;
  }

  return `<div class="hist-split">${arrPanel}${trPanel}</div>`;
}

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

function fmtTime(mins) {
  const m = Math.round(mins);
  const dayPlus = m >= 1440 ? "+1d " : "";
  const mm = ((m % 1440) + 1440) % 1440;
  const h = Math.floor(mm / 60);
  const min = mm % 60;
  return `${dayPlus}${String(h).padStart(2, "0")}:${String(min).padStart(2, "0")}`;
}

function fmtDur(mins) {
  const m = Math.round(mins);
  const h = Math.floor(m / 60);
  const r = m % 60;
  return `${h}h ${String(r).padStart(2, "0")}m`;
}

function fmtDelta(deltaMin) {
  const m = Math.round(deltaMin);
  if (m <= 0) return "Fastest";
  return `+${m}m`;
}

function pct(x) {
  return `${(x * 100).toFixed(0)}%`;
}

function pct1(x) {
  return `${(x * 100).toFixed(1)}%`;
}

function esc(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function targetProb(it, data) {
  if (data && data.deadline_min != null && it.metrics.prob_arrive_by_deadline != null) {
    return it.metrics.prob_arrive_by_deadline;
  }
  return it.metrics.prob_within_fastest_20m;
}

function targetClass(p) {
  const r = Math.round(p * 100);
  if (r >= 75) return "pill-good";
  if (r >= 50) return "pill-mid";
  return "pill-bad";
}

function targetColor(p) {
  const r = Math.round(p * 100);
  if (r >= 75) return "var(--good)";
  if (r >= 50) return "var(--mid)";
  return "var(--bad)";
}

function transferOkClass(p) {
  const r = Math.round(p * 100);
  if (r >= 85) return "pill-good";
  if (r >= 65) return "pill-mid";
  return "pill-bad";
}

function fallbackWaitMin(it) {
  if (it.transfers === 0) return null;
  const waits = (it.transfer_nodes || [])
    .map((tn) => (tn.fallbacks && tn.fallbacks[0] ? tn.fallbacks[0].wait_added_min : null))
    .filter((w) => w != null);
  return waits.length ? Math.max(...waits) : null;
}

function fallbackSummary(it) {
  if (it.transfers === 0) return "Direct";
  const chg = `${it.transfers} chg`;
  const maxWait = fallbackWaitMin(it);
  if (maxWait == null) return chg;
  return `${chg} · Plan B +${maxWait}m`;
}

function fallbackSummaryHtml(it) {
  if (it.transfers === 0) return "Direct";
  const chg = `${it.transfers} chg`;
  const maxWait = fallbackWaitMin(it);
  if (maxWait == null) return esc(chg);
  const cls = maxWait <= 30 ? "fb-strong" : maxWait >= 50 ? "fb-slow" : "";
  return `${esc(chg)} · <span class="${cls}">Plan B +${maxWait}m</span>`;
}

function isTopTier(it) {
  return Boolean(it.metrics.is_pareto_optimal && !it.metrics.is_fsd_dominated);
}

function describeTheta(theta) {
  if (theta <= 0.004) return `Speed-first (θ=${theta.toFixed(3)})`;
  if (theta <= 0.04) return `Balanced (θ=${theta.toFixed(3)})`;
  if (theta <= 0.075) return `Cautious (θ=${theta.toFixed(3)})`;
  return `Max Safety (θ=${theta.toFixed(3)})`;
}

function syncSlidersUI() {
  const thetaEl = $("theta-slider");
  const missEl = $("miss-slider");
  const theta = Number(thetaEl.value);
  const miss = Number(missEl.value);

  for (const el of [thetaEl, missEl]) {
    el.style.setProperty("--attr-min", el.min || "0");
    el.style.setProperty("--attr-max", el.max || "1");
    el.style.setProperty("--control-value", el.value);
  }

  const thetaText = describeTheta(theta);
  $("theta-value").textContent = thetaText;
  thetaEl.setAttribute("aria-valuetext", thetaText);

  const missText = miss === 0 ? "+0m (Plan B fine)" : `+${miss}m hassle`;
  $("miss-value").textContent = missText;
  $("miss-value").className = miss >= 25 ? "pill pill-mid" : "pill pill-neutral";
  missEl.setAttribute("aria-valuetext", `${miss} minutes missed-transfer hassle penalty`);

  document.querySelectorAll(".style-chip").forEach((chip) => {
    const ct = Number(chip.dataset.theta);
    const cm = Number(chip.dataset.miss);
    const match = Math.abs(ct - theta) < 0.003 && Math.abs(cm - miss) < 2;
    chip.classList.toggle("active", match);
  });

  const dl = $("deadline-input").value;
  const dlBadge = $("deadline-mode-badge");
  if (dl) {
    $("deadline-mode-text").textContent = `Exact SOTA Deadline ≤ ${dl}`;
    dlBadge.hidden = false;
  } else {
    dlBadge.hidden = true;
  }
}

function scheduleSliderSearch() {
  clearTimeout(sliderDebounceTimer);
  sliderDebounceTimer = setTimeout(() => {
    selectedId = null;
    runSearch();
  }, 160);
}

function updateLiveBadge(live) {
  const badge = $("live-badge");
  const clearBtn = $("clear-sim-btn");
  if (!live) return;
  const simCount = (live.simulated_trip_ids || []).length;
  const src = live.last_refresh_source || "GTFS-RT";
  badge.textContent = simCount > 0
    ? `Live: ${live.matched_trips} matched (${live.delayed_trips} delayed) · ${simCount} SIMULATED`
    : `GTFS-RT (${src.split(":")[0]}): ${live.matched_trips} matched · ${live.delayed_trips} delayed`;
  badge.className = simCount > 0 ? "pill pill-mid" : "pill pill-good";
  clearBtn.hidden = simCount === 0;
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    if (data.default_date && !$("date-input").dataset.userChanged) {
      $("date-input").value = data.default_date;
    }
    updateLiveBadge(data.live);
  } catch (err) {
    console.warn("Health check failed:", err);
  }
}

function setupAutocomplete(inputEl, listEl) {
  let timer = null;
  inputEl.addEventListener("input", () => {
    clearTimeout(timer);
    const q = inputEl.value.trim();
    if (q.length < 2) {
      listEl.hidden = true;
      return;
    }
    timer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/stations?q=${encodeURIComponent(q)}&limit=8`);
        if (!res.ok) return;
        const items = await res.json();
        if (!items.length) {
          listEl.hidden = true;
          return;
        }
        if (document.activeElement !== inputEl) {
          listEl.hidden = true;
          return;
        }
        listEl.innerHTML = items
          .map(
            (s) =>
              `<li data-name="${esc(s.name)}"><span>${esc(s.name)}</span><span class="muted">${s.daily_departures} deps/d</span></li>`
          )
          .join("");
        listEl.hidden = false;
      } catch {
        listEl.hidden = true;
      }
    }, 150);
  });

  listEl.addEventListener("click", (e) => {
    const li = e.target.closest("li");
    if (!li) return;
    inputEl.value = li.dataset.name;
    listEl.hidden = true;
  });

  document.addEventListener("click", (e) => {
    if (!inputEl.contains(e.target) && !listEl.contains(e.target)) {
      listEl.hidden = true;
    }
  });
}

async function runSearch() {
  const reqId = ++searchSeq;
  $("from-list").hidden = true;
  $("to-list").hidden = true;
  const from = $("from-input").value.trim();
  const to = $("to-input").value.trim();
  const date = $("date-input").value;
  const mode = $("mode-select").value;
  const maxTransfers = $("transfers-select").value;
  const deadline = $("deadline-input").value;
  const theta = $("theta-slider").value;
  const missPenalty = $("miss-slider").value;

  const isToday = !date || date === todayLocalISO();
  const queryMinDepMin = startMode === "now" && isToday ? Math.min(23 * 60, currentLocalMin()) : 300;

  const btn = $("search-btn");
  btn.disabled = true;
  btn.textContent = "Routing…";

  const params = new URLSearchParams({
    from,
    to,
    date,
    mode,
    max_transfers: maxTransfers,
    theta,
    miss_penalty: missPenalty,
    walk_offset: String(walkOffsetMin),
    min_dep: fmtTime(queryMinDepMin),
    max_dep: "23:15",
  });
  if (deadline) params.set("deadline", deadline);

  try {
    const res = await fetch(`/api/route?${params.toString()}`);
    if (reqId !== searchSeq) return;
    const banner = $("status-banner");
    if (!res.ok) {
      const txt = await res.text();
      if (reqId !== searchSeq) return;
      banner.textContent = `Query error: ${txt}`;
      banner.hidden = false;
      return;
    }
    const data = await res.json();
    if (reqId !== searchSeq) return;
    banner.hidden = true;
    loadedMinDepMin = queryMinDepMin;
    lastRouteData = data;
    updateLiveBadge(data.live);

    if (!data.itineraries || !data.itineraries.length) {
      banner.textContent =
        startMode === "now" && isToday
          ? `No remaining departures after ${fmtTime(queryMinDepMin)} today (${data.origin_name} → ${data.dest_name}) — click All day to view the full timetable.`
          : `No routes found between ${data.origin_name} and ${data.dest_name} for ${data.date} (${data.mode}). Try increasing max transfers or switching to Flexpreis.`;
      banner.hidden = false;
    } else if (
      data.deadline_min != null &&
      data.itineraries.every((i) => (i.metrics.prob_arrive_by_deadline ?? 0) < 0.05)
    ) {
      banner.textContent = `No departure can reliably arrive at ${data.dest_name} by ${fmtTime(data.deadline_min)} — showing fastest & safest departures overall instead.`;
      banner.hidden = false;
    }

    if (!selectedId || !data.itineraries.some((i) => i.id === selectedId)) {
      selectedId = data.best_tradeoff_id || data.best_mean_id || data.itineraries[0]?.id || null;
      selectedCaseId = "A";
      selectedHistOutcome = 0;
      const selObj = data.itineraries.find((i) => i.id === selectedId);
      let worstIdx = 0;
      let worstProb = 2;
      (selObj?.transfer_nodes || []).forEach((n, idx) => {
        if (n.catch_prob < worstProb) {
          worstProb = n.catch_prob;
          worstIdx = idx;
        }
      });
      selectedTransferIdx = worstIdx;
    }
    renderAll();
  } catch (err) {
    if (reqId !== searchSeq) return;
    $("status-banner").textContent = `Network error: ${err.message}`;
    $("status-banner").hidden = false;
  } finally {
    if (reqId === searchSeq) {
      btn.disabled = false;
      btn.textContent = "Find Routes";
    }
  }
}

function renderAll() {
  if (!lastRouteData) return;
  renderSummary(lastRouteData);
  renderChart(lastRouteData);
  renderUnifiedView(lastRouteData);
  if (detailModalOpen) renderDetailModal(lastRouteData);
}

function renderSummary(data) {
  const wrap = $("summary-cards");
  const itins = data.itineraries || [];
  const findById = (id) => itins.find((x) => x.id === id);
  const dlMode = data.deadline_min != null;
  const dlStr = dlMode ? fmtTime(data.deadline_min) : "";

  const bestTradeoff = findById(data.best_tradeoff_id);
  const bestMean = findById(data.best_mean_id);
  const bestCvar = findById(data.best_cvar90_id);
  const dlImpossible = dlMode && itins.length > 0 && itins.every((x) => (x.metrics.prob_arrive_by_deadline ?? 0) < 0.05);

  let cards = [];
  if (dlMode && !dlImpossible) {
    const usedIds = new Set();
    if (bestTradeoff) usedIds.add(bestTradeoff.id);

    // Card 2 in Deadline Mode: Latest reliable departure still making the deadline (>=75%, fallback >=50%)
    const eligible75 = itins.filter((x) => (x.metrics.prob_arrive_by_deadline ?? 0) >= 0.75);
    const eligible50 = itins.filter((x) => (x.metrics.prob_arrive_by_deadline ?? 0) >= 0.50);
    const poolLatest = eligible75.length ? eligible75 : eligible50;
    const latestOther = [...poolLatest]
      .filter((x) => !usedIds.has(x.id))
      .sort((a, b) => b.dep_min - a.dep_min)[0]
      || [...poolLatest].sort((a, b) => b.dep_min - a.dep_min)[0];
    if (latestOther) usedIds.add(latestOther.id);

    // Card 3 in Deadline Mode: Lowest worst-10% duration among routes hitting deadline >=50%
    const dlPoolSafe = eligible50.length ? eligible50 : itins;
    const trueSafestBeforeDl = [...dlPoolSafe]
      .sort((a, b) => a.metrics.cvar90_duration_min - b.metrics.cvar90_duration_min)[0];
    const heroIsSafestDl = Boolean(bestTradeoff && trueSafestBeforeDl && bestTradeoff.id === trueSafestBeforeDl.id);
    const safestBeforeDl = [...dlPoolSafe]
      .filter((x) => !usedIds.has(x.id))
      .sort((a, b) => a.metrics.cvar90_duration_min - b.metrics.cvar90_duration_min)[0]
      || trueSafestBeforeDl;

    cards = [
      {
        hero: true,
        label: `★ Best Deadline Hit (≤ ${dlStr})`,
        extraBadge: heroIsSafestDl ? "Also Safest Bad-Day" : "",
        it: bestTradeoff,
      },
      {
        hero: false,
        label: `⏰ Latest Reliable Dep (≤ ${dlStr})`,
        extraBadge: bestTradeoff && latestOther && bestTradeoff.id === latestOther.id ? "Also #1 Pick" : "",
        it: latestOther,
      },
      {
        hero: false,
        label: heroIsSafestDl ? `🛡 Next-Safest Before ${dlStr}` : `🛡 Safest Bad-Day Before ${dlStr}`,
        extraBadge: "",
        it: safestBeforeDl,
      },
    ].filter((c) => c.it);
  } else {
    const usedIds = new Set();
    if (bestTradeoff) usedIds.add(bestTradeoff.id);

    const heroAlsoFastest = Boolean(bestTradeoff && bestMean && bestTradeoff.id === bestMean.id);
    const heroAlsoSafest = Boolean(bestTradeoff && bestCvar && bestTradeoff.id === bestCvar.id);
    const heroExtra = heroAlsoFastest && heroAlsoSafest
      ? "Fastest & Safest"
      : heroAlsoFastest
      ? "Also Fastest"
      : heroAlsoSafest
      ? "Also Lowest Bad-Day"
      : "";

    // Card 2: Fastest on Average (or fastest distinct alternative if Hero is already Fastest)
    let card2It = bestMean;
    let card2Label = "⚡ Fastest on Average";
    if (card2It && usedIds.has(card2It.id)) {
      const altFast = [...itins]
        .filter((x) => !usedIds.has(x.id) && (!bestCvar || x.id !== bestCvar.id || itins.length <= 2))
        .sort((a, b) => a.metrics.entropic_score_min - b.metrics.entropic_score_min)[0];
      if (altFast) {
        card2It = altFast;
        card2Label = "⚡ Best Alternative Time";
      }
    }
    if (card2It) usedIds.add(card2It.id);

    // Card 3: Lowest Bad-Day Time (CVaR90) (or next-safest distinct alternative)
    let card3It = bestCvar;
    let card3Label = "🛡 Lowest Bad-Day Time (Worst 10%)";
    if (card3It && usedIds.has(card3It.id)) {
      const altSafe = [...itins]
        .filter((x) => !usedIds.has(x.id))
        .sort((a, b) => a.metrics.cvar90_duration_min - b.metrics.cvar90_duration_min)[0];
      if (altSafe) {
        card3It = altSafe;
        card3Label = "🛡 Next-Safest Bad-Day";
      }
    }

    cards = [
      {
        hero: true,
        label: dlImpossible ? `★ Fastest Overall (0% ≤ ${dlStr})` : "★ Best Trade-off (Fast & Resilient)",
        extraBadge: heroExtra,
        it: bestTradeoff,
      },
      { hero: false, label: card2Label, extraBadge: "", it: card2It },
      { hero: false, label: card3Label, extraBadge: "", it: card3It },
    ].filter((c) => c.it);
  }

  wrap.innerHTML = cards
    .map((c) => {
      const it = c.it;
      const tp = targetProb(it, data);
      const isSelected = it.id === selectedId;
      const deltaStr = fmtDelta(it.metrics.delta_vs_fastest_min);
      const deltaCls = it.metrics.delta_vs_fastest_min <= 0.5 ? "pill-good" : it.metrics.delta_vs_fastest_min <= 15 ? "pill-neutral" : "pill-mid";
      const targetLabel = dlMode
        ? `${pct(tp)} ≤ ${dlStr}`
        : `${pct(tp)} ≤ fastest+20m`;
      const trains = it.legs.map((l) => l.route_short).join(" → ");
      const fbHtml = fallbackSummaryHtml(it);
      const transferComfort = it.transfers === 0
        ? it.metrics.prob_no_missed_transfer < 0.97
          ? `Direct (${pct(it.metrics.prob_no_missed_transfer)} run)`
          : "Direct"
        : `${pct(it.metrics.prob_no_missed_transfer)} Transfer OK`;

      return `
      <button type="button"
              class="summary-card ${c.hero ? "hero-card" : ""} ${isSelected ? "active-card" : ""}"
              data-select-id="${esc(it.id)}"
              aria-pressed="${isSelected ? "true" : "false"}">
        <div class="summary-top">
          <span class="tag">${esc(c.label)}</span>
          ${c.extraBadge ? `<span class="pill pill-brand">${esc(c.extraBadge)}</span>` : ""}
        </div>
        <div class="summary-dur-row">
          <span class="big-dur">${fmtDur(it.metrics.expected_duration_min)}</span>
          <span class="pill ${deltaCls}">${esc(deltaStr)}${deltaStr !== "Fastest" ? " vs fastest" : ""}</span>
          <span class="pill ${targetClass(tp)}">${esc(targetLabel)}</span>
        </div>
        <div class="time-line">
          ${fmtTime(it.dep_min)} &rarr; ${fmtTime(it.metrics.expected_arr_min)} est.
          <span class="sched-note">(sched ${fmtDur(it.scheduled_duration_min)})</span>
        </div>
        <div class="route-line" title="${esc(trains)}">${esc(trains)} · ${fbHtml}</div>
        <div class="meta-foot">
          <span>Worst 10% avg: <strong>${fmtDur(it.metrics.cvar90_duration_min)}</strong></span>
          <span>9-in-10 ≤ <strong>${fmtDur(it.metrics.p90_duration_min)}</strong></span>
          <span>${esc(transferComfort)}</span>
        </div>
      </button>`;
    })
    .join("");

  wrap.querySelectorAll("[data-select-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openDetailModal(btn.dataset.selectId);
    });
  });

  const paretoCount = itins.filter((it) =>
    dlMode && !dlImpossible
      ? Boolean(it.metrics.is_pareto_optimal && targetProb(it, data) >= 0.05)
      : isTopTier(it)
  ).length;
  const boundStr = fmtDur(data.target_duration_bound_min || (data.fastest_expected_duration_min + 20));
  $("chart-meta").textContent = !itins.length
    ? `${data.origin_name} → ${data.dest_name} · 0 departures found (${data.query_ms.toFixed(1)} ms)`
    : dlMode
    ? `${data.origin_name} → ${data.dest_name} · Exact SOTA for ≤ ${dlStr} · ${itins.length} departures in ${data.query_ms.toFixed(1)} ms`
    : `${data.origin_name} → ${data.dest_name} · Fast target ≤ ${boundStr} (fastest + 20m) · ${paretoCount}/${itins.length} on efficient frontier (${data.query_ms.toFixed(1)} ms)`;

  $("chart-legend").innerHTML = dlMode
    ? `<span><i class="dot dot-high"></i> &ge;75% hit ≤ ${esc(dlStr)}</span>
       <span><i class="dot dot-mid"></i> 50–74%</span>
       <span><i class="dot dot-low"></i> &lt;50%</span>
       <span><i class="dot" style="background:transparent;border:2px solid var(--good);"></i> Top Tier</span>
       <span><i class="star-mark">★</i> Best Pick</span>
       <span><i class="dot dot-sched"></i> Scheduled</span>`
    : `<span><i class="dot dot-high"></i> &ge;75% ≤ fastest+20m</span>
       <span><i class="dot dot-mid"></i> 50–74%</span>
       <span><i class="dot dot-low"></i> &lt;50%</span>
       <span><i class="dot" style="background:transparent;border:2px solid var(--good);"></i> Top Tier</span>
       <span><i class="star-mark">★</i> Best Trade-off</span>
       <span><i class="dot dot-sched"></i> Scheduled</span>`;
}

function renderChart(data) {
  const svg = $("resilience-chart");
  const tooltip = $("chart-tooltip");
  const chartWrap = $("chart-wrap");
  const prevEmpty = chartWrap.querySelector(".chart-empty");
  if (prevEmpty) prevEmpty.remove();
  const itins = data.itineraries || [];
  if (!itins.length) {
    svg.innerHTML = "";
    svg.style.display = "none";
    const empty = document.createElement("div");
    empty.className = "chart-empty";
    empty.textContent = "No departures match these filters. Try increasing Max Transfers, clearing the deadline, or switching Ticket Mode.";
    chartWrap.appendChild(empty);
    return;
  }
  svg.style.display = "";

  const dlMode = data.deadline_min != null;
  const dlStr = dlMode ? fmtTime(data.deadline_min) : "";
  const compact = isCompactView();
  const W = compact ? 420 : 960;
  const H = compact ? 235 : 290;
  const pad = compact
    ? { top: 24, right: 12, bottom: 30, left: 48 }
    : { top: 24, right: 24, bottom: 38, left: 62 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const firstDep = itins.length ? Math.min(...itins.map((i) => i.dep_min)) : 300;
  const lastDep = itins.length ? Math.max(...itins.map((i) => i.dep_min)) : 1380;
  const minDep =
    startMode === "now" && firstDep > 360
      ? Math.max(300, Math.floor((firstDep - 15) / 30) * 30)
      : Math.min(firstDep, 300);
  const maxDep = Math.max(lastDep + 15, minDep + 60, startMode === "now" ? Math.min(1410, lastDep + 15) : 1380);

  // Smart Y-axis bounds snapped to clean 15/30/60-min intervals, preventing one extreme outlier from squashing good routes
  const rawMin = Math.max(0, Math.min(...itins.map((i) => i.scheduled_duration_min), data.fastest_expected_duration_min || 9999) - 10);
  const sortedCvars = itins.map((i) => i.metrics.cvar90_duration_min).sort((a, b) => a - b);
  const p85Cvar = sortedCvars[Math.min(sortedCvars.length - 1, Math.floor(sortedCvars.length * 0.85))];
  const rawMax = sortedCvars[sortedCvars.length - 1];
  const focusItins = itins.filter((i) => i.id === selectedId || i.id === data.best_tradeoff_id || isTopTier(i));
  const focusMax = Math.max(0, ...focusItins.map((i) => i.metrics.cvar90_duration_min));
  const smartCap = Math.max(
    (data.fastest_expected_duration_min || rawMin) + 135,
    p85Cvar + 20,
    focusMax + 15
  );
  const targetMax = Math.min(rawMax + 10, smartCap);
  const span = Math.max(45, targetMax - rawMin);
  const step = span <= 105 ? 15 : span <= 240 ? 30 : 60;
  const minDur = Math.max(0, Math.floor(rawMin / step) * step);
  const maxDur = Math.max(minDur + step * 3, Math.ceil(targetMax / step) * step);

  const xOf = (d) => pad.left + ((d - minDep) / Math.max(1, maxDep - minDep)) * pw;
  const yOf = (dur) => pad.top + ph - ((dur - minDur) / Math.max(1, maxDur - minDur)) * ph;

  let out = "";

  // Sync active departure window band onto the 24h chart
  const effWinStart = getEffWinStart();
  const wActive = effWinStart != null && winSpanMin < 999;
  const dlImpossible = dlMode && itins.every((x) => (x.metrics.prob_arrive_by_deadline ?? 0) < 0.05);
  const isEffTop = (it) =>
    dlMode && !dlImpossible ? Boolean(it.metrics.is_pareto_optimal && targetProb(it, data) >= 0.05) : isTopTier(it);
  let winBestId = null;
  if (wActive) {
    const winList = (paretoOnlyFilter ? itins.filter(isEffTop) : itins).filter(
      (r) => r.dep_min >= effWinStart && r.dep_min <= effWinStart + winSpanMin
    );
    if (winList.length) {
      winBestId = computeWindowRanking(winList, true).bestInWinId;
    }
    const wx1 = Math.max(pad.left, Math.min(W - pad.right, xOf(effWinStart)));
    const wx2 = Math.max(wx1 + 6, Math.min(W - pad.right, xOf(effWinStart + winSpanMin)));
    out += `<rect x="${wx1.toFixed(1)}" y="${pad.top}" width="${(wx2 - wx1).toFixed(1)}" height="${ph}" fill="var(--brand)" fill-opacity="0.07" />`;
    out += `<line x1="${wx1.toFixed(1)}" y1="${pad.top}" x2="${wx1.toFixed(1)}" y2="${H - pad.bottom}" stroke="var(--brand)" stroke-opacity="0.35" stroke-dasharray="3 3" />`;
    out += `<line x1="${wx2.toFixed(1)}" y1="${pad.top}" x2="${wx2.toFixed(1)}" y2="${H - pad.bottom}" stroke="var(--brand)" stroke-opacity="0.35" stroke-dasharray="3 3" />`;
    out += `<text x="${((wx1 + wx2) / 2).toFixed(1)}" y="${pad.top + 11}" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--brand)">Window ${fmtTime(effWinStart)}–${fmtTime(effWinStart + winSpanMin)}</text>`;
  }

  // Shaded "Fast Target Zone" in normal mode OR Exact Deadline diagonal boundary in Deadline Mode
  if (!dlMode && data.fastest_expected_duration_min > 0) {
    const yFastTop = yOf(Math.min(maxDur, data.fastest_expected_duration_min + 20));
    const yFastBot = yOf(Math.max(minDur, data.fastest_expected_duration_min));
    const bandH = Math.max(4, yFastBot - yFastTop);
    out += `<rect x="${pad.left}" y="${yFastTop}" width="${pw}" height="${bandH}" fill="var(--good)" fill-opacity="0.11" />`;
    out += `<line x1="${pad.left}" y1="${yFastTop}" x2="${W - pad.right}" y2="${yFastTop}" stroke="var(--good)" stroke-width="1.2" stroke-dasharray="4 4" stroke-opacity="0.7" />`;
    out += `<text x="${W - pad.right - 4}" y="${yFastTop - 5}" text-anchor="end" font-size="10.5" font-weight="700" fill="var(--good)">${compact ? `≤ ${fmtDur(data.fastest_expected_duration_min + 20)}` : `Fast target ≤ ${fmtDur(data.fastest_expected_duration_min + 20)} (fastest + 20m)`}</text>`;
  } else if (dlMode) {
    const dAtMaxDur = data.deadline_min - maxDur;
    const dAtMinDur = data.deadline_min - minDur;
    const x1 = xOf(Math.max(minDep, Math.min(maxDep, dAtMaxDur)));
    const y1 = yOf(Math.min(maxDur, Math.max(minDur, data.deadline_min - Math.max(minDep, Math.min(maxDep, dAtMaxDur)))));
    const x2 = xOf(Math.max(minDep, Math.min(maxDep, dAtMinDur)));
    const y2 = yOf(Math.min(maxDur, Math.max(minDur, data.deadline_min - Math.max(minDep, Math.min(maxDep, dAtMinDur)))));
    if (x2 > pad.left) {
      const polyPts = `${pad.left},${H - pad.bottom} ${pad.left},${y1} ${x1},${y1} ${x2},${y2} ${x2},${H - pad.bottom}`;
      out += `<polygon points="${polyPts}" fill="var(--good)" fill-opacity="0.08" />`;
      out += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--good)" stroke-width="1.5" stroke-dasharray="5 4" stroke-opacity="0.8" />`;
      const labelX = Math.min(W - pad.right - 8, Math.max(pad.left + 85, (x1 + x2) / 2 + 8));
      out += `<text x="${labelX}" y="${pad.top + 13}" font-size="10.5" font-weight="700" fill="var(--good)">← Arrives ≤ ${esc(dlStr)} boundary</text>`;
    }
  }

  // Clean Gridlines Y (multiples of step)
  for (let dur = minDur; dur <= maxDur; dur += step) {
    const y = yOf(dur);
    out += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="currentColor" stroke-opacity="0.11" />`;
    out += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="currentColor" opacity="0.68">${fmtDur(dur)}</text>`;
  }

  // Gridlines X: dynamic step so short "from now" views still show clean time ticks
  const spanMin = maxDep - minDep;
  const tickStep = spanMin <= 240 ? (compact ? 60 : 30) : spanMin <= 480 ? (compact ? 120 : 60) : (compact ? 240 : 120);
  const firstTick = Math.ceil(minDep / tickStep) * tickStep;
  for (let m = firstTick; m <= maxDep; m += tickStep) {
    const x = xOf(m);
    if (x < pad.left + 8 || x > W - pad.right - 8) continue;
    out += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${H - pad.bottom}" stroke="currentColor" stroke-opacity="0.08" />`;
    out += `<text x="${x}" y="${H - 14}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.68">${fmtTime(m).replace("+1d ", "")}</text>`;
  }

  const whiskerMarkup = (it, isStrong) => {
    const x = xOf(it.dep_min);
    const clippedCvar = it.metrics.cvar90_duration_min > maxDur;
    const y10 = yOf(Math.min(maxDur, Math.max(minDur, it.metrics.p10_duration_min)));
    const y90 = yOf(Math.min(maxDur, Math.max(minDur, it.metrics.p90_duration_min)));
    const yCvar = yOf(Math.min(maxDur, it.metrics.cvar90_duration_min));
    const ySched = yOf(Math.min(maxDur, Math.max(minDur, it.scheduled_duration_min)));
    const col = targetColor(targetProb(it, data));
    let s = `<line x1="${x}" y1="${yCvar}" x2="${x}" y2="${y10}" stroke="${col}" stroke-width="${isStrong ? 2.8 : 1.8}" stroke-opacity="0.72" />`;
    if (clippedCvar) {
      s += `<text x="${x}" y="${pad.top + 8}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${col}">▲</text>`;
    } else {
      s += `<line x1="${x - 3.5}" y1="${yCvar}" x2="${x + 3.5}" y2="${yCvar}" stroke="${col}" stroke-width="1.6" stroke-opacity="0.85" />`;
    }
    if (!clippedCvar || it.metrics.p90_duration_min <= maxDur) {
      s += `<line x1="${x - 2.5}" y1="${y90}" x2="${x + 2.5}" y2="${y90}" stroke="${col}" stroke-width="1.2" stroke-opacity="0.65" />`;
    }
    s += `<circle cx="${x}" cy="${ySched}" r="2.8" fill="var(--surface)" stroke="currentColor" stroke-width="1.2" stroke-opacity="0.55" />`;
    return s;
  };

  // Draw quiet background dots first, then Top Tier / Window Best / Selected / Global Best on top
  const ordered = [...itins].sort((a, b) => {
    const rank = (x) =>
      x.id === selectedId ? 5 : x.id === data.best_tradeoff_id ? 4 : x.id === winBestId ? 3 : isEffTop(x) ? 2 : 1;
    return rank(a) - rank(b);
  });

  const callouts = [];
  for (const it of ordered) {
    const x = xOf(it.dep_min);
    const clippedMean = it.metrics.expected_duration_min > maxDur;
    const yCvar = yOf(Math.min(maxDur, it.metrics.cvar90_duration_min));
    const yMean = yOf(Math.min(maxDur, Math.max(minDur, it.metrics.expected_duration_min)));
    const tp = targetProb(it, data);
    const col = targetColor(tp);
    const isSel = it.id === selectedId;
    const isBest = it.id === data.best_tradeoff_id;
    const isWinBest = Boolean(wActive && it.id === winBestId && !isBest);
    const isFrontier = isEffTop(it);
    const inWin = wActive && it.dep_min >= winStartMin && it.dep_min <= winStartMin + winSpanMin;
    const showWhisker = showAllChartWhiskers || isBest || isSel || isWinBest || isFrontier;
    const opacity = showWhisker ? 1.0 : inWin ? 0.55 : 0.28;

    out += `<g class="chart-pt" data-id="${esc(it.id)}" style="cursor:pointer" opacity="${opacity}">`;
    if (isSel) {
      out += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${H - pad.bottom}" stroke="var(--brand)" stroke-width="1.5" stroke-dasharray="4 3" />`;
    }
    if (showWhisker) {
      out += whiskerMarkup(it, isBest || isSel || isWinBest);
    }
    if (isBest) {
      out += `<circle cx="${x}" cy="${yMean}" r="10.5" fill="var(--brand)" fill-opacity="0.18" stroke="var(--brand)" stroke-width="1.8" />`;
    } else if (isSel) {
      out += `<circle cx="${x}" cy="${yMean}" r="9.5" fill="none" stroke="var(--brand)" stroke-width="1.8" />`;
    } else if (isWinBest) {
      out += `<circle cx="${x}" cy="${yMean}" r="9.5" fill="var(--brand)" fill-opacity="0.12" stroke="var(--brand)" stroke-width="1.5" />`;
    } else if (isFrontier) {
      out += `<circle cx="${x}" cy="${yMean}" r="8.5" fill="none" stroke="var(--good)" stroke-width="1.5" stroke-opacity="0.85" />`;
    }
    if (!clippedMean) {
      out += `<circle cx="${x}" cy="${yMean}" r="${isBest || isSel || isWinBest ? 6 : isFrontier ? 5.2 : 3.3}" fill="${col}" stroke="var(--surface)" stroke-width="${showWhisker ? 1.5 : 1}" />`;
    }
    if (isBest) {
      out += `<text x="${x}" y="${Math.max(pad.top + 11, yCvar - 6)}" text-anchor="middle" font-size="12" font-weight="800" fill="var(--brand)">★</text>`;
    }
    if (isFrontier || isWinBest || isSel) {
      callouts.push({
        x,
        y: Math.min(H - pad.bottom - 5, Math.max(pad.top + 14, yMean - 12)),
        lbl: isWinBest ? `${fmtTime(it.dep_min)} ★Win` : fmtTime(it.dep_min),
        clr: isBest || isSel || isWinBest ? "var(--brand)" : "var(--good)",
        pri: isBest || isSel ? 3 : isWinBest ? 2 : 1,
      });
    }
    out += `<rect x="${x - 8}" y="${pad.top}" width="16" height="${ph}" fill="transparent" />`;
    out += `</g>`;
  }

  // Draw non-overlapping Top Tier / Best departure labels so e.g. 10:11 is immediately visible
  callouts.sort((a, b) => b.pri - a.pri || a.x - b.x);
  const placed = [];
  const minGapX = compact ? 50 : 42;
  for (const c of callouts) {
    let cy = c.y;
    for (const p of placed) {
      if (Math.abs(p.x - c.x) < minGapX && Math.abs(p.y - cy) < 12) {
        cy = Math.max(pad.top + 12, p.y - 12);
      }
    }
    const clash = placed.some((p) => Math.abs(p.x - c.x) < minGapX - 4 && Math.abs(p.y - cy) < 11);
    if (!clash) {
      placed.push({ x: c.x, y: cy });
      out += `<text x="${c.x.toFixed(1)}" y="${cy.toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${c.clr}" style="pointer-events:none">${esc(c.lbl)}</text>`;
    }
  }
  out += `<g id="chart-hover-whisker" style="pointer-events:none"></g>`;

  svg.innerHTML = out;
  const hoverLayer = svg.querySelector("#chart-hover-whisker");
  svg.querySelectorAll(".chart-pt").forEach((g) => {
    g.addEventListener("click", () => {
      openDetailModal(g.dataset.id);
    });
    g.addEventListener("mouseenter", (e) => {
      const it = itins.find((x) => x.id === g.dataset.id);
      if (!it) return;
      if (hoverLayer) {
        hoverLayer.innerHTML = whiskerMarkup(it, true);
      }
      const tp = targetProb(it, data);
      const deltaStr = fmtDelta(it.metrics.delta_vs_fastest_min);
      const targetTxt = dlMode ? `Arrive ≤ ${dlStr}: <b>${pct1(tp)}</b>` : `Within fastest+20m: <b>${pct1(tp)}</b>`;
      const tierTxt = it.id === data.best_tradeoff_id
        ? `<span style="color:var(--brand);font-weight:700;">★ ${dlMode ? "Best Deadline Pick" : "Best Trade-off"}</span><br>`
        : it.id === winBestId
        ? `<span style="color:var(--brand);font-weight:700;">Window Best (${fmtTime(winStartMin)}–${fmtTime(winStartMin + winSpanMin)})</span><br>`
        : it.metrics.is_fsd_dominated
        ? `<span style="color:var(--muted);">Slower across all scenarios</span><br>`
        : isEffTop(it)
        ? `<span style="color:var(--good);font-weight:600;">Top Trade-off Frontier</span><br>`
        : "";
      tooltip.innerHTML = `
        ${tierTxt}
        <strong>${fmtTime(it.dep_min)} &rarr; ${fmtTime(it.metrics.expected_arr_min)}</strong> (${esc(fallbackSummary(it))})<br>
        ${esc(it.legs.map((l) => l.route_short).join(" → "))}<br>
        Expected: <b>${fmtDur(it.metrics.expected_duration_min)}</b> (${esc(deltaStr)}${deltaStr !== "Fastest" ? " vs fastest" : ""})<br>
        Worst 10% avg: <b>${fmtDur(it.metrics.cvar90_duration_min)}</b> · 9-in-10: ${fmtDur(it.metrics.p90_duration_min)}<br>
        ${targetTxt} · Transfer OK: <b>${pct(it.metrics.prob_no_missed_transfer)}</b>
      `;
      const rect = $("chart-wrap").getBoundingClientRect();
      tooltip.style.left = `${Math.min(rect.width - 270, Math.max(8, e.clientX - rect.left + 12))}px`;
      tooltip.style.top = `${Math.max(8, e.clientY - rect.top - 70)}px`;
      tooltip.hidden = false;
    });
    g.addEventListener("mouseleave", () => {
      if (hoverLayer) hoverLayer.innerHTML = "";
      tooltip.hidden = true;
    });
  });
}

function scrollSelectedRowIntoView() {
  const row = document.querySelector('#unified-list .u-rowbtn[aria-expanded="true"]');
  if (row) {
    row.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

function shortHubName(name) {
  return String(name || "")
    .replace(/\s*\([^)]*\)/g, "")
    .replace(/\s+Hbf$/i, "")
    .trim();
}

function topFallbackOf(it) {
  let best = null;
  for (let ti = 0; ti < (it.transfer_nodes || []).length; ti++) {
    const tn = it.transfer_nodes[ti];
    for (const fb of tn.fallbacks || []) {
      const jp = fb.joint_prob ?? fb.trigger_prob ?? 0;
      const bestJp = best ? (best.joint_prob ?? best.trigger_prob ?? 0) : -1;
      if (!best || jp > bestJp) {
        best = { ...fb, jointProb: jp, hubIdx: ti, splitArr: it.legs[ti]?.arr_min ?? fb.next_dep_min };
      }
    }
  }
  return best;
}

function expectedHubSlip(tn, schedArr) {
  return (tn.fallbacks || []).reduce(
    (acc, fb) => acc + (fb.joint_prob ?? fb.trigger_prob ?? 0) * Math.max(0, fb.expected_final_arr_min - schedArr),
    0
  );
}

function legExpectedOverrun(lg) {
  return Math.max(lg.expected_arr_delay_min || 0, lg.live_delay_min || 0);
}

function hasUnabsorbedChronicTrain(it) {
  const legs = it.legs || [];
  const tns = it.transfer_nodes || [];
  for (let i = 0; i < legs.length; i++) {
    const ov = legExpectedOverrun(legs[i]);
    if (i < tns.length) {
      if (ov >= 12 && tns[i].catch_prob < 0.85) return true;
    } else if (ov >= 15) {
      return true;
    }
  }
  return false;
}

function transferRiskAssessment(it, tn, idx) {
  const inc = it.legs[idx];
  const overrun = inc ? legExpectedOverrun(inc) : 0;
  const puf = tn.scheduled_buffer_min - tn.min_transfer_min;
  const slipCost = expectedHubSlip(tn, it.scheduled_arr_min);
  const topFb = (tn.fallbacks || [])[0];
  const topSlip = topFb ? Math.max(0, Math.round(topFb.expected_final_arr_min - it.scheduled_arr_min)) : 0;
  if (overrun >= 12 && tn.catch_prob < 0.85) {
    return {
      level: "bad",
      reason: `${inc.route_short} avg +${Math.round(overrun)}m breaks ${tn.scheduled_buffer_min}m gap`,
    };
  }
  if (slipCost >= 25 || (tn.catch_prob < 0.65 && topSlip >= 50)) {
    return {
      level: "bad",
      reason: puf <= 3 ? `rushable, ${topSlip}m cliff if missed` : `${topSlip}m cliff if missed`,
    };
  }
  if (tn.catch_prob < 0.85) {
    return {
      level: "mid",
      reason: puf <= 3
        ? (topSlip > 0 ? (topSlip <= 45 ? `rushable, soft ${topSlip}m backup` : `rushable, ${topSlip}m backup`) : "rushable tight transfer")
        : "moderate transfer risk",
    };
  }
  if (overrun >= 12) {
    return {
      level: "good",
      reason: `${tn.scheduled_buffer_min}m gap absorbs ${inc.route_short} +${Math.round(overrun)}m`,
    };
  }
  return { level: "good", reason: "" };
}

function connectionOkColor(it) {
  if (it.transfers === 0 || it.metrics.prob_no_missed_transfer >= 0.75) return "var(--good)";
  const risks = (it.transfer_nodes || []).map((tn, idx) => transferRiskAssessment(it, tn, idx));
  if (hasUnabsorbedChronicTrain(it) || risks.some((r) => r.level === "bad")) return "var(--bad)";
  return "var(--mid)";
}

function computeWindowRanking(shown, wActive) {
  if (!shown.length) return { winScore: (r) => r.score, arrivalDominatedBy: new Map(), bestInWinId: null };
  const minDep = Math.min(...shown.map((r) => r.dep_min));
  const winScore = (r) => r.score + (wActive ? 0.45 * (r.dep_min - minDep) : 0);
  const arrivalDominatedBy = new Map();
  if (wActive) {
    for (const r of shown) {
      let bestDom = null;
      for (const a of shown) {
        if (a.dep_min >= r.dep_min) continue;
        if (
          a.metrics.p90_arr_min <= r.metrics.expected_arr_min + 2 &&
          a.metrics.cvar90_arr_min <= r.metrics.cvar90_arr_min + 3 &&
          a.metrics.expected_duration_min <= r.metrics.expected_duration_min + 30
        ) {
          if (!bestDom || a.dep_min < bestDom.dep_min) bestDom = a;
        }
      }
      if (bestDom) arrivalDominatedBy.set(r.id, bestDom);
    }
  }
  const nonDom = shown.filter((r) => !arrivalDominatedBy.has(r.id));
  const pool = nonDom.length ? nonDom : shown;
  const bestInWinId = [...pool].sort((a, b) => winScore(a) - winScore(b) || a.dep_min - b.dep_min)[0]?.id || null;
  return { winScore, arrivalDominatedBy, bestInWinId };
}

function renderWindowControlsUI(itins) {
  document.querySelectorAll("[data-win-start]").forEach((btn) => {
    const raw = btn.dataset.winStart;
    const active =
      raw === "now"
        ? startMode === "now"
        : raw === "all"
        ? startMode === "all"
        : startMode === "custom" && winStartMin === Number(raw);
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("[data-win-span]").forEach((btn) => {
    const val = Number(btn.dataset.winSpan);
    const active = startMode === "all" ? val === 999 : winSpanMin === val;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  const inp = $("win-start-input");
  if (inp) {
    inp.value = startMode === "custom" && winStartMin != null ? fmtTime(winStartMin).replace("+1d ", "") : "";
  }
  const sortBtn = $("sort-mode-btn");
  if (sortBtn) {
    sortBtn.textContent = sortMode === "best" ? "Sort: Best First" : "Sort: By Time";
    sortBtn.classList.toggle("btn-primary", sortMode === "best");
    sortBtn.classList.toggle("btn-secondary", sortMode !== "best");
  }
  document.querySelectorAll("[data-walk-offset]").forEach((btn) => {
    const active = Number(btn.dataset.walkOffset) === walkOffsetMin;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  const shadowBtn = $("shadow-toggle-btn");
  if (shadowBtn) {
    shadowBtn.classList.toggle("active", showDelayShadows);
    shadowBtn.setAttribute("aria-pressed", String(showDelayShadows));
  }
  const whBtn = $("chart-whiskers-btn");
  if (whBtn) {
    whBtn.classList.toggle("active", showAllChartWhiskers);
    whBtn.setAttribute("aria-pressed", String(showAllChartWhiskers));
  }
  renderWindowRibbon(itins);
}

function renderWindowRibbon(allItins) {
  const svg = $("window-ribbon");
  const cap = $("window-ribbon-cap");
  if (!svg) return;
  if (!allItins.length) {
    svg.innerHTML = "";
    if (cap) cap.innerHTML = "";
    return;
  }
  const minD = Math.max(240, Math.floor(Math.min(...allItins.map((r) => r.dep_min)) / 60) * 60);
  const maxD = Math.min(1440, Math.ceil(Math.max(...allItins.map((r) => r.dep_min)) / 60) * 60 + 20);
  const span = Math.max(60, maxD - minD);
  const rx = (m) => 12 + ((m - minD) / span) * 896;

  const effWinStart = getEffWinStart();
  const wActive = effWinStart != null && winSpanMin < 999;
  const wx1 = wActive ? rx(Math.max(minD, effWinStart)) : 12;
  const wx2 = wActive ? Math.min(908, rx(effWinStart + winSpanMin)) : 908;
  const winTxt = wActive
    ? `${fmtTime(effWinStart)} - ${fmtTime(effWinStart + winSpanMin)}`
    : startMode === "now"
    ? `From now (${allItins.length} upcoming)`
    : `All day (${allItins.length} departures)`;

  const bars = allItins
    .map((r) => {
      const x = rx(r.dep_min);
      const ok = r.transfers === 0 ? 1 : r.metrics.prob_no_missed_transfer;
      const inWin = !wActive || (r.dep_min >= effWinStart && r.dep_min <= effWinStart + winSpanMin);
      const h = Math.max(4, Math.round(ok * 24));
      return `<rect x="${(x - 4).toFixed(1)}" y="${30 - h}" width="8" height="${h}" rx="2" fill="${targetColor(ok)}" opacity="${inWin ? 1 : 0.28}" />`;
    })
    .join("");

  const q1 = minD + Math.round(span * 0.2);
  const q2 = minD + Math.round(span * 0.45);
  const q3 = minD + Math.round(span * 0.7);
  svg.innerHTML = `
    <rect x="${wx1.toFixed(1)}" y="2" width="${Math.max(18, wx2 - wx1).toFixed(1)}" height="30" rx="4" fill="var(--brand)" fill-opacity="0.14" stroke="var(--brand)" stroke-width="1" />
    ${bars}
    <rect data-ribbon-jump="${Math.floor(q1 / 30) * 30}" x="0" y="0" width="306" height="34" fill="transparent" style="cursor:pointer" />
    <rect data-ribbon-jump="${Math.floor(q2 / 30) * 30}" x="306" y="0" width="308" height="34" fill="transparent" style="cursor:pointer" />
    <rect data-ribbon-jump="${Math.floor(q3 / 30) * 30}" x="614" y="0" width="306" height="34" fill="transparent" style="cursor:pointer" />
  `;
  if (cap) {
    cap.innerHTML = `<span>${fmtTime(minD)}</span><span style="color:var(--text);">Window: ${esc(winTxt)} · click ribbon to jump</span><span>${fmtTime(maxD)}</span>`;
  }
}

function buildCascadeScenarios(it) {
  const scens = [
    {
      id: "A",
      title: "Plan A",
      sub: "On schedule",
      probVal: it.transfers === 0 ? 1.0 : it.metrics.prob_no_missed_transfer,
      prob: it.transfers === 0 ? "100%" : pct(it.metrics.prob_no_missed_transfer),
      arrMin: it.scheduled_arr_min,
      totalDurMin: Math.max(1, it.scheduled_duration_min),
      delta: "On plan",
      isRare: false,
      impact: it.transfers === 0
        ? "Direct train to destination"
        : `Holds if ${it.transfer_nodes.map((t) => shortHubName(t.station_name)).join(" and ")} catch`,
      segs: it.legs.map((lg, i) => ({
        l: i % 4,
        t: lg.route_short,
        a: lg.dep_min,
        b: lg.arr_min,
        dim: false,
        overrun: legExpectedOverrun(lg),
      })),
      waits: it.transfer_nodes.map((tn, i) => ({
        a: it.legs[i].arr_min,
        b: it.legs[i + 1].dep_min,
        txt: `${tn.scheduled_buffer_min}m`,
        err: transferRiskAssessment(it, tn, i).level === "bad",
      })),
      delayExt: null,
    },
  ];

  const ocf = (it.origin_cancel_fallbacks || [])[0];
  if (ocf) {
    const jp = ocf.joint_prob ?? ocf.trigger_prob ?? 0;
    const fLegs = ocf.fallback_legs && ocf.fallback_legs.length
      ? ocf.fallback_legs.map((fl, j) => ({ l: j % 4, t: fl.route_short, a: fl.dep_min, b: fl.arr_min, dim: false }))
      : [{ l: 0, t: ocf.next_route_short, a: ocf.next_dep_min, b: Math.round(ocf.expected_final_arr_min), dim: false }];
    const waits = [];
    for (let j = 0; j + 1 < fLegs.length; j++) {
      waits.push({ a: fLegs[j].b, b: fLegs[j + 1].a, txt: `${fLegs[j + 1].a - fLegs[j].b}m`, err: false });
    }
    const arrM = Math.round(ocf.expected_final_arr_min);
    const slip = Math.max(0, arrM - it.scheduled_arr_min);
    scens.push({
      id: "X0",
      title: `${ocf.next_route_short} ${fmtTime(ocf.next_dep_min)}`,
      sub: `${ocf.wait_added_min}m later`,
      probVal: jp,
      prob: jp > 0 && jp < 0.005 ? "<1%" : pct1(jp),
      arrMin: arrM,
      totalDurMin: Math.max(1, arrM - it.dep_min),
      delta: `${slip}m later`,
      isRare: jp < 0.05,
      impact: `If ${it.legs[0].route_short} canceled: board ${ocf.next_route_short} at ${fmtTime(ocf.next_dep_min)} -> ${fmtTime(arrM)} mean`,
      segs: fLegs,
      waits,
      delayExt: null,
    });
  }

  for (let ti = 0; ti < (it.transfer_nodes || []).length; ti++) {
    const tn = it.transfer_nodes[ti];
    const incLeg = it.legs[ti];
    const missTrainDep = it.legs[ti + 1]?.dep_min ?? tn.fallbacks?.[0]?.next_dep_min;
    const prevArr = incLeg.arr_min;
    const fbs = tn.fallbacks || [];
    for (let fi = 0; fi < fbs.length; fi++) {
      const fb = fbs[fi];
      const jp = fb.joint_prob ?? fb.trigger_prob ?? 0;
      const condP = fb.trigger_prob ?? jp;
      const prefixSegs = it.legs.slice(0, ti + 1).map((lg, k) => ({
        l: k % 4, t: lg.route_short, a: lg.dep_min, b: lg.arr_min, dim: true,
      }));
      const tailSegs = fb.fallback_legs && fb.fallback_legs.length
        ? fb.fallback_legs.map((fl, j) => ({
            l: (ti + 1 + j) % 4, t: fl.route_short, a: fl.dep_min, b: fl.arr_min, dim: false,
          }))
        : [{ l: (ti + 1) % 4, t: fb.next_route_short, a: fb.next_dep_min, b: Math.max(fb.next_dep_min + 10, Math.round(fb.expected_final_arr_min)), dim: false }];

      // Compute C1 incoming delay-extension segment + missed cutoffs + actual wait (never fake 138m wait)
      const minD = Math.max(1, fb.min_trigger_delay_min || Math.max(1, (fb.missed_dep_min ?? missTrainDep) - tn.min_transfer_min + 1 - prevArr));
      const minTrig = prevArr + minD;
      const maxTrig = Math.max(minTrig, tailSegs[0].a - tn.min_transfer_min);
      const rawTrig = fb.expected_trigger_arr_min ?? minTrig;
      const trigArr = Math.min(maxTrig, Math.max(minTrig, rawTrig));
      const missedCuts = [fb.missed_dep_min ?? missTrainDep];
      for (let k = 0; k < fi; k++) missedCuts.push(fbs[k].next_dep_min);

      const waits = [];
      for (let k = 0; k < ti; k++) {
        waits.push({ a: it.legs[k].arr_min, b: it.legs[k + 1].dep_min, txt: "", err: false, dim: true });
      }
      const actualWait = Math.max(0, tailSegs[0].a - trigArr);
      waits.push({ a: trigArr, b: tailSegs[0].a, txt: `${actualWait}m wait`, err: false });
      for (let j = 0; j + 1 < tailSegs.length; j++) {
        const w = Math.max(0, tailSegs[j + 1].a - tailSegs[j].b);
        waits.push({ a: tailSegs[j].b, b: tailSegs[j + 1].a, txt: w >= 25 ? `${w}m wait` : `${w}m`, err: false });
      }
      const arrM = Math.round(fb.expected_final_arr_min);
      const slip = Math.max(0, arrM - it.scheduled_arr_min);
      const headway = Math.max(0, fb.next_dep_min - missTrainDep);
      const condNote = `${pct(jp)} overall (${pct(condP)} if aboard ${incLeg.route_short})`;
      const triggerSub = minD >= 10 ? `If ≥+${minD}m late` : `${headway}m later`;
      scens.push({
        id: `T${ti}F${fi}`,
        title: `${fb.next_route_short} ${fmtTime(fb.next_dep_min)}`,
        sub: triggerSub,
        probVal: jp,
        prob: jp > 0 && jp < 0.005 ? "<1%" : pct(jp),
        arrMin: arrM,
        totalDurMin: Math.max(1, arrM - it.dep_min),
        delta: slip === 0 ? "Same arrival" : `${slip}m later`,
        isRare: jp < 0.05,
        impact: `${condNote}: miss ${fb.missed_route_short || "plan"} ${fmtTime(fb.missed_dep_min ?? missTrainDep)} at ${shortHubName(tn.station_name)} -> ${tailSegs.map((s) => `${s.t} ${fmtTime(s.a)}`).join(" -> ")} (${fmtTime(arrM)} mean)`,
        segs: [...prefixSegs, ...tailSegs],
        waits,
        delayExt: { a: prevArr, b: trigArr, minDelay: minD, missedCuts },
      });
    }
  }
  return scens;
}

function drawOverviewTimeline(it, xFn, sharedClock, vbW = 640, endCap = 465) {
  const compact = vbW <= 400;
  const fb = topFallbackOf(it);
  const segsHtml = it.legs
    .map((lg, i) => {
      const x1 = xFn(lg.dep_min);
      const x2 = xFn(lg.arr_min);
      let bar = `<line x1="${x1.toFixed(1)}" y1="14" x2="${x2.toFixed(1)}" y2="14" stroke="${LEG_COLORS[i % 4]}" stroke-width="5" stroke-linecap="butt" />`;
      if (showDelayShadows) {
        const overrun = legExpectedOverrun(lg);
        if (overrun >= 2) {
          const sx2 = Math.min(endCap, xFn(lg.arr_min + overrun));
          const clr = overrun >= 12 ? "var(--bad)" : "var(--mid)";
          const op = overrun >= 12 ? "0.9" : "0.55";
          bar += `<line x1="${x2.toFixed(1)}" y1="19.5" x2="${Math.max(x2 + 2, sx2).toFixed(1)}" y2="19.5" stroke="${clr}" stroke-width="3" stroke-linecap="butt" opacity="${op}" />`;
        }
      }
      return bar;
    })
    .join("");
  const bridgesHtml = (it.transfer_nodes || [])
    .map((tn, i) => {
      const a = it.legs[i].arr_min;
      const b = it.legs[i + 1].dep_min;
      const risk = transferRiskAssessment(it, tn, i);
      const clr = risk.level === "bad" ? "var(--bad)" : risk.level === "mid" ? "var(--mid)" : "var(--muted)";
      const w = risk.level === "bad" ? 2 : 1.5;
      return `<line x1="${xFn(a).toFixed(1)}" y1="14" x2="${xFn(b).toFixed(1)}" y2="14" stroke="${clr}" stroke-width="${w}" stroke-dasharray="2 2" />`;
    })
    .join("");

  let whHtml = "";
  if (fb) {
    const whEnd = Math.round(fb.expected_final_arr_min);
    const whDur = Math.max(1, whEnd - it.dep_min);
    const sx = xFn(fb.splitArr);
    const ex = Math.min(endCap, xFn(whEnd));
    const slip = Math.max(0, whEnd - it.scheduled_arr_min);
    const jp = fb.jointProb ?? fb.joint_prob ?? fb.trigger_prob ?? 0;
    const whClr = (jp >= 0.25 && slip >= 50) || hasUnabsorbedChronicTrain(it) ? "var(--bad)" : "var(--muted)";
    const whTxt = compact
      ? `${pct(jp)} -> ${fmtDur(whDur)} (${fmtTime(whEnd)})`
      : `${pct(jp)} -> ${fmtDur(whDur)} (${fmtTime(whEnd)}, ${esc(fb.next_route_short)})`;
    whHtml = `
      <path d="M ${sx.toFixed(1)} 17 L ${sx.toFixed(1)} 31 L ${ex.toFixed(1)} 31" fill="none" stroke="${whClr}" stroke-width="1.4" stroke-dasharray="3 2" />
      <circle cx="${ex.toFixed(1)}" cy="31" r="3" fill="${whClr}" />
      <text x="${(ex + 5).toFixed(1)}" y="35" font-size="${compact ? 10.5 : 11.5}" fill="${whClr}">${whTxt}</text>
    `;
  } else if (!sharedClock) {
    const ex = Math.min(endCap, xFn(it.scheduled_arr_min));
    whHtml = `<text x="${(ex + 5).toFixed(1)}" y="18" font-size="${compact ? 10.5 : 11.5}" fill="var(--good)">Direct ${fmtDur(it.scheduled_duration_min)}</text>`;
  }

  return `<svg width="100%" height="44" viewBox="0 0 ${vbW} 44" aria-hidden="true">${bridgesHtml}${segsHtml}${whHtml}</svg>`;
}

function drawCascadeSvg(it, scens, xFn, vbW = 640, endCap = 470) {
  const compact = vbW <= 400;
  const topPad = compact ? 22 : 20;
  const rowH = compact ? 58 : 54;
  const h = topPad + scens.length * rowH;
  const guides = [
    ...it.legs.map((lg, i) => ({ m: lg.dep_min, clr: LEG_COLORS[i % 4], lbl: fmtTime(lg.dep_min) })),
    { m: it.scheduled_arr_min, clr: "var(--muted)", lbl: fmtTime(it.scheduled_arr_min) },
  ];
  let lastLblX = -99;
  const minGuideGap = compact ? 42 : 42;
  const guidesHtml = guides
    .map((g) => {
      const gx = xFn(g.m);
      const showLbl = gx - lastLblX >= minGuideGap;
      if (showLbl) lastLblX = gx;
      const lx = Math.min(vbW - 22, Math.max(22, gx));
      return `<line x1="${gx.toFixed(1)}" y1="16" x2="${gx.toFixed(1)}" y2="${h}" stroke="${g.clr}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.5" />
        ${showLbl ? `<text x="${lx.toFixed(1)}" y="12" text-anchor="middle" font-size="11.5" fill="${g.clr}">${esc(g.lbl)}</text>` : ""}`;
    })
    .join("");

  const rowsHtml = scens
    .map((sc, idx) => {
      const y = topPad + (compact ? 26 : 26) + idx * rowH;
      const act = sc.id === selectedCaseId;
      const op = !act && selectedCaseId !== "A" ? 0.35 : 1;
      const lastB = sc.segs[sc.segs.length - 1].b;
      const lastBX = Math.min(endCap, xFn(lastB));
      const endX = Math.min(endCap, xFn(Math.max(lastB, sc.arrMin)));
      const tailWhisker = endX - lastBX >= 4
        ? `<line x1="${lastBX.toFixed(1)}" y1="${y}" x2="${endX.toFixed(1)}" y2="${y}" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="2 3" opacity="0.7" />`
        : "";
      let lastWaitX = -99;
      const waitsHtml = sc.waits
        .map((w) => {
          const wx1 = Math.min(endCap, xFn(w.a));
          const wx2 = Math.min(endCap, xFn(w.b));
          const mx = (wx1 + wx2) / 2;
          const clr = w.err ? "var(--bad)" : "var(--muted)";
          const fits = wx2 - wx1 >= 22 || !w.dim;
          const spaced = Math.abs(mx - lastWaitX) >= (compact ? 28 : 22);
          const showW = Boolean(w.txt && fits && spaced);
          if (showW) lastWaitX = mx;
          const wlbl = showW ? `<text x="${mx.toFixed(1)}" y="${y + 17}" text-anchor="middle" font-size="11.5" fill="${clr}">${esc(w.txt)}</text>` : "";
          return `<line x1="${wx1.toFixed(1)}" y1="${y}" x2="${wx2.toFixed(1)}" y2="${y}" stroke="${clr}" stroke-width="1.5" stroke-dasharray="2 2" opacity="${w.dim ? 0.35 : 1}" />${wlbl}`;
        })
        .join("");

      let delayExtHtml = "";
      if (sc.delayExt) {
        const dx1 = Math.min(endCap, xFn(sc.delayExt.a));
        const dx2 = Math.min(endCap, Math.max(dx1 + 2, xFn(sc.delayExt.b)));
        const extClr = sc.delayExt.minDelay >= 20 ? "var(--bad)" : "var(--mid)";
        delayExtHtml += `<line x1="${dx1.toFixed(1)}" y1="${y}" x2="${dx2.toFixed(1)}" y2="${y}" stroke="${extClr}" stroke-width="3.5" stroke-dasharray="4 2" opacity="0.88" />`;
        for (const cutMin of sc.delayExt.missedCuts || []) {
          const cx = xFn(cutMin);
          if (cx >= dx1 - 2 && cx <= dx2 + 2) {
            delayExtHtml += `<path d="M ${(cx - 3).toFixed(1)} ${y - 4} L ${(cx + 3).toFixed(1)} ${y + 4} M ${(cx - 3).toFixed(1)} ${y + 4} L ${(cx + 3).toFixed(1)} ${y - 4}" stroke="var(--bad)" stroke-width="1.4" />`;
          }
        }
        if (dx2 - dx1 >= 44) {
          const dLbl = dx2 - dx1 >= 62 ? `≥+${sc.delayExt.minDelay}m delay` : `≥+${sc.delayExt.minDelay}m`;
          delayExtHtml += `<text x="${((dx1 + dx2) / 2).toFixed(1)}" y="${y - 9}" text-anchor="middle" font-size="11" fill="${extClr}">${dLbl}</text>`;
        }
      }

      let lastSegLblRight = -99;
      const segsHtml = sc.segs
        .map((s) => {
          const sx1 = Math.min(endCap, xFn(s.a));
          const sx2 = Math.min(endCap, xFn(s.b));
          const sw = sx2 - sx1;
          const mx = (sx1 + sx2) / 2;
          const dur = s.b - s.a;
          const fullLbl = `${s.t} ${dur}m`;
          const shortLbl = `${dur}m`;
          let lbl = "";
          let lx = mx;
          const tryFit = (txt, minSw) => {
            if (sw < minSw) return false;
            const halfW = (txt.length * 6.2) / 2;
            const cx = Math.max(halfW + 2, mx);
            if (cx - halfW < lastSegLblRight + 5) return false;
            lbl = txt;
            lx = cx;
            lastSegLblRight = cx + halfW;
            return true;
          };
          if (!tryFit(fullLbl, compact ? 58 : 64)) {
            tryFit(shortLbl, compact ? 20 : 22);
          }
          let shadow = "";
          if (idx === 0 && showDelayShadows && (s.overrun || 0) >= 2) {
            const ox2 = Math.min(endCap, xFn(s.b + s.overrun));
            const sClr = s.overrun >= 12 ? "var(--bad)" : "var(--mid)";
            shadow = `<line x1="${sx2.toFixed(1)}" y1="${y + 5.5}" x2="${Math.max(sx2 + 2, ox2).toFixed(1)}" y2="${y + 5.5}" stroke="${sClr}" stroke-width="3" stroke-linecap="butt" opacity="${s.overrun >= 12 ? 0.9 : 0.55}" />`;
          }
          const lw = compact ? (act ? 6 : 4.8) : (act ? 5.5 : 4);
          return `<line x1="${sx1.toFixed(1)}" y1="${y}" x2="${sx2.toFixed(1)}" y2="${y}" stroke="${LEG_COLORS[s.l % 4]}" stroke-width="${lw}" stroke-linecap="butt" opacity="${s.dim ? 0.3 : 1}" />
            ${shadow}
            ${lbl ? `<text x="${lx.toFixed(1)}" y="${y - 9}" text-anchor="middle" font-size="11.5" fill="var(--text)" opacity="${s.dim ? 0.6 : 1}">${esc(lbl)}</text>` : ""}`;
        })
        .join("");
      const endLbl = compact
        ? `${fmtDur(sc.totalDurMin)} (${fmtTime(sc.arrMin)})`
        : `${fmtDur(sc.totalDurMin)} · ${fmtTime(sc.arrMin)} (${esc(sc.delta)})`;
      return `<g data-case="${esc(sc.id)}" opacity="${op}" style="cursor:pointer">
        <rect x="0" y="${y - 23}" width="${vbW}" height="${rowH - 4}" fill="transparent" />
        ${waitsHtml}${delayExtHtml}${segsHtml}${tailWhisker}
        <text x="${(endX + (compact ? 5 : 7)).toFixed(1)}" y="${y + 4}" font-size="11.5" fill="var(--text)" font-weight="${act ? 700 : 400}">${endLbl}</text>
      </g>`;
    })
    .join("");

  return `<svg width="100%" height="${h}" viewBox="0 0 ${vbW} ${h}" aria-label="Full fallback cascades aligned to leg departure times">${guidesHtml}${rowsHtml}</svg>`;
}

function renderUnifiedDrawer(it, data, sharedX, compact, vbW = 640) {
  const dlMode = data.deadline_min != null;
  const dlStr = dlMode ? fmtTime(data.deadline_min) : "";
  const tp = targetProb(it, data);
  const deltaStr = fmtDelta(it.metrics.delta_vs_fastest_min);
  const dlImpossible = dlMode && (data.itineraries || []).every((x) => (x.metrics.prob_arrive_by_deadline ?? 0) < 0.05);
  const sprintBadge = walkOffsetMin < 0 ? ` <span class="pill pill-brand">Sprint ${Math.max(2, 6 + walkOffsetMin)}m walk</span>` : "";

  let verdictHtml = "";
  if (dlImpossible) {
    verdictHtml = `<div class="verdict-box verdict-warn"><span><strong>⚠ Cannot arrive by ${esc(dlStr)}</strong> — showing ${it.id === data.best_tradeoff_id ? "fastest overall" : "selected"} departure (${fmtDur(it.metrics.expected_duration_min)} mean).${sprintBadge}</span></div>`;
  } else if (it.id === data.best_tradeoff_id) {
    verdictHtml = `<div class="verdict-box verdict-best"><span><strong>★ Best Trade-off</strong> — ${deltaStr === "Fastest" ? "fastest mean time" : `${deltaStr} vs fastest`} with ${fmtDur(it.metrics.cvar90_duration_min)} worst-10% protection.${sprintBadge}</span></div>`;
  } else if (it.metrics.is_pareto_optimal && !it.metrics.is_fsd_dominated) {
    verdictHtml = `<div class="verdict-box verdict-good"><span><strong>✓ Top Trade-off Frontier</strong> — not beaten on speed, worst-10% time, and transfer safety simultaneously.${sprintBadge}</span></div>`;
  } else if (sprintBadge) {
    verdictHtml = `<div class="verdict-box"><span>${sprintBadge} · Mean ${fmtDur(it.metrics.expected_duration_min)} · Worst 10% ${fmtDur(it.metrics.cvar90_duration_min)}</span></div>`;
  }

  const activeIdx = Math.min(selectedTransferIdx, Math.max(0, (it.transfer_nodes?.length || 1) - 1));
  const stripHtml = `
    <div class="transfer-strip">
      <div class="tr-chip">
        <div class="tr-chip-head"><span>${esc(shortHubName(it.legs[0].from_name))} (${esc(it.legs[0].route_short)})</span><span style="color:var(--good)">${pct(1 - it.legs[0].p_cancel)} runs</span></div>
        <div class="muted">Departs ${fmtTime(it.dep_min)} · avg delay +${it.legs[0].expected_arr_delay_min.toFixed(1)}m${it.legs[0].live_delay_min > 0 ? ` · LIVE +${it.legs[0].live_delay_min}m` : ""}</div>
      </div>
      ${(it.transfer_nodes || []).map((tn, i) => {
        const puf = tn.scheduled_buffer_min - tn.min_transfer_min;
        const risk = transferRiskAssessment(it, tn, i);
        const chipCls = risk.level === "bad" ? "tr-chip-risk" : risk.level === "mid" ? "tr-chip-warn" : "";
        const txtClr = risk.level === "bad" ? "var(--bad)" : risk.level === "mid" ? "var(--mid)" : "var(--good)";
        const reasonTxt = risk.reason ? ` · ${risk.reason}` : "";
        return `<button type="button" class="tr-chip tr-chip-btn ${chipCls}" data-tr-idx="${i}" aria-pressed="${i === activeIdx}">
          <div class="tr-chip-head">
            <span>${esc(shortHubName(tn.station_name))}</span>
            <span class="tr-chip-right">${renderTransferSparkSvg(it, tn, i)}<span style="color:${txtClr}">${pct(tn.catch_prob)} catch</span></span>
          </div>
          <div class="muted">${tn.scheduled_buffer_min}m Umstieg (${puf}m Puffer)${esc(reasonTxt)}</div>
        </button>`;
      }).join("")}
    </div>
    <div class="leg-stops-bar">
      <span class="muted">Train stops:</span>
      ${it.legs.map((lg, li) => `<button type="button" class="leg-stop-pill" data-open-trip-leg="${li}">${esc(lg.route_short)} (${esc(shortHubName(lg.from_name))} &rarr; ${esc(shortHubName(lg.to_name))})</button>`).join("")}
    </div>
  `;

  const histHtml = renderLinkedHistSplit(it, data, compact);

  const scens = buildCascadeScenarios(it);
  const nonRare = scens.filter((s) => !s.isRare);
  const rareScens = scens.filter((s) => s.isRare);
  if (nonRare.length <= 1 && rareScens.length > 0) {
    nonRare.push(rareScens.shift());
  }
  const rareSum = rareScens.reduce((a, s) => a + (s.probVal || 0), 0);
  const rareSelected = rareScens.some((s) => s.id === selectedCaseId);
  const visibleScens = (showRareCascades || rareSelected) ? scens : nonRare;
  const activeSc = visibleScens.find((s) => s.id === selectedCaseId) || visibleScens[0];
  if (!visibleScens.some((s) => s.id === selectedCaseId)) selectedCaseId = "A";

  const vStart = Math.min(it.dep_min, ...visibleScens.flatMap((s) => s.segs.map((g) => g.a)));
  const vEnd = Math.max(it.scheduled_arr_min, ...visibleScens.map((s) => Math.max(s.arrMin, ...s.segs.map((g) => g.b))));
  const vSpan = Math.max(45, vEnd - vStart);
  const cPlotW = compact ? 248 : 455;
  const cEndCap = compact ? 256 : 468;
  const dxFn = (m) => 8 + ((m - vStart) / vSpan) * cPlotW;

  const rareBtnHtml = rareScens.length > 0
    ? `<button type="button" class="cascade-rare-btn" data-toggle-rare="1">${
        showRareCascades || rareSelected
          ? `Hide ${rareScens.length} rare (&lt;5%)`
          : `+${rareScens.length} rare (&lt;5%) · ${rareSum > 0 && rareSum < 0.005 ? "&lt;1%" : pct(rareSum)}`
      }</button>`
    : "";

  const cascadeHtml = `
    <div class="cascade-grid">
      <div class="cases cascade-btns">
        ${visibleScens.map((sc) => `
          <button type="button" class="cascade-btn" data-case="${esc(sc.id)}" aria-pressed="${activeSc.id === sc.id}">
            <div class="cascade-btn-row"><strong>${esc(sc.title)}</strong><span class="cascade-dur">${fmtDur(sc.totalDurMin)}</span></div>
            <div class="cascade-btn-row muted"><span>${esc(sc.sub)}</span><span>${esc(sc.prob)} ${fmtTime(sc.arrMin)}</span></div>
          </button>
        `).join("")}
        ${rareBtnHtml}
      </div>
      ${drawCascadeSvg(it, visibleScens, dxFn, vbW, cEndCap)}
    </div>
    <div class="cascade-impact">
      <span><strong>${esc(activeSc.title)} &rarr; ${fmtDur(activeSc.totalDurMin)} (${fmtTime(activeSc.arrMin)}, ${esc(activeSc.delta)}):</strong> <span class="muted">${esc(activeSc.impact)}</span></span>
      <span class="muted">CVaR₉₀ ${fmtDur(it.metrics.cvar90_duration_min)} · ≤15m ${pct(it.metrics.prob_on_time_15m)} · Refund ≥60m ${pct(it.metrics.prob_fahrgastrechte_60m)}</span>
    </div>
  `;

  const leg0Trip = it.legs[0]?.trip_id;
  const simHtml = leg0Trip
    ? `<div class="drawer-foot">
        <div class="muted">Mean <b>${fmtDur(it.metrics.expected_duration_min)}</b> · Worst 10% <b>${fmtDur(it.metrics.cvar90_duration_min)}</b> · ${dlMode ? `Arrive ≤${esc(dlStr)}` : "Fast Target"} <b>${pct1(tp)}</b></div>
        <div class="win-row">
          <span class="muted">Live Sim (${esc(it.legs[0].route_short)}):</span>
          <button type="button" class="btn btn-secondary btn-sm" data-sim-delay="15">Sim +15m</button>
          <button type="button" class="btn btn-secondary btn-sm" data-sim-delay="30">Sim +30m</button>
          <button type="button" class="btn btn-danger-outline btn-sm" data-sim-cancel="1">Sim Cancel</button>
        </div>
      </div>`
    : "";

  return `<div class="u-drawer u-drawer-modal" data-drawer="${esc(it.id)}">
    ${verdictHtml}
    ${it.bottleneck_warnings?.length ? `<div class="win-row">${it.bottleneck_warnings.map((w) => `<span class="pill pill-mid">⚠ ${esc(w)}</span>`).join("")}</div>` : ""}
    ${stripHtml}
    ${cascadeHtml}
    ${histHtml}
    ${simHtml}
  </div>`;
}

function renderUnifiedView(data) {
  const allItins = data.itineraries || [];
  renderWindowControlsUI(allItins);

  const dlMode = data.deadline_min != null;
  const dlStr = dlMode ? fmtTime(data.deadline_min) : "";
  const dlImpossible = dlMode && allItins.length > 0 && allItins.every((x) => (x.metrics.prob_arrive_by_deadline ?? 0) < 0.05);
  const isEffectiveTop = (it) =>
    dlMode && !dlImpossible ? Boolean(it.metrics.is_pareto_optimal && targetProb(it, data) >= 0.05) : isTopTier(it);

  const effectiveTop = allItins.filter(isEffectiveTop);
  $("filter-all-btn").textContent = `All (${allItins.length})`;
  $("filter-pareto-btn").textContent = `Top Trade-offs (${effectiveTop.length})`;
  $("filter-all-btn").classList.toggle("active", !paretoOnlyFilter);
  $("filter-all-btn").setAttribute("aria-pressed", String(!paretoOnlyFilter));
  $("filter-pareto-btn").classList.toggle("active", paretoOnlyFilter);
  $("filter-pareto-btn").setAttribute("aria-pressed", String(paretoOnlyFilter));

  let shown = paretoOnlyFilter && effectiveTop.length ? effectiveTop : allItins;
  const effWinStart = getEffWinStart();
  const wActive = effWinStart != null && winSpanMin < 999;
  if (wActive) {
    shown = shown.filter((r) => r.dep_min >= effWinStart && r.dep_min <= effWinStart + winSpanMin);
  }
  if (!shown.length) {
    $("table-count").textContent = `0 departures match window ${wActive ? `${fmtTime(effWinStart)} - ${fmtTime(effWinStart + winSpanMin)}` : ""}`;
    $("timeline-axis").innerHTML = "";
    $("unified-list").innerHTML = `<div style="padding:1.25rem;" class="muted">No departures inside this window. Pick another time on the ribbon or choose Full / All day.</div>`;
    return;
  }

  const { winScore, arrivalDominatedBy, bestInWinId } = computeWindowRanking(shown, wActive);
  shown = [...shown].sort((a, b) => {
    if (sortMode !== "best") return a.dep_min - b.dep_min;
    const domDiff = (arrivalDominatedBy.has(a.id) ? 1 : 0) - (arrivalDominatedBy.has(b.id) ? 1 : 0);
    return domDiff || winScore(a) - winScore(b) || a.dep_min - b.dep_min;
  });

  const compact = isCompactView();
  const vbW = compact ? 360 : 640;
  const plotW = compact ? 196 : 460;
  const endCap = compact ? 204 : 470;
  const depSpan = Math.max(...shown.map((r) => r.dep_min)) - Math.min(...shown.map((r) => r.dep_min));
  const sharedClock = (wActive || (startMode === "now" && depSpan <= 240)) && depSpan <= 360;
  let sharedX = null;
  if (sharedClock) {
    const cStart = Math.floor(Math.min(...shown.map((r) => r.dep_min)) / 30) * 30;
    const maxArr = Math.max(
      ...shown.map((r) => {
        const fb = topFallbackOf(r);
        return Math.max(r.scheduled_arr_min + 20, fb ? fb.expected_final_arr_min + 10 : 0);
      })
    );
    const cEnd = Math.ceil((maxArr + 12) / 30) * 30;
    const span = Math.max(60, cEnd - cStart);
    sharedX = (m) => 8 + ((m - cStart) / span) * plotW;
    const step = compact ? (span > 180 ? 90 : 60) : (span > 260 ? 60 : 30);
    const ticks = [];
    for (let m = cStart; m <= cEnd - 15; m += step) ticks.push(m);
    $("timeline-axis").innerHTML = `
      <span class="axis-pad">Connection (click row for Puffer + cascades)</span>
      <svg width="100%" height="20" viewBox="0 0 ${vbW} 20" aria-hidden="true">
        ${ticks.map((m) => `<text x="${Math.max(18, sharedX(m)).toFixed(1)}" y="14" text-anchor="middle" font-size="${compact ? 10.5 : 11.5}" fill="var(--muted)">${fmtTime(m)}</text>`).join("")}
      </svg>`;
  } else {
    $("timeline-axis").innerHTML = `
      <span class="axis-pad">Connection (click row for Puffer + cascades)</span>
      <span>Duration &amp; Plan B whisker · pick a <b>Leave from</b> time above for shared wall-clock alignment</span>`;
  }

  const relSpans = shown
    .map((r) => Math.max(r.scheduled_duration_min, topFallbackOf(r) ? topFallbackOf(r).expected_final_arr_min - r.dep_min : 0))
    .sort((a, b) => a - b);
  const p85Span = relSpans[Math.min(relSpans.length - 1, Math.floor(relSpans.length * 0.85))] || 240;
  const maxRelSpan = Math.max(150, Math.min(relSpans[relSpans.length - 1] || 240, p85Span));

  $("table-count").textContent = `${shown.length} of ${allItins.length} departures (${data.mode}) · click any row for details`;

  const list = $("unified-list");
  list.innerHTML = shown
    .map((r) => {
      const isSelected = r.id === selectedId;
      const isGlobalBest = r.id === data.best_tradeoff_id;
      const isWinBest = !isGlobalBest && wActive && r.id === bestInWinId;
      const hasLive = r.legs.some((l) => (l.live_delay_min || 0) > 0 || l.live_canceled);
      const dom = !isGlobalBest && r.metrics.is_fsd_dominated;

      const domByEarlier = arrivalDominatedBy.get(r.id);
      const badge = isGlobalBest
        ? `<span class="micro-badge micro-best">★ Best</span>`
        : isWinBest
        ? `<span class="micro-badge micro-best">Window Best</span>`
        : domByEarlier
        ? `<span class="micro-badge micro-muted" title="Earlier ${fmtTime(domByEarlier.dep_min)} arrives earlier even on bad days">Later arrival</span>`
        : isEffectiveTop(r)
        ? `<span class="micro-badge micro-pareto">Top Tier</span>`
        : "";
      const okBadge = r.transfers === 0
        ? `<span class="u-ok" style="color:var(--good)">Direct</span>`
        : `<span class="u-ok" style="color:${connectionOkColor(r)}">${pct(r.metrics.prob_no_missed_transfer)} OK</span>`;

      const trText = r.transfers === 0
        ? `<span>Direct (${esc(r.legs[0].route_short)})</span>`
        : (r.transfer_nodes || [])
            .map((tn, idx) => {
              const risk = transferRiskAssessment(r, tn, idx);
              const cls = risk.level === "bad" ? "color:var(--bad);font-weight:600" : risk.level === "mid" ? "color:var(--mid);font-weight:600" : "";
              return `<span style="${cls}">${esc(shortHubName(tn.station_name))} ${tn.scheduled_buffer_min}m (${pct(tn.catch_prob)})</span>`;
            })
            .join("");

      const ovX = sharedX || ((m) => Math.min(endCap, 8 + ((m - r.dep_min) / maxRelSpan) * plotW));

      return `<div class="u-item">
        <button type="button" class="u-rowbtn ${dom ? "row-dominated" : ""} ${isSelected ? "u-row-selected" : ""}" data-dep-id="${esc(r.id)}">
          <div class="u-meta">
            <div class="u-meta-top">
              <span class="u-times">${fmtTime(r.dep_min)} &rarr; ${fmtTime(r.scheduled_arr_min)} ${badge}${hasLive ? ' <span class="pill pill-mid">LIVE</span>' : ""}</span>
              ${okBadge}
            </div>
            <div class="u-dur-row"><strong class="u-dur-main">${fmtDur(r.metrics.expected_duration_min)} avg</strong><span class="u-dur-plan">(${fmtDur(r.scheduled_duration_min)} plan)</span></div>
            <div class="u-trs">${trText}</div>
          </div>
          ${drawOverviewTimeline(r, ovX, sharedClock, vbW, endCap - (compact ? 0 : 5))}
        </button>
      </div>`;
    })
    .join("");

  list.querySelectorAll(".u-rowbtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      openDetailModal(btn.dataset.depId);
    });
  });
}

function openDetailModal(depId) {
  selectedId = depId;
  detailModalOpen = true;
  selectedCaseId = "A";
  selectedHistOutcome = 0;
  showRareCascades = false;
  const itObj = (lastRouteData?.itineraries || []).find((x) => x.id === selectedId);
  const tns = itObj?.transfer_nodes || [];
  let worstIdx = 0;
  let worstProb = 2;
  tns.forEach((n, idx) => {
    if (n.catch_prob < worstProb) {
      worstProb = n.catch_prob;
      worstIdx = idx;
    }
  });
  selectedTransferIdx = worstIdx;
  if (lastRouteData) renderAll();
  const dlg = $("detail-modal");
  const body = $("detail-modal-body");
  if (dlg && typeof dlg.showModal === "function" && !dlg.open) {
    dlg.showModal();
    dlg.focus({ preventScroll: true });
  }
  if (body) body.scrollTop = 0;
}

function renderDetailModal(data) {
  const dlg = $("detail-modal");
  const body = $("detail-modal-body");
  if (!dlg || !body || !data) return;
  const it = (data.itineraries || []).find((x) => x.id === selectedId);
  if (!detailModalOpen || !it) {
    if (dlg.open) dlg.close();
    return;
  }
  const compact = isCompactView();
  const prevScroll = body.scrollTop;
  $("detail-modal-title").textContent = `${fmtTime(it.dep_min)} → ${fmtTime(it.scheduled_arr_min)}`;
  $("detail-modal-sub").textContent = `${fmtDur(it.metrics.expected_duration_min)} avg (${fmtDur(it.scheduled_duration_min)} plan) · ${data.origin_name} → ${data.dest_name}`;
  const okEl = $("detail-modal-ok");
  if (okEl) {
    if (it.transfers === 0) {
      okEl.textContent = "Direct";
      okEl.style.color = "var(--good)";
    } else {
      okEl.textContent = `${pct(it.metrics.prob_no_missed_transfer)} OK`;
      okEl.style.color = connectionOkColor(it);
    }
  }
  body.innerHTML = renderUnifiedDrawer(it, data, null, compact, compact ? 360 : 640);
  body.scrollTop = prevScroll;

  const openDrawer = body.querySelector("[data-drawer]");
  if (!openDrawer) return;
  openDrawer.querySelectorAll("[data-tr-idx]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      selectedTransferIdx = Number(el.dataset.trIdx);
      selectedHistOutcome = 0;
      renderDetailModal(data);
    });
  });
  openDrawer.querySelectorAll("[data-hist-outcome]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      selectedHistOutcome = Number(el.dataset.histOutcome);
      if (el.dataset.syncCase) selectedCaseId = el.dataset.syncCase;
      else if (selectedHistOutcome === 0) selectedCaseId = "A";
      else selectedCaseId = `T${selectedTransferIdx}F${selectedHistOutcome - 1}`;
      renderDetailModal(data);
    });
  });
  openDrawer.querySelectorAll("[data-hist-peak]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      const pi = Number(el.dataset.histPeak);
      const peaks = it?.metrics?.arrival_peaks || [];
      const pk = peaks[pi];
      if (!pk) return;
      if (pk.is_plan_a) {
        selectedHistOutcome = 0;
        selectedCaseId = "A";
      } else {
        let bestMatch = null;
        (it?.transfer_nodes || []).forEach((n, hi) => {
          (n.fallbacks || []).forEach((fb, fi) => {
            const diff = Math.abs(fb.expected_final_arr_min - pk.arr_min);
            const bias = hi === selectedTransferIdx ? -1 : 0;
            if (!bestMatch || diff + bias < bestMatch.score) {
              bestMatch = { hi, fi, score: diff + bias };
            }
          });
        });
        if (bestMatch) {
          selectedTransferIdx = bestMatch.hi;
          selectedHistOutcome = bestMatch.fi + 1;
          selectedCaseId = `T${bestMatch.hi}F${bestMatch.fi}`;
        }
      }
      renderDetailModal(data);
    });
  });
  openDrawer.querySelectorAll("[data-open-trip-leg]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      openTripModal(it, Number(el.dataset.openTripLeg));
    });
  });
  openDrawer.querySelectorAll("[data-case]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      selectedCaseId = el.dataset.case;
      if (selectedCaseId === "A") {
        selectedHistOutcome = 0;
      } else {
        const m = /^T(\d+)F(\d+)$/.exec(selectedCaseId);
        if (m) {
          selectedTransferIdx = Number(m[1]);
          selectedHistOutcome = Number(m[2]) + 1;
        }
      }
      renderDetailModal(data);
    });
  });
  const rareToggle = openDrawer.querySelector("[data-toggle-rare]");
  if (rareToggle) {
    rareToggle.addEventListener("click", (e) => {
      e.stopPropagation();
      showRareCascades = !showRareCascades;
      if (!showRareCascades) {
        selectedCaseId = "A";
        selectedHistOutcome = 0;
      }
      renderDetailModal(data);
    });
  }
  const leg0Trip = it?.legs[0]?.trip_id;
  if (leg0Trip) {
    openDrawer.querySelectorAll("[data-sim-delay]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        injectDisruption(leg0Trip, Number(btn.dataset.simDelay), false);
      });
    });
    openDrawer.querySelectorAll("[data-sim-cancel]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        injectDisruption(leg0Trip, 0, true);
      });
    });
  }
}

async function openTripModal(it, legIdx) {
  tripModalLegs = it.legs || [];
  tripModalIdx = Math.min(Math.max(0, legIdx || 0), Math.max(0, tripModalLegs.length - 1));
  const dlg = $("trip-modal");
  if (!dlg) return;
  if (typeof dlg.showModal === "function" && !dlg.open) dlg.showModal();
  await renderTripModalBody();
}

async function renderTripModalBody() {
  const leg = tripModalLegs[tripModalIdx];
  if (!leg) return;
  $("trip-modal-title").textContent = `${leg.route_short} · Full Train Trajectory`;
  $("trip-modal-sub").textContent = `${fmtTime(leg.dep_min)} ${leg.from_name} → ${fmtTime(leg.arr_min)} ${leg.to_name}`;
  $("trip-modal-legs").innerHTML = tripModalLegs
    .map(
      (lg, idx) =>
        `<button type="button" class="win-btn" data-trip-leg-tab="${idx}" aria-pressed="${idx === tripModalIdx}">${esc(lg.route_short)}</button>`
    )
    .join("");
  $("trip-modal-legs")
    .querySelectorAll("[data-trip-leg-tab]")
    .forEach((btn) => {
      btn.addEventListener("click", () => {
        tripModalIdx = Number(btn.dataset.tripLegTab);
        renderTripModalBody();
      });
    });

  $("trip-modal-body").innerHTML = `<div class="muted">Loading full stop sequence…</div>`;
  const date = $("date-input").value || todayLocalISO();
  const qs = new URLSearchParams({
    trip_id: leg.trip_id,
    date,
    from_id: leg.from_id,
    to_id: leg.to_id,
  });
  try {
    const res = await fetch(`/api/trip?${qs.toString()}`);
    if (!res.ok) {
      $("trip-modal-body").innerHTML = `<div class="muted">Trajectory unavailable (${res.status}).</div>`;
      return;
    }
    const tr = await res.json();
    $("trip-modal-sub").textContent = `${tr.origin_name} → ${tr.terminus_name} (${tr.total_stops} stops)`;
    $("trip-modal-body").innerHTML = `<div class="trip-stop-list">${tr.stops
      .map((st) => {
        const dTxt = st.live_canceled
          ? `<span style="color:var(--bad)">Canceled</span>`
          : st.live_delay_min != null
          ? `<span style="color:${st.live_delay_min >= 10 ? "var(--bad)" : "var(--mid)"}">LIVE +${st.live_delay_min}m</span>`
          : `<span style="color:${st.expected_delay_min >= 10 ? "var(--bad)" : st.expected_delay_min >= 5 ? "var(--mid)" : "var(--muted)"}">avg +${st.expected_delay_min.toFixed(1)}m</span>`;
        const bnTag = st.is_bottleneck_hub ? ` <span class="muted">· bottleneck</span>` : "";
        return `<div class="trip-stop-row seg-${esc(st.segment)}">
          <span class="trip-stop-time">${fmtTime(st.dep_min)}</span>
          <span class="trip-stop-dot" aria-hidden="true"></span>
          <span>${esc(st.station_name)}${bnTag}</span>
          <span class="trip-stop-delay">${dTxt}</span>
        </div>`;
      })
      .join("")}</div>`;
  } catch (err) {
    $("trip-modal-body").innerHTML = `<div class="muted">Error loading trajectory: ${esc(String(err))}</div>`;
  }
}

async function injectDisruption(tripId, delayMin, canceled) {
  const date = $("date-input").value;
  await fetch("/api/rt/inject", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trip_id: tripId, delay_min: delayMin, canceled, date }),
  });
  await runSearch();
}

async function loadBottlenecks() {
  const res = await fetch("/api/bottlenecks?limit=50&min_events=2000");
  if (!res.ok) return;
  const rows = await res.json();
  $("bottlenecks-tbody").innerHTML = rows
    .map(
      (r) => `
    <tr>
      <th>${esc(r.name)}</th>
      <td><span class="pill ${Math.round(r.avg_added_delay * 100) >= 25 ? "pill-bad" : "pill-mid"}">+${r.avg_added_delay.toFixed(2)}m</span></td>
      <td>${r.avg_delay.toFixed(2)}m</td>
      <td>${pct1(r.p_gt5)}</td>
      <td>${pct1(r.p_gt15)}</td>
      <td>${pct1(r.cancel_rate)}</td>
      <td>${r.rho.toFixed(2)}</td>
      <td>${r.n_events.toLocaleString()}</td>
    </tr>`
    )
    .join("");
}

function init() {
  setupAutocomplete($("from-input"), $("from-list"));
  setupAutocomplete($("to-input"), $("to-list"));
  syncSlidersUI();

  $("date-input").addEventListener("change", () => {
    $("date-input").dataset.userChanged = "1";
    selectedId = null;
    selectedCaseId = "A";
    runSearch();
  });

  $("mode-select").addEventListener("change", () => {
    selectedId = null;
    selectedCaseId = "A";
    runSearch();
  });

  $("transfers-select").addEventListener("change", () => {
    selectedId = null;
    selectedCaseId = "A";
    runSearch();
  });

  $("deadline-input").addEventListener("change", () => {
    syncSlidersUI();
    selectedId = null;
    selectedCaseId = "A";
    runSearch();
  });

  $("clear-deadline-btn").addEventListener("click", () => {
    $("deadline-input").value = "";
    syncSlidersUI();
    selectedId = null;
    selectedCaseId = "A";
    runSearch();
  });

  $("theta-slider").addEventListener("input", () => {
    syncSlidersUI();
    scheduleSliderSearch();
  });

  $("miss-slider").addEventListener("input", () => {
    syncSlidersUI();
    scheduleSliderSearch();
  });

  document.querySelectorAll(".style-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("theta-slider").value = chip.dataset.theta;
      $("miss-slider").value = chip.dataset.miss;
      syncSlidersUI();
      selectedId = null;
      selectedCaseId = "A";
      runSearch();
    });
  });

  $("filter-all-btn").addEventListener("click", () => {
    paretoOnlyFilter = false;
    if (lastRouteData) { renderChart(lastRouteData); renderUnifiedView(lastRouteData); }
  });

  $("filter-pareto-btn").addEventListener("click", () => {
    paretoOnlyFilter = true;
    if (lastRouteData) { renderChart(lastRouteData); renderUnifiedView(lastRouteData); }
  });

  $("sort-mode-btn").addEventListener("click", () => {
    sortMode = sortMode === "best" ? "time" : "best";
    if (lastRouteData) renderUnifiedView(lastRouteData);
  });

  document.querySelectorAll("[data-win-start]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = btn.dataset.winStart;
      selectedCaseId = "A";
      showRareCascades = false;
      if (v === "now") {
        startMode = "now";
        winStartMin = null;
        runSearch();
        return;
      }
      if (v === "all") {
        startMode = "all";
        winStartMin = null;
        winSpanMin = 999;
        if (loadedMinDepMin == null || loadedMinDepMin > 300) {
          runSearch();
        } else if (lastRouteData) {
          renderChart(lastRouteData);
          renderUnifiedView(lastRouteData);
        }
        return;
      }
      startMode = "custom";
      winStartMin = Number(v);
      if (winSpanMin >= 999) winSpanMin = 120;
      if (loadedMinDepMin == null || loadedMinDepMin > winStartMin) {
        runSearch();
      } else if (lastRouteData) {
        renderChart(lastRouteData);
        renderUnifiedView(lastRouteData);
      }
    });
  });

  $("win-start-input").addEventListener("change", (e) => {
    selectedCaseId = "A";
    showRareCascades = false;
    if (!e.target.value) {
      startMode = "all";
      winStartMin = null;
      winSpanMin = 999;
      if (loadedMinDepMin == null || loadedMinDepMin > 300) {
        runSearch();
      } else if (lastRouteData) {
        renderChart(lastRouteData);
        renderUnifiedView(lastRouteData);
      }
      return;
    }
    const [hh, mm] = e.target.value.split(":").map(Number);
    startMode = "custom";
    winStartMin = hh * 60 + mm;
    if (winSpanMin >= 999) winSpanMin = 120;
    if (loadedMinDepMin == null || loadedMinDepMin > winStartMin) {
      runSearch();
    } else if (lastRouteData) {
      renderChart(lastRouteData);
      renderUnifiedView(lastRouteData);
    }
  });

  document.querySelectorAll("[data-win-span]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const span = Number(btn.dataset.winSpan);
      if (span >= 999) {
        winSpanMin = 999;
        if (startMode === "custom") {
          startMode = "all";
          winStartMin = null;
        }
      } else {
        winSpanMin = span;
        if (startMode === "all") {
          startMode = "custom";
          winStartMin = 450;
        }
      }
      selectedCaseId = "A";
      showRareCascades = false;
      if (lastRouteData) { renderChart(lastRouteData); renderUnifiedView(lastRouteData); }
    });
  });

  $("window-ribbon").addEventListener("click", (e) => {
    const j = e.target.closest("[data-ribbon-jump]");
    if (!j) return;
    startMode = "custom";
    winStartMin = Number(j.dataset.ribbonJump);
    if (winSpanMin >= 999) winSpanMin = 120;
    selectedCaseId = "A";
    showRareCascades = false;
    if (lastRouteData) { renderChart(lastRouteData); renderUnifiedView(lastRouteData); }
  });

  document.querySelectorAll("[data-walk-offset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      walkOffsetMin = Number(btn.dataset.walkOffset);
      if (lastRouteData) renderWindowControlsUI(lastRouteData.itineraries || []);
      runSearch();
    });
  });

  const shadowBtn = $("shadow-toggle-btn");
  if (shadowBtn) {
    shadowBtn.addEventListener("click", () => {
      showDelayShadows = !showDelayShadows;
      if (lastRouteData) renderUnifiedView(lastRouteData);
    });
  }

  const whBtn = $("chart-whiskers-btn");
  if (whBtn) {
    whBtn.addEventListener("click", () => {
      showAllChartWhiskers = !showAllChartWhiskers;
      if (lastRouteData) {
        renderWindowControlsUI(lastRouteData.itineraries || []);
        renderChart(lastRouteData);
      }
    });
  }

  $("swap-btn").addEventListener("click", () => {
    const a = $("from-input").value;
    $("from-input").value = $("to-input").value;
    $("to-input").value = a;
    selectedId = null;
    detailModalOpen = false;
    runSearch();
  });

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("from-input").value = chip.dataset.from;
      $("to-input").value = chip.dataset.to;
      selectedId = null;
      detailModalOpen = false;
      runSearch();
    });
  });

  $("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    selectedId = null;
    detailModalOpen = false;
    runSearch();
  });

  $("refresh-rt-btn").addEventListener("click", async () => {
    $("refresh-rt-btn").disabled = true;
    try {
      const res = await fetch("/api/rt/refresh", { method: "POST" });
      if (res.ok) {
        updateLiveBadge(await res.json());
        await runSearch();
      }
    } finally {
      $("refresh-rt-btn").disabled = false;
    }
  });

  $("clear-sim-btn").addEventListener("click", async () => {
    await fetch("/api/rt/inject", { method: "DELETE" });
    await runSearch();
  });

  $("tab-router").addEventListener("click", () => {
    $("tab-router").classList.add("active");
    $("tab-bottlenecks").classList.remove("active");
    $("tab-router").setAttribute("aria-selected", "true");
    $("tab-bottlenecks").setAttribute("aria-selected", "false");
    $("view-router").hidden = false;
    $("view-bottlenecks").hidden = true;
  });

  $("tab-bottlenecks").addEventListener("click", () => {
    $("tab-bottlenecks").classList.add("active");
    $("tab-router").classList.remove("active");
    $("tab-bottlenecks").setAttribute("aria-selected", "true");
    $("tab-router").setAttribute("aria-selected", "false");
    $("view-bottlenecks").hidden = false;
    $("view-router").hidden = true;
    loadBottlenecks();
  });

  mobileMql.addEventListener("change", () => {
    if (lastRouteData) renderAll();
  });

  const detailDlg = $("detail-modal");
  const detailBack = $("detail-modal-back");
  const detailClose = $("detail-modal-close");
  if (detailDlg) {
    if (detailBack) detailBack.addEventListener("click", () => detailDlg.close());
    if (detailClose) detailClose.addEventListener("click", () => detailDlg.close());
    detailDlg.addEventListener("click", (e) => {
      if (e.target === detailDlg) detailDlg.close();
    });
    detailDlg.addEventListener("close", () => {
      detailModalOpen = false;
    });
  }

  const tripClose = $("trip-modal-close");
  const tripDlg = $("trip-modal");
  if (tripClose && tripDlg) {
    tripClose.addEventListener("click", () => tripDlg.close());
    tripDlg.addEventListener("click", (e) => {
      if (e.target === tripDlg) tripDlg.close();
    });
  }

  fetchHealth().then(() => runSearch());
}

init();
