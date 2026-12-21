/* Self-Evolving Trader · A股工作台前端
   基于 Lightweight Charts 4.2.3，支持红涨绿跌切换、真实¥/100脱敏双视角、
   60m主图+Canvas区间带/未来遮罩/事件竖线、1d日线零未来截断、5栏研究侧边栏。 */
(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const LW = window.LightweightCharts;

  /* ---------------- 常量与工具 ---------------- */
  const ACT_LABEL = {
    hold: "观望/不动",
    wait: "观望",
    skip: "跳过",
    place_limit: "挂限价多",
    place_stop: "挂突破多",
    buy: "买入",
    cancel: "撤单",
    modify: "调整止盈",
    close: "平仓",
    sell: "卖出",
    filled: "成交",
    tp1_partial: "TP1半仓",
    auto_exit: "自动出场",
    init_zone: "给出区间",
    rezone: "重置区间",
    locked: "T+1锁仓",
    limit_up: "涨停",
    limit_down: "跌停",
  };
  const CYCLE_COLOR = {
    "极速上涨": "#ff4d6d",
    "极速下跌": "#16c784",
    "上涨通道": "#fb7185",
    "下跌通道": "#34d399",
    "震荡区间": "#a78bfa",
  };
  const EV_COLOR = {
    order: "#a78bfa",
    place_limit: "#a78bfa",
    place_stop: "#a78bfa",
    cancel: "#cbd5e1",
    filled: "#38bdf8",
    fill: "#38bdf8",
    tp1_partial: "#4ade80",
    auto_exit: "#fbbf24",
    close: "#fbbf24",
    exit: "#fbbf24",
    limit_down: "#16c784",
    limit_up: "#ff4d6d",
    init_zone: "#5eead4",
    rezone: "#5eead4",
  };

  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
  }[c]));
  const isNum = v => v !== null && v !== undefined && !isNaN(Number(v)) && isFinite(Number(v));
  const isFiniteInt = v => v !== null && v !== undefined && v !== ""
    && isNum(v) && Number.isInteger(Number(v));
  const fx = (v, d = 2) => isNum(v) ? Number(v).toFixed(d) : "—";
  const fxs = (v, d = 2) => {
    if (!isNum(v)) return "—";
    const n = Number(v);
    return (n > 0 ? "+" : "") + n.toFixed(d);
  };
  const pct = (v, d = 2) => {
    if (!isNum(v)) return "—";
    const val = Number(v);
    return (val > 0 ? "+" : "") + val.toFixed(d) + "%";
  };
  const fmtDate = d => {
    const s = String(d ?? "").trim();
    if (/^\d{8}$/.test(s)) return `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`;
    if (/^\d{10}$/.test(s)) return fmtDay(Number(s));
    return s || "—";
  };
  const pad2 = n => String(n).padStart(2, "0");
  const fmtTs = (t, withYear = false) => {
    if (!isNum(t)) return "—";
    const d = new Date(Number(t) * 1000);
    const md = `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
    const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
    return withYear ? `${d.getFullYear()}-${md} ${hm}` : `${md} ${hm}`;
  };
  const fmtDay = t => {
    if (!isNum(t)) return "—";
    const d = new Date(Number(t) * 1000);
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
  };
  const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  /* ---------------- 全局状态 ---------------- */
  const state = {
    split: "all",
    colorScheme: localStorage.getItem("ashare_color_scheme") === "intl" ? "intl" : "cn",
    priceMode: localStorage.getItem("ashare_price_mode") === "norm" ? "norm" : "real",
    subMode: localStorage.getItem("ashare_sub_mode") === "vol" ? "vol" : "1d",
    // P2-1：60m 图"逐步因果"(严格截断) vs "全路径复盘"(未来遮罩)
    chartMode: localStorage.getItem("ashare_chart_mode") === "full" ? "full" : "causal",
    activeTab: "selection",
    auditSubTab: "trading",
    episodes: [],
    episode: null,
    stepIdx: 0,
    playing: false,
    playTimer: null,
    overview: null,
    cards: {
      trading: { group: "", page: 1, data: null },
      selection: { group: "", page: 1, data: null },
    },
    jobTimer: null,
    latestJobEpisode: null,
    rawBarsAreNorm: false,
  };

  // P2-2：单调递增的异步序号，防止旧请求覆盖新的选择。
  let loadEpSeq = 0;
  let loadListSeq = 0;

  /* ---------------- Toast ---------------- */
  let toastTimer = null;
  function showToast(msg, ms = 2600) {
    const el = $("toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, ms);
  }

  /* ---------------- 配色方案 ---------------- */
  function palette() {
    return {
      up: cssVar("--up") || (state.colorScheme === "cn" ? "#ff4d6d" : "#16c784"),
      down: cssVar("--down") || (state.colorScheme === "cn" ? "#16c784" : "#ff4d6d"),
      ema: cssVar("--ema") || "#f5c451",
      entry: cssVar("--entry") || "#38bdf8",
      tp: cssVar("--tp") || "#4ade80",
      res: state.colorScheme === "cn" ? "#ff4d6d" : "#ff4d6d",
      sup: state.colorScheme === "cn" ? "#16c784" : "#16c784",
      sl: state.colorScheme === "cn" ? "#16c784" : "#ff4d6d",
      accent: cssVar("--accent") || "#5eead4",
    };
  }

  function applyColorScheme() {
    document.documentElement.setAttribute("data-color-scheme", state.colorScheme);
    $("colorToggleLabel").textContent = state.colorScheme === "cn" ? "红涨绿跌" : "绿涨红跌";
    const p = palette();
    const opts = {
      upColor: p.up, downColor: p.down,
      borderUpColor: p.up, borderDownColor: p.down,
      wickUpColor: p.up, wickDownColor: p.down,
    };
    if (mainCandle) mainCandle.applyOptions(opts);
    if (subCandle) subCandle.applyOptions(opts);
    renderAll();
  }

  function isLimitUpBar(b, step) {
    if (typeof step?.limit_up === "boolean") return step.limit_up;
    if (typeof b?.limit_up === "boolean") return b.limit_up;
    if (isNum(b?.limit_up) && Number(b.limit_up) > 0 && isNum(b?.c)) {
      return Number(b.c) >= Number(b.limit_up) - 0.005;
    }
    return false;
  }

  function isLimitDownBar(b, step) {
    if (step?.extra?.limit_down_locked === true) return true;
    if (typeof step?.limit_down === "boolean") return step.limit_down;
    if (typeof b?.limit_down === "boolean") return b.limit_down;
    if (isNum(b?.limit_down) && Number(b.limit_down) > 0 && isNum(b?.c)) {
      return Number(b.c) <= Number(b.limit_down) + 0.005;
    }
    return false;
  }

  function epChart(ep) {
    return ep?.meta?.chart || ep?.chart || {};
  }

  /* ---------------- 价格缩放 (真实¥ vs 100基准) ---------------- */
  function detectRawNorm(ep) {
    const meta = ep?.meta || {};
    const ch = epChart(ep);
    const anchor = Number(meta.anchor_close || 0);
    const bars = ch.bars_60m || [];
    if (!anchor || !bars.length) return false;
    const sample = Number(bars[Math.min(bars.length - 1, Number(ch.start_index || 0))].c || bars[0].c);
    if (!isNum(sample) || sample <= 0) return false;
    // 若真实anchor与100相差明显，智能判断当前JSON保存的是真实价还是100基准价
    if (Math.abs(anchor - 100) / Math.max(anchor, 100) > 0.15) {
      return Math.abs(sample - 100) < Math.abs(sample - anchor);
    }
    return false;
  }

  function scalePrice(val) {
    if (!isNum(val)) return null;
    const n = Number(val);
    const ep = state.episode;
    if (!ep) return n;
    const meta = ep.meta || {};
    const ps = Number(meta.price_scale) || (meta.anchor_close ? 100 / Number(meta.anchor_close) : 1);
    if (!ps || !isFinite(ps)) return n;
    const rawNorm = state.rawBarsAreNorm;
    if (state.priceMode === "norm") {
      return rawNorm ? n : n * ps;
    } else {
      return rawNorm ? n / ps : n;
    }
  }

  function fmtPrice(val, digits = 2) {
    const p = scalePrice(val);
    if (p === null) return "—";
    return state.priceMode === "real" ? `¥${p.toFixed(digits)}` : p.toFixed(digits);
  }

  function fmtDelta(val, digits = 2) {
    const p = scalePrice(val);
    if (p === null) return "—";
    return p.toFixed(digits);
  }

  function updateScaleUI() {
    const isNorm = state.priceMode === "norm";
    $("scaleToggleLabel").textContent = isNorm ? "100基准 (AI)" : "真实¥";
    $("scaleToggle").classList.toggle("norm-active", isNorm);
    const badge = $("chartScaleBadge");
    badge.textContent = isNorm ? "100 AI脱敏基准" : "¥ 真实股价";
    badge.classList.toggle("norm", isNorm);
  }

  function syncViewModeUI() {
    document.querySelectorAll("#viewModeGroup .seg-btn").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.view === state.chartMode);
    });
  }

  /* ---------------- 图表初始化 ---------------- */
  function makeChart(el, extraOpts = {}) {
    return LW.createChart(el, Object.assign({
      autoSize: true,
      layout: {
        background: { type: "solid", color: "transparent" },
        textColor: "#8ea0b5",
        fontFamily: "JetBrains Mono, Consolas, monospace",
        fontSize: 11,
        attributionLogo: false,
      },
      grid: {
        vertLines: { color: "rgba(120,190,235,0.05)" },
        horzLines: { color: "rgba(120,190,235,0.06)" },
      },
      rightPriceScale: {
        borderColor: "rgba(120,190,235,0.14)",
        scaleMargins: { top: 0.1, bottom: 0.1 },
      },
      timeScale: {
        borderColor: "rgba(120,190,235,0.14)",
        rightOffset: 10,
        barSpacing: 8,
        timeVisible: true,
        secondsVisible: false,
      },
      crosshair: {
        mode: LW.CrosshairMode.Normal,
        vertLine: { color: "rgba(94,234,212,0.35)", labelBackgroundColor: "#0f766e" },
        horzLine: { color: "rgba(94,234,212,0.35)", labelBackgroundColor: "#0f766e" },
      },
    }, extraOpts));
  }

  const p0 = palette();
  const cOpts = {
    upColor: p0.up, downColor: p0.down,
    borderUpColor: p0.up, borderDownColor: p0.down,
    wickUpColor: p0.up, wickDownColor: p0.down,
  };

  const mainChart = makeChart($("mainChart"), {
    timeScale: {
      borderColor: "rgba(120,190,235,0.14)",
      rightOffset: 10,
      barSpacing: 9,
      timeVisible: true,
      secondsVisible: false,
      tickMarkFormatter: t => fmtTs(t, false),
    },
    localization: {
      timeFormatter: t => fmtTs(t, true),
      priceFormatter: p => state.priceMode === "real" ? `¥${p.toFixed(2)}` : p.toFixed(2),
    },
  });
  const mainCandle = mainChart.addCandlestickSeries(cOpts);
  const mainEma = mainChart.addLineSeries({
    color: p0.ema, lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
  });

  const subChart = makeChart($("subChart"), {
    rightPriceScale: { borderColor: "rgba(120,190,235,0.14)", scaleMargins: { top: 0.12, bottom: 0.08 } },
    timeScale: {
      borderColor: "rgba(120,190,235,0.14)",
      rightOffset: 8,
      barSpacing: 8,
      timeVisible: true,
      secondsVisible: false,
      tickMarkFormatter: t => state.subMode === "1d" ? fmtDay(t).slice(5) : fmtTs(t, false),
    },
    localization: {
      timeFormatter: t => state.subMode === "1d" ? fmtDay(t) : fmtTs(t, true),
      priceFormatter: p => state.subMode === "vol" ? (p >= 1e4 ? `${(p / 1e4).toFixed(1)}万` : String(Math.round(p))) : p.toFixed(2),
    },
  });
  const subCandle = subChart.addCandlestickSeries(cOpts);
  const subEma = subChart.addLineSeries({
    color: p0.ema, lineWidth: 1.6, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
  });
  const subVol = subChart.addHistogramSeries({
    priceFormat: { type: "volume" }, priceLineVisible: false, lastValueVisible: false,
  });

  let activePriceLines = [];
  function clearPriceLines() {
    for (const line of activePriceLines) {
      try { mainCandle.removePriceLine(line); } catch (_) {}
    }
    activePriceLines = [];
  }

  let syncingRange = false;
  mainChart.timeScale().subscribeVisibleLogicalRangeChange(r => {
    if (state.subMode === "vol" && r && !syncingRange) {
      syncingRange = true;
      try { subChart.timeScale().setVisibleLogicalRange(r); } catch (_) {}
      syncingRange = false;
    }
    requestAnimationFrame(drawOverlays);
  });
  subChart.timeScale().subscribeVisibleLogicalRangeChange(() => {
    requestAnimationFrame(drawOverlays);
  });
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => requestAnimationFrame(drawOverlays));
    ro.observe($("mainChart"));
    ro.observe($("subChart"));
  }
  window.addEventListener("resize", () => requestAnimationFrame(drawOverlays));

  /* ---------------- 步骤与时间映射辅助 ---------------- */
  function getBars60m() {
    return epChart(state.episode).bars_60m || [];
  }
  function getBars1d() {
    return epChart(state.episode).bars_1d || [];
  }
  function getSteps() {
    return state.episode?.steps || [];
  }
  function getCurrentStep() {
    const steps = getSteps();
    if (!steps.length) return null;
    return steps[Math.max(0, Math.min(state.stepIdx, steps.length - 1))];
  }

  /* ---------------- 真实回放结构契约 (P1-14) ----------------
     引擎把动作后的执行状态、反事实、行情反馈与 Prompt 轨迹都写在 steps[].extra 里，
     前端统一通过这些 helper 读取，避免再猜同义顶层字段。 */
  function stepExtra(s) {
    return s?.extra || {};
  }

  // T+1 锁仓：优先显式布尔 → 次选步骤顶层布尔 → 最后用 entry_trade_date 直接推算。
  function stepT1Locked(s, bar) {
    const extra = stepExtra(s);
    if (typeof extra.t1_locked === "boolean") return extra.t1_locked;
    if (typeof s?.t1_locked === "boolean") return s.t1_locked;
    const entryTradeDate = s?.position?.entry_trade_date;
    const barTradeDate = bar?.trade_date;
    if (isFiniteInt(entryTradeDate) && isFiniteInt(barTradeDate)) {
      return Number(barTradeDate) <= Number(entryTradeDate);
    }
    return false;
  }

  function stepCounterfactual(s) {
    return stepExtra(s).counterfactual || s?.counterfactual || null;
  }

  function stepReaction(s) {
    return stepExtra(s).reaction || s?.next_reaction || s?.reaction || null;
  }

  function stepTrace(s) {
    return stepExtra(s).trace || s?.trace || null;
  }

  function isFullPathMode() {
    return state.chartMode === "full";
  }

  // P1-14 因果闭环：只有"全路径"或已走到末步，才允许展示事后结局/反事实/路径标签。
  function isAtFinalStep() {
    const steps = getSteps();
    return steps.length > 0 && state.stepIdx >= steps.length - 1;
  }

  function revealPostHoc() {
    return isFullPathMode() || isAtFinalStep();
  }

  // 与后端 _trim_trace(max_sys=4000) 对齐：>=3990 或结尾 "..." 视为已截断预览。
  function isTruncatedTrace(text) {
    if (typeof text !== "string") return false;
    return text.length >= 3990 || /\.\.\.\s*$/.test(text);
  }

  function stepBarIndex(step) {
    const bars = getBars60m();
    if (!bars.length) return 0;
    const ch = epChart(state.episode);
    if (!step) return Math.min(bars.length - 1, Number(ch.start_index || 0));
    const idxCandidates = [step.bar_index, step.i, step.index];
    for (const c of idxCandidates) {
      if (isNum(c)) {
        const hit = bars.findIndex(b => Number(b.i) === Number(c));
        if (hit >= 0) return hit;
        if (Number(c) >= 0 && Number(c) < bars.length) return Number(c);
      }
    }
    if (isNum(step.t)) {
      const hit = bars.findIndex(b => Number(b.t) === Number(step.t));
      if (hit >= 0) return hit;
    }
    const startIdx = Number(ch.start_index ?? state.episode?.start_index ?? 0);
    if (isNum(step.step)) {
      return Math.max(0, Math.min(bars.length - 1, startIdx + Number(step.step)));
    }
    return Math.max(0, Math.min(bars.length - 1, startIdx + state.stepIdx));
  }

  function barTimeAt(bars, idx) {
    if (!bars.length) return null;
    const b = bars[Math.max(0, Math.min(idx, bars.length - 1))];
    return Number(b.t ?? b.time ?? 0);
  }

  function stepAction(step) {
    if (!step) return "";
    if (typeof step.action === "string" && step.action) return step.action;
    if (step.decision && typeof step.decision.action === "string") return step.decision.action;
    if (step.event && typeof step.event === "string") return step.event;
    if (Array.isArray(step.events) && step.events.length) {
      const ev = step.events[0];
      return typeof ev === "string" ? ev : (ev.type || ev.action || "");
    }
    return "";
  }

  function stepZoneState(upToIdx) {
    const ep = state.episode;
    let upper = isNum(ep?.upper) ? Number(ep.upper) : null;
    let lower = isNum(ep?.lower) ? Number(ep.lower) : null;
    let atr = isNum(ep?.atr) ? Number(ep.atr) : null;
    let cycle = ep?.cycle || "";
    const steps = getSteps();
    for (let k = 0; k <= Math.min(upToIdx, steps.length - 1); k++) {
      const s = steps[k];
      if (!s) continue;
      if (isNum(s.upper)) upper = Number(s.upper);
      if (isNum(s.lower)) lower = Number(s.lower);
      if (isNum(s.atr)) atr = Number(s.atr);
      if (s.cycle) cycle = s.cycle;
      if (s.zone && typeof s.zone === "object") {
        if (isNum(s.zone.upper)) upper = Number(s.zone.upper);
        if (isNum(s.zone.lower)) lower = Number(s.zone.lower);
      }
    }
    return { upper, lower, atr, cycle };
  }

  function stepPositionState(step, allowPostHocLabelEntry = false) {
    const pos = step?.position || step?.pos || {};
    const order = step?.pending || step?.pending_order || step?.order || {};
    const labels = state.episode?.meta?.labels || {};
    const labelEntry = allowPostHocLabelEntry && isNum(labels.entry) ? Number(labels.entry) : null;
    const entry = isNum(pos.entry) ? Number(pos.entry)
      : (isNum(step?.entry) ? Number(step.entry)
      : (isNum(order.entry) ? Number(order.entry)
      : (isNum(order.price) ? Number(order.price) : labelEntry)));
    const sl = isNum(pos.sl) ? Number(pos.sl)
      : (isNum(step?.sl) ? Number(step.sl)
      : (isNum(order.sl) ? Number(order.sl) : null));
    const tp1 = isNum(pos.tp1) ? Number(pos.tp1)
      : (isNum(step?.tp1) ? Number(step.tp1)
      : (isNum(order.tp1) ? Number(order.tp1) : null));
    const tp2 = isNum(pos.tp2) ? Number(pos.tp2)
      : (isNum(step?.tp2) ? Number(step.tp2)
      : (isNum(order.tp2) ? Number(order.tp2) : null));
    return { pos, order, entry, sl, tp1, tp2 };
  }

  function extractEvents(step) {
    const list = [];
    if (!step) return list;
    const act = stepAction(step);
    if (act && act !== "hold" && act !== "wait") list.push(act);
    if (Array.isArray(step.events)) {
      for (const ev of step.events) {
        const name = typeof ev === "string" ? ev : (ev?.type || ev?.event || "");
        if (name && !list.includes(name)) list.push(name);
      }
    }
    return list;
  }

  /* ---------------- 渲染主图 & 副图 ---------------- */
  function renderCharts() {
    const ep = state.episode;
    const empty = $("emptyState");
    if (!ep) {
      empty.hidden = false;
      mainCandle.setData([]);
      mainEma.setData([]);
      mainCandle.setMarkers([]);
      subCandle.setData([]);
      subEma.setData([]);
      subVol.setData([]);
      clearPriceLines();
      $("chartStockLabel").textContent = "未选择回放局";
      $("chartStepMeta").textContent = "—";
      drawOverlays();
      return;
    }
    empty.hidden = true;

    const bars60 = getBars60m();
    const bars1d = getBars1d();
    const curStep = getCurrentStep();
    const curBarIdx = stepBarIndex(curStep);
    const curBar = bars60[curBarIdx] || bars60[bars60.length - 1];
    const curCloseT = Number(curBar?.close_t ?? curBar?.t ?? Infinity);
    // P2-1：逐步因果模式下先截断，再交给 Lightweight Charts。
    // 未来棒一旦进入 setData，就会污染 y 轴缩放、十字光标与肉眼观察。
    const fullPath = isFullPathMode();
    const visibleCount = fullPath ? bars60.length : Math.max(0, Math.min(curBarIdx + 1, bars60.length));
    const barsView = bars60.slice(0, visibleCount);
    const meta = ep.meta || {};
    const p = palette();

    $("chartStockLabel").textContent = [
      meta.alias || "",
      meta.code ? `${meta.code} ${meta.name || ""}`.trim() : "",
      meta.sector || "",
    ].filter(Boolean).join(" · ") || ep.episode_id;

    // 60m 主图数据：全路径=全部K线+Canvas未来遮罩；逐步因果=严格 i <= curBarIdx
    const candleData = barsView.map(b => ({
      time: Number(b.t),
      open: scalePrice(b.o),
      high: scalePrice(b.h),
      low: scalePrice(b.l),
      close: scalePrice(b.c),
    })).filter(b => isNum(b.time) && isNum(b.close));

    const emaData = barsView
      .filter(b => isNum(b.t) && isNum(b.ema20))
      .map(b => ({ time: Number(b.t), value: scalePrice(b.ema20) }));

    mainCandle.setData(candleData);
    mainEma.setData(emaData);
    mainChart.applyOptions({
      localization: {
        timeFormatter: t => fmtTs(t, true),
        priceFormatter: pr => state.priceMode === "real" ? `¥${pr.toFixed(2)}` : pr.toFixed(2),
      },
    });

    // Markers：涨跌停 + 关键步骤动作
    const markers = [];
    for (let i = 0; i < barsView.length; i++) {
      const b = barsView[i];
      if (!isNum(b.t)) continue;
      if (isLimitUpBar(b)) {
        markers.push({ time: Number(b.t), position: "aboveBar", color: p.up, shape: "circle", text: "涨停" });
      } else if (isLimitDownBar(b)) {
        markers.push({ time: Number(b.t), position: "belowBar", color: p.down, shape: "circle", text: "跌停" });
      }
    }
    const steps = getSteps();
    for (let k = 0; k < steps.length; k++) {
      const s = steps[k];
      const bi = stepBarIndex(s);
      // P1-14：逐步因果模式下，同一根 K 线上的后续步骤（如 filled 之后的 auto_exit）
      // 也必须等用户步进到它才出现，否则等于提前泄露未来事件。
      if (!fullPath && (k > state.stepIdx || bi > curBarIdx)) continue;
      const t = barTimeAt(bars60, bi);
      if (!t) continue;
      const evs = extractEvents(s);
      for (const ev of evs) {
        const key = String(ev).toLowerCase();
        if (["place_limit", "place_stop", "buy", "filled", "tp1_partial", "auto_exit", "close", "cancel"].includes(key)) {
          const isBuy = ["place_limit", "place_stop", "buy", "filled"].includes(key);
          markers.push({
            time: t,
            position: isBuy ? "belowBar" : "aboveBar",
            color: EV_COLOR[key] || p.accent,
            shape: isBuy ? "arrowUp" : "arrowDown",
            text: ACT_LABEL[key] || ev,
          });
          break;
        }
      }
    }
    markers.sort((a, b) => a.time - b.time);
    mainCandle.setMarkers(markers);

    // 价位虚线：Entry / SL / TP1 / TP2
    clearPriceLines();
    const posState = stepPositionState(curStep, fullPath);
    const addLine = (rawPrice, title, color, style = LW.LineStyle.Dashed) => {
      const pr = scalePrice(rawPrice);
      if (!isNum(pr)) return;
      activePriceLines.push(mainCandle.createPriceLine({
        price: pr, color, lineWidth: 1.5, lineStyle: style,
        axisLabelVisible: true, title,
      }));
    };
    if (isNum(posState.entry)) addLine(posState.entry, "入场", p.entry, LW.LineStyle.Solid);
    if (isNum(posState.sl)) addLine(posState.sl, "止损 SL", p.sl, LW.LineStyle.Dashed);
    if (isNum(posState.tp1)) addLine(posState.tp1, "TP1", p.tp, LW.LineStyle.Dashed);
    if (isNum(posState.tp2)) addLine(posState.tp2, "TP2", "#22c55e", LW.LineStyle.Dotted);

    // 副图：1d 日线大周期（严格过滤 close_t <= 当前60m close_t） vs 60m成交量
    const isDaily = state.subMode === "1d";
    $("subChartTag").textContent = isDaily ? "1d" : "VOL";
    $("subChartTitle").textContent = isDaily ? "日线大周期（零未来截断）" : "60m 成交量";
    subCandle.applyOptions({ visible: isDaily });
    subEma.applyOptions({ visible: isDaily });
    subVol.applyOptions({ visible: !isDaily });

    if (isDaily) {
      const safe1d = bars1d.filter(b => {
        const ct = Number(b.close_t ?? b.t ?? Infinity);
        return isNum(b.t) && ct <= curCloseT;
      });
      $("subSafeChip").textContent = `已收盘 ${safe1d.length} / ${bars1d.length} 根 · 零未来函数`;
      subVol.setData([]);
      subCandle.setData(safe1d.map(b => ({
        time: Number(b.t),
        open: scalePrice(b.o),
        high: scalePrice(b.h),
        low: scalePrice(b.l),
        close: scalePrice(b.c),
      })));
      subEma.setData(safe1d.filter(b => isNum(b.ema20)).map(b => ({
        time: Number(b.t),
        value: scalePrice(b.ema20),
      })));
      subChart.timeScale().fitContent();
    } else {
      $("subSafeChip").textContent = `当前步 #${curBarIdx + 1} / ${bars60.length}`;
      subCandle.setData([]);
      subEma.setData([]);
      subVol.setData(barsView.filter(b => isNum(b.t)).map((b, idx) => {
        const up = Number(b.c) >= Number(b.o);
        const dim = idx > curBarIdx ? 0.2 : 0.65;
        const rgb = (up ? p.up : p.down);
        return {
          time: Number(b.t),
          value: Number(b.vol ?? b.volume ?? 0),
          color: hexAlpha(rgb, dim),
        };
      }));
      const r = mainChart.timeScale().getVisibleLogicalRange();
      if (r) {
        syncingRange = true;
        try { subChart.timeScale().setVisibleLogicalRange(r); } catch (_) {}
        syncingRange = false;
      }
    }

    $("chartStepMeta").textContent = curBar
      ? `K线 ${curBarIdx + 1}/${bars60.length} · ${curBar.rel_label || ""} · ${fmtDate(curBar.trade_date)} · ${fullPath ? "全路径" : "逐步因果"}`
      : "—";

    requestAnimationFrame(drawOverlays);
  }

  function hexAlpha(hex, alpha) {
    if (!hex || !hex.startsWith("#") || hex.length < 7) return hex;
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  /* ---------------- Canvas 覆盖层：区间带 + 事件竖线 + 未来遮罩 ---------------- */
  function drawOverlays() {
    const canvas = $("overlayCanvas");
    const box = $("mainChart");
    if (!canvas || !box) return;
    const rect = box.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const ep = state.episode;
    if (!ep) return;
    const bars60 = getBars60m();
    if (!bars60.length) return;
    const p = palette();
    const curStep = getCurrentStep();
    const curBarIdx = stepBarIndex(curStep);
    const zone = stepZoneState(state.stepIdx);
    const atr = zone.atr || Math.abs((zone.upper || 0) - (zone.lower || 0)) * 0.1 || 0;
    const halfBand = atr * 0.35;

    // 1. 支撑/阻力带
    const drawBand = (centerRaw, color, label) => {
      if (!isNum(centerRaw)) return;
      const topPrice = scalePrice(centerRaw + halfBand);
      const botPrice = scalePrice(centerRaw - halfBand);
      const midPrice = scalePrice(centerRaw);
      const y1 = mainCandle.priceToCoordinate(topPrice);
      const y2 = mainCandle.priceToCoordinate(botPrice);
      const ym = mainCandle.priceToCoordinate(midPrice);
      if (ym === null) return;
      const top = y1 !== null && y2 !== null ? Math.min(y1, y2) : ym - 6;
      const h = y1 !== null && y2 !== null ? Math.max(4, Math.abs(y2 - y1)) : 12;
      ctx.fillStyle = hexAlpha(color, 0.11);
      ctx.fillRect(0, top, rect.width - 56, h);
      ctx.strokeStyle = hexAlpha(color, 0.52);
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, ym);
      ctx.lineTo(rect.width - 56, ym);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = hexAlpha(color, 0.9);
      ctx.font = "600 10px JetBrains Mono, monospace";
      ctx.fillText(`${label} ${fmtPrice(centerRaw)}`, 8, Math.max(12, ym - 4));
    };
    drawBand(zone.upper, p.res, "阻力");
    drawBand(zone.lower, p.sup, "支撑");

    // 2. 未来K线暗化遮罩 + 当前决策分隔线
    const curT = barTimeAt(bars60, curBarIdx);
    const curX = curT !== null ? mainChart.timeScale().timeToCoordinate(curT) : null;
    if (isFullPathMode() && curX !== null && curBarIdx < bars60.length - 1) {
      const rightEdge = rect.width - 56;
      if (curX < rightEdge) {
        ctx.fillStyle = "rgba(3, 6, 12, 0.50)";
        ctx.fillRect(Math.max(0, curX + 4), 0, Math.max(0, rightEdge - (curX + 4)), rect.height - 26);
        ctx.strokeStyle = "rgba(94, 234, 212, 0.65)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(curX + 4, 0);
        ctx.lineTo(curX + 4, rect.height - 26);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#5eead4";
        ctx.font = "700 10px JetBrains Mono, monospace";
        ctx.fillText("决策点 ▶ 未来遮罩", Math.max(6, curX - 88), 14);
      }
    }

    // 3. 关键事件竖线
    const fullPath = isFullPathMode();
    const steps = getSteps();
    for (let k = 0; k < steps.length; k++) {
      const s = steps[k];
      const act = stepAction(s).toLowerCase();
      if (!["place_limit", "place_stop", "cancel", "filled", "tp1_partial", "auto_exit", "close"].includes(act)) continue;
      const bi = stepBarIndex(s);
      // P1-14：逐步因果模式下，同棒/未来事件竖线在用户走到该步之前绝不渲染。
      if (!fullPath && (k > state.stepIdx || bi > curBarIdx)) continue;
      const t = barTimeAt(bars60, bi);
      const x = t !== null ? mainChart.timeScale().timeToCoordinate(t) : null;
      if (x === null || x < 0 || x > rect.width - 56) continue;
      ctx.strokeStyle = hexAlpha(EV_COLOR[act] || "#5eead4", k <= state.stepIdx ? 0.5 : 0.22);
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, rect.height - 26);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  /* ---------------- 回放控制条 ---------------- */
  function renderPlayback() {
    const steps = getSteps();
    const bars = getBars60m();
    const slider = $("pbSlider");
    const maxIdx = Math.max(0, steps.length - 1);
    slider.max = String(maxIdx);
    slider.value = String(Math.min(state.stepIdx, maxIdx));
    slider.disabled = steps.length <= 1;

    $("pbStepBadge").textContent = steps.length ? `${state.stepIdx + 1} / ${steps.length}` : "0 / 0";
    const s = getCurrentStep();
    const bi = stepBarIndex(s);
    const bar = bars[bi];
    $("pbRelLabel").textContent = s?.rel_label || bar?.rel_label || "—";
    const realDate = fmtDate(s?.trade_date || bar?.trade_date);
    const slot = s?.slot ?? bar?.slot ?? "";
    $("pbRealLabel").textContent = realDate !== "—" ? `${realDate}${slot !== "" ? ` · #${slot}` : ""}` : "—";

    const playBtn = $("pbPlay");
    playBtn.classList.toggle("playing", state.playing);
    playBtn.innerHTML = state.playing ? "⏸ <span>暂停</span>" : "▶ <span>播放</span>";
    $("pbFirst").disabled = !steps.length || state.stepIdx <= 0;
    $("pbPrev").disabled = !steps.length || state.stepIdx <= 0;
    $("pbNext").disabled = !steps.length || state.stepIdx >= maxIdx;
    $("pbLast").disabled = !steps.length || state.stepIdx >= maxIdx;
  }

  function setStep(idx) {
    const steps = getSteps();
    if (!steps.length) return;
    state.stepIdx = Math.max(0, Math.min(idx, steps.length - 1));
    renderAll();
  }

  function togglePlay() {
    const steps = getSteps();
    if (!steps.length) return;
    state.playing = !state.playing;
    clearInterval(state.playTimer);
    if (state.playing) {
      if (state.stepIdx >= steps.length - 1) state.stepIdx = 0;
      const ms = Number($("pbSpeed").value || 800);
      state.playTimer = setInterval(() => {
        if (state.stepIdx < getSteps().length - 1) {
          state.stepIdx += 1;
          renderAll();
        } else {
          state.playing = false;
          clearInterval(state.playTimer);
          renderPlayback();
        }
      }, ms);
    }
    renderPlayback();
  }

  function stopPlay() {
    state.playing = false;
    clearInterval(state.playTimer);
    renderPlayback();
  }

  /* ---------------- 顶栏审计徽章 ---------------- */
  function renderAuditPill() {
    const pill = $("auditPill");
    const txt = $("auditPillText");
    const audit = state.episode?.meta?.audit;
    pill.classList.remove("pass", "fail", "neutral");
    if (!audit || typeof audit.passed !== "boolean") {
      pill.classList.add("neutral");
      txt.textContent = "待审计";
    } else if (audit.passed) {
      pill.classList.add("pass");
      txt.textContent = "零泄露 ✓";
    } else {
      pill.classList.add("fail");
      const n = Array.isArray(audit.violations) ? audit.violations.length : 0;
      txt.textContent = `发现风险 (${n})`;
    }
  }

  /* ---------------- Tab 1: 选股 ---------------- */
  function renderSelectionTab() {
    const box = $("tab-selection");
    const ep = state.episode;
    if (!ep) {
      box.innerHTML = `<div class="hint-empty">请先选择或运行一局回放以查看选股池与 AI 论证。</div>`;
      return;
    }
    const meta = ep.meta || {};
    const sel = meta.selection || {};
    const fwd = meta.forward_eval || {};
    const sum = sel.market_summary || {};
    const cands = Array.isArray(sel.candidates) ? sel.candidates : [];

    const sumEntries = Object.entries(sum).slice(0, 8);
    const sumHtml = sumEntries.length ? `
      <div class="kv-grid kv-grid-3">
        ${sumEntries.map(([k, v]) => {
          const valStr = typeof v === "number"
            ? (Math.abs(v) < 1 && k.toLowerCase().includes("ret") ? pct(v) : (Number.isInteger(v) ? String(v) : v.toFixed(2)))
            : esc(String(v));
          return `<div class="kv"><span class="kv-k">${esc(k)}</span><span class="kv-v">${valStr}</span></div>`;
        }).join("")}
      </div>
    ` : `<div style="color:var(--muted);font-size:11.5px;">暂无市场宽度摘要字段。</div>`;

    const candRows = cands.map(c => {
      const winner = c.selected || (sel.selected_code && c.code === sel.selected_code) || (sel.selected_alias && c.alias === sel.selected_alias);
      const r5 = Number(c.ret_5d);
      const r20 = Number(c.ret_20d);
      return `
        <tr class="${winner ? "winner" : ""}">
          <td>${winner ? "★ " : ""}${esc(c.alias || "")}</td>
          <td>${esc(c.code || "")}<span class="cand-name">${esc(c.name || "")}</span></td>
          <td>${esc(c.sector || "")}</td>
          <td class="${isNum(r5) ? (r5 >= 0 ? "txt-up" : "txt-down") : ""}">${pct(c.ret_5d, 1)}</td>
          <td class="${isNum(r20) ? (r20 >= 0 ? "txt-up" : "txt-down") : ""}">${pct(c.ret_20d, 1)}</td>
          <td>${fx(c.vol_ratio, 2)}</td>
          <td>${fxs(c.dist_ema20_atr, 2)}</td>
          <td><span class="badge">${esc(c.slice_tag || "—")}</span></td>
        </tr>
      `;
    }).join("");

    const fwdCls = v => isNum(v) ? (Number(v) >= 0 ? "up" : "down") : "";
    // P1-14：逐步因果模式下，未到末步不得泄漏事后 5/10/20 日收益验证。
    const showPostHoc = revealPostHoc();
    box.innerHTML = `
      <div class="card">
        <div class="card-title">
          <span>选股结论</span>
          <span class="badge purple">${esc(sel.market_regime || sel.regime || "未标注环境")}</span>
        </div>
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">选中标的</span><span class="kv-v">${esc(sel.selected_alias || meta.alias || "—")} · ${esc(sel.selected_name || meta.name || "—")}</span></div>
          <div class="kv"><span class="kv-k">代码 / 板块</span><span class="kv-v">${esc(sel.selected_code || meta.code || "—")} · ${esc(sel.selected_sector || meta.sector || "—")}</span></div>
          <div class="kv"><span class="kv-k">选股日 (As-of)</span><span class="kv-v">${fmtDate(sel.as_of_date || meta.as_of_date)}</span></div>
          <div class="kv"><span class="kv-k">基准锚点价</span><span class="kv-v">¥${fx(meta.anchor_close, 2)} → 100.00</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>市场环境快照</span><span class="mono" style="font-size:10px;">${esc(meta.split || "")}</span></div>
        ${sumHtml}
      </div>

      <div class="card">
        <div class="card-title"><span>AI 选股逻辑 (Thesis)</span></div>
        <div class="reason-box">${esc(sel.thesis || "暂无选股理由。")}</div>
      </div>

      <div class="card">
        <div class="card-title"><span>事后验证收益 (Forward Eval)</span></div>
        ${showPostHoc ? `
        <div class="kv-grid kv-grid-3">
          <div class="kv"><span class="kv-k">5日收益</span><span class="kv-v ${fwdCls(fwd.ret_5d ?? fwd.stock_5d)}">${pct(fwd.ret_5d ?? fwd.stock_5d)}</span></div>
          <div class="kv"><span class="kv-k">10日收益</span><span class="kv-v ${fwdCls(fwd.ret_10d ?? fwd.stock_10d)}">${pct(fwd.ret_10d ?? fwd.stock_10d)}</span></div>
          <div class="kv"><span class="kv-k">20日收益</span><span class="kv-v ${fwdCls(fwd.ret_20d ?? fwd.stock_20d)}">${pct(fwd.ret_20d ?? fwd.stock_20d)}</span></div>
          <div class="kv"><span class="kv-k">10日超额</span><span class="kv-v ${fwdCls(fwd.excess_10d)}">${pct(fwd.excess_10d)}</span></div>
          <div class="kv"><span class="kv-k">20日超额</span><span class="kv-v ${fwdCls(fwd.excess_20d)}">${pct(fwd.excess_20d)}</span></div>
          <div class="kv"><span class="kv-k">脱敏代码</span><span class="kv-v">${esc(meta.alias || sel.selected_alias || "—")}</span></div>
        </div>
        ` : `<div class="hint-empty" style="padding:10px;">逐步因果模式下已隐藏事后 5/10/20 日收益验证（切换全路径或走到末步查看）</div>`}
      </div>

      <div class="card">
        <div class="card-title"><span>20 只候选股池</span><span class="mono">${cands.length} 只</span></div>
        ${cands.length ? `
          <div class="cand-wrap">
            <table class="cand-table">
              <thead>
                <tr><th>别名</th><th>代码/简称</th><th>板块</th><th>5日</th><th>20日</th><th>量比</th><th>EMA偏离</th><th>标签</th></tr>
              </thead>
              <tbody>${candRows}</tbody>
            </table>
          </div>
        ` : `<div style="color:var(--muted);font-size:11.5px;">本局未记录候选股票明细。</div>`}
      </div>
    `;
  }

  /* ---------------- Tab 2: 决策 ---------------- */
  function renderDecisionTab() {
    const box = $("tab-decision");
    const ep = state.episode;
    if (!ep) {
      box.innerHTML = `<div class="hint-empty">请先选择或运行一局回放以查看逐棒决策。</div>`;
      return;
    }
    const s = getCurrentStep() || {};
    const zone = stepZoneState(state.stepIdx);
    const act = stepAction(s);
    const bars = getBars60m();
    const bi = stepBarIndex(s);
    const bar = bars[bi] || {};

    const tPlusOneLocked = stepT1Locked(s, bar);
    const limitUp = isLimitUpBar(bar, s);
    const limitDown = isLimitDownBar(bar, s);
    const phase = s.phase || s.stage || (state.stepIdx === 0 ? "开局定区" : "逐棒推演");
    const cyc = zone.cycle || ep.cycle || "—";
    const cycColor = CYCLE_COLOR[cyc] || "#5eead4";
    const reason = s.reason || s.decision?.reason || ep.zone_plan_reason || "暂无决策理由。";
    const cf = stepCounterfactual(s) || {};
    const cfDelta = cf.delta_R ?? s.counterfactual_delta_R ?? s.delta_R ?? s.cf_R ?? null;
    const cfAction = cf.action_R ?? null;
    const cfHold = cf.hold_R ?? null;
    const cfTiming = cf.timing_delta_R ?? null;
    const cfBars = isNum(cf.bars) ? Number(cf.bars) : null;
    const reaction = stepReaction(s);
    const reactionTxt = typeof reaction === "string" ? reaction : (s.after || "");
    const reactCls = v => isNum(v) ? (Number(v) >= 0 ? "txt-up" : "txt-down") : "";
    // P1-14：逐步因果模式下，未走到末步前不得展示事后反事实与下一棒反馈。
    const showPostHoc = revealPostHoc();

    box.innerHTML = `
      <div class="card">
        <div class="card-title">
          <span>第 ${state.stepIdx + 1} / ${getSteps().length} 步</span>
          <span class="badge" style="color:${esc(cycColor)};border-color:${esc(cycColor)}66;">${esc(cyc)}</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <span class="badge info">${esc(phase)}</span>
          <span class="badge accent">${esc(ACT_LABEL[act.toLowerCase()] || act || "无动作")}</span>
          <span class="badge ${tPlusOneLocked ? "warn" : "ok"}">${tPlusOneLocked ? "T+1 锁仓中" : "T+1 已解锁"}</span>
          ${limitUp ? `<span class="badge up">涨停板</span>` : ""}
          ${limitDown ? `<span class="badge down">跌停板</span>` : ""}
        </div>
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">脱敏时间 (AI视角)</span><span class="kv-v">${esc(s.rel_label || bar.rel_label || "—")}</span></div>
          <div class="kv"><span class="kv-k">真实交易日</span><span class="kv-v">${fmtDate(s.trade_date || bar.trade_date)}</span></div>
          <div class="kv"><span class="kv-k">当棒收盘 (${state.priceMode === "norm" ? "100基准" : "¥"})</span><span class="kv-v">${fmtPrice(s.close ?? bar.c)}</span></div>
          <div class="kv"><span class="kv-k">EMA20</span><span class="kv-v">${fmtPrice(bar.ema20)}</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>当前支撑 / 阻力区间</span>
          <span class="mono" style="font-size:10px;color:var(--accent);">${state.priceMode === "norm" ? "AI脱敏视角" : "真实股价¥"}</span>
        </div>
        <div class="kv-grid kv-grid-3">
          <div class="kv"><span class="kv-k">上轨 (阻力)</span><span class="kv-v txt-up">${fmtPrice(zone.upper)}</span></div>
          <div class="kv"><span class="kv-k">下轨 (支撑)</span><span class="kv-v txt-down">${fmtPrice(zone.lower)}</span></div>
          <div class="kv"><span class="kv-k">ATR</span><span class="kv-v">${fmtDelta(zone.atr)}</span></div>
        </div>
        ${ep.zone_plan_reason ? `<div class="reason-box" style="border-left-color:#a78bfa;font-size:11.5px;">${esc(ep.zone_plan_reason)}</div>` : ""}
      </div>

      <div class="card">
        <div class="card-title"><span>AI 决策推理</span></div>
        <div class="reason-box">${esc(reason)}</div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>反事实评估 (动作 vs 不动)</span>
          ${showPostHoc ? `<span class="mono">${cfBars !== null ? `${cfBars} 根窗口` : (cf && Object.keys(cf).length ? "" : "本步无记录")}</span>` : ""}
        </div>
        ${showPostHoc ? `
        <div class="kv-grid kv-grid-3">
          <div class="kv"><span class="kv-k">反事实 ΔR</span><span class="kv-v ${isNum(cfDelta) ? (Number(cfDelta) >= 0 ? "up" : "down") : ""}">${fxs(cfDelta, 3)}R</span></div>
          <div class="kv"><span class="kv-k">动作分支 action_R</span><span class="kv-v ${isNum(cfAction) ? (Number(cfAction) >= 0 ? "up" : "down") : ""}">${fxs(cfAction, 3)}R</span></div>
          <div class="kv"><span class="kv-k">不动分支 hold_R</span><span class="kv-v ${isNum(cfHold) ? (Number(cfHold) >= 0 ? "up" : "down") : ""}">${fxs(cfHold, 3)}R</span></div>
          <div class="kv"><span class="kv-k">时机差 timing_ΔR</span><span class="kv-v ${isNum(cfTiming) ? (Number(cfTiming) >= 0 ? "up" : "down") : ""}">${fxs(cfTiming, 3)}R</span></div>
          <div class="kv"><span class="kv-k">延迟入场 delayed_R</span><span class="kv-v">${fxs(cf.delayed_R, 3)}R</span></div>
          <div class="kv"><span class="kv-k">动作调整 changes</span><span class="kv-v">${cf.changes && typeof cf.changes === "object" ? esc(JSON.stringify(cf.changes)) : "—"}</span></div>
        </div>
        ` : `<div class="hint-empty" style="padding:10px;">逐步因果模式下已隐藏事后反事实与下一棒反馈（切换全路径或走到末步查看）</div>`}
      </div>

      <div class="card">
        <div class="card-title"><span>下一棒行情反馈 (reaction)</span></div>
        ${showPostHoc ? `
        <div class="kv-grid kv-grid-3">
          <div class="kv"><span class="kv-k">下一棒收盘变化</span><span class="kv-v ${reactCls(reaction?.next_close_change)}">${fmtDelta(reaction?.next_close_change, 3)}</span></div>
          <div class="kv"><span class="kv-k">下一棒最高变化</span><span class="kv-v ${reactCls(reaction?.next_high_change)}">${fmtDelta(reaction?.next_high_change, 3)}</span></div>
          <div class="kv"><span class="kv-k">下一棒最低变化</span><span class="kv-v ${reactCls(reaction?.next_low_change)}">${fmtDelta(reaction?.next_low_change, 3)}</span></div>
        </div>
        ${reactionTxt ? `<div class="reason-box" style="font-size:11.5px;">${esc(reactionTxt)}</div>` : ""}
        ${reaction && typeof reaction === "object" ? `<pre class="prompt-pre">${esc(JSON.stringify(reaction, null, 2))}</pre>` : ""}
        ` : `<div class="hint-empty" style="padding:10px;">逐步因果模式下已隐藏事后反事实与下一棒反馈（切换全路径或走到末步查看）</div>`}
      </div>
    `;
  }

  /* ---------------- Tab 3: 持仓 ---------------- */
  function renderPositionTab() {
    const box = $("tab-position");
    const ep = state.episode;
    if (!ep) {
      box.innerHTML = `<div class="hint-empty">请先选择或运行一局回放以查看持仓、成本拆分与路径极值。</div>`;
      return;
    }
    const s = getCurrentStep() || {};
    const bars = getBars60m();
    const bi = stepBarIndex(s);
    const bar = bars[bi] || {};
    const fullPath = isFullPathMode();
    // P1-14：逐步因果模式下，未到末步不得展示整局结局、R 拆分与 Triple-Barrier 事后标签。
    const showPostHoc = revealPostHoc();
    const posState = stepPositionState(s, fullPath);
    const labels = ep.meta?.labels || {};
    const costBreakdown = ep.meta?.cost_breakdown || s.cost_breakdown || null;

    const curPrice = s.close ?? bar.c ?? null;
    // P2-1：逐步因果模式下，成交前绝不回退到事后 labels.entry。
    const entryPrice = posState.entry ?? (fullPath && isNum(labels.entry) ? Number(labels.entry) : null);
    // P1-14：逐步因果模式下不得回退到 real_time_start（那是整局起点，会伪装成入场日）。
    const entryDate = showPostHoc
      ? (posState.pos?.entry_trade_date || posState.pos?.entry_date || s.entry_date || ep.real_time_start || "")
      : (posState.pos?.entry_trade_date || posState.pos?.entry_date || "");
    const curDate = s.trade_date || bar.trade_date || "";
    const t1Locked = stepT1Locked(s, bar);

    const netR = isNum(ep.net_R) ? Number(ep.net_R) : (isNum(ep.result_R) ? Number(ep.result_R) : null);
    const grossR = isNum(ep.gross_R) ? Number(ep.gross_R) : null;
    const costR = isNum(ep.cost_R) ? Number(ep.cost_R) : null;
    const costBpsDict = ep.cost_bps && typeof ep.cost_bps === "object" ? ep.cost_bps : null;
    const costBps = isNum(ep.cost_bps) ? Number(ep.cost_bps) : null;

    const costRows = costBreakdown && typeof costBreakdown === "object"
      ? Object.entries(costBreakdown).map(([k, v]) => `<div class="cost-bar-row"><span>${esc(k)}</span><span>${esc(String(v))}</span></div>`).join("")
      : costBpsDict
      ? `
        <div class="cost-bar-row"><span>印花税 (卖出单边)</span><span>${fx(costBpsDict.sell_stamp_duty, 1)} bps</span></div>
        <div class="cost-bar-row"><span>买/卖佣金</span><span>${fx(costBpsDict.buy_commission, 1)} / ${fx(costBpsDict.sell_commission, 1)} bps</span></div>
        <div class="cost-bar-row"><span>过户费 (单边)</span><span>${fx(costBpsDict.transfer_fee, 1)} bps</span></div>
        <div class="cost-bar-row"><span>冲击滑点 (单边)</span><span>${fx(costBpsDict.slippage, 1)} bps</span></div>
      `
      : `
        <div class="cost-bar-row"><span>印花税 (卖出单边)</span><span>~5.0 bps</span></div>
        <div class="cost-bar-row"><span>佣金 (双边万2.5)</span><span>~5.0 bps</span></div>
        <div class="cost-bar-row"><span>过户费 (沪市双边)</span><span>~0.2 bps</span></div>
        <div class="cost-bar-row"><span>冲击滑点估计</span><span>${costBps !== null ? `剩余 ${Math.max(0, costBps - 10.2).toFixed(1)} bps` : "含于总成本"}</span></div>
      `;

    box.innerHTML = `
      <div class="net-hero">
        <div>
          <div class="lbl">${showPostHoc ? "整局净收益 (Net R)" : "整局净收益 (逐步因果推演中)"}</div>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">${showPostHoc ? `结局：${esc(ep.outcome || "—")}` : "结局：推演中（切换全路径或走到末步查看结局）"}</div>
        </div>
        <div class="val ${showPostHoc && netR !== null ? (netR >= 0 ? "up" : "down") : ""}">${showPostHoc && netR !== null ? `${fxs(netR, 3)}R` : "—"}</div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>当前价格与持仓状态</span>
          <span class="badge ${t1Locked ? "warn" : "ok"}">${t1Locked ? "T+1锁仓" : "可卖/空仓"}</span>
        </div>
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">入场价 (${state.priceMode === "norm" ? "100基准" : "¥"})</span><span class="kv-v">${fmtPrice(entryPrice)}</span></div>
          <div class="kv"><span class="kv-k">当前价 (${state.priceMode === "norm" ? "100基准" : "¥"})</span><span class="kv-v">${fmtPrice(curPrice)}</span></div>
          <div class="kv"><span class="kv-k">止损 SL</span><span class="kv-v txt-down">${fmtPrice(posState.sl)}</span></div>
          <div class="kv"><span class="kv-k">止盈 TP1 / TP2</span><span class="kv-v txt-up">${fmtPrice(posState.tp1)} / ${fmtPrice(posState.tp2)}</span></div>
          <div class="kv"><span class="kv-k">入场日期</span><span class="kv-v">${fmtDate(entryDate)}</span></div>
          <div class="kv"><span class="kv-k">当前日期</span><span class="kv-v">${fmtDate(curDate)}</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>收益与 A 股交易成本拆分</span><span class="mono">${costBps !== null ? `${costBps.toFixed(1)} bps` : ""}</span></div>
        <div class="kv-grid kv-grid-3">
          <div class="kv"><span class="kv-k">毛收益 Gross R</span><span class="kv-v ${showPostHoc && grossR !== null ? (grossR >= 0 ? "up" : "down") : ""}">${showPostHoc ? `${fxs(grossR, 3)}R` : "—"}</span></div>
          <div class="kv"><span class="kv-k">摩擦成本 Cost R</span><span class="kv-v">${showPostHoc && costR !== null ? `-${Math.abs(costR).toFixed(3)}R` : "—"}</span></div>
          <div class="kv"><span class="kv-k">净收益 Net R</span><span class="kv-v ${showPostHoc && netR !== null ? (netR >= 0 ? "up" : "down") : ""}">${showPostHoc ? `${fxs(netR, 3)}R` : "—"}</span></div>
        </div>
        <div style="margin-top:4px;padding:6px 8px;border-radius:7px;background:rgba(5,9,16,0.55);border:1px solid var(--border);">
          ${costRows}
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Triple-Barrier 与路径极值</span></div>
        ${showPostHoc ? `
        <div class="kv-grid kv-grid-3">
          <div class="kv"><span class="kv-k">TB 标签</span><span class="kv-v">${esc(labels.tb_label ?? "—")}</span></div>
          <div class="kv"><span class="kv-k">TB 触发棒</span><span class="kv-v">${labels.tb_bar ?? "—"}</span></div>
          <div class="kv"><span class="kv-k">持有到期 R</span><span class="kv-v">${fxs(labels.hold_to_time_R, 3)}</span></div>
          <div class="kv"><span class="kv-k">MFE (最大浮盈)</span><span class="kv-v txt-up">${fxs(labels.mfe_R, 3)}R</span></div>
          <div class="kv"><span class="kv-k">MAE (最大浮亏)</span><span class="kv-v txt-down">${fxs(labels.mae_R, 3)}R</span></div>
          <div class="kv"><span class="kv-k">MFE 棒 / 风险</span><span class="kv-v">${labels.mfe_bar ?? "—"} / ${fmtDelta(labels.risk)}</span></div>
        </div>
        ` : `<div class="hint-empty" style="padding:10px;">逐步因果模式下已隐藏事后路径标签（切换全路径或走到末步查看）</div>`}
      </div>
    `;
  }

  /* ---------------- Tab 4: 时间线 ---------------- */
  function renderTimelineTab() {
    const box = $("tab-timeline");
    const steps = getSteps();
    if (!steps.length) {
      box.innerHTML = `<div class="hint-empty">暂无时间线步骤。</div>`;
      return;
    }
    const bars = getBars60m();
    const fullPath = isFullPathMode();
    // P1-14：逐步因果模式只显示已走过的步骤，未到末步不得暴露未来时间线。
    const visibleSteps = fullPath ? steps : steps.slice(0, Math.min(steps.length, state.stepIdx + 1));
    const footer = !fullPath && visibleSteps.length < steps.length
      ? `<div class="hint-empty" style="padding:10px;margin-top:8px;">逐步因果模式：已隐藏后续 ${steps.length - visibleSteps.length} 步（切换全路径查看完整时间线）</div>`
      : "";
    box.innerHTML = `<div class="tl-list">${visibleSteps.map((s, idx) => {
      const act = stepAction(s);
      const bi = stepBarIndex(s);
      const bar = bars[bi] || {};
      const active = idx === state.stepIdx;
      const t1 = stepT1Locked(s, bar);
      const reason = String(s.reason || s.decision?.reason || "").slice(0, 48);
      return `
        <button type="button" class="tl-item ${active ? "active" : ""}" data-step="${idx}">
          <div class="tl-top">
            <span class="tl-idx">#${idx + 1} · ${esc(s.phase || "决策")}</span>
            <span class="tl-time">${esc(s.rel_label || bar.rel_label || "")} · ${fmtDate(s.trade_date || bar.trade_date)}</span>
          </div>
          <div class="tl-mid">
            <span class="badge accent">${esc(ACT_LABEL[act.toLowerCase()] || act || "—")}</span>
            <span class="mono" style="font-size:10.5px;color:var(--text-dim);">${fmtPrice(s.close ?? bar.c)}</span>
            ${t1 ? `<span class="badge warn">T+1</span>` : ""}
            ${isLimitDownBar(bar, s) ? `<span class="badge down">跌停</span>` : ""}
            ${isLimitUpBar(bar, s) ? `<span class="badge up">涨停</span>` : ""}
          </div>
          ${reason ? `<div class="tl-bot">${esc(reason)}</div>` : ""}
        </button>
      `;
    }).join("")}${footer}</div>`;

    box.querySelectorAll(".tl-item").forEach(btn => {
      btn.addEventListener("click", () => {
        stopPlay();
        setStep(Number(btn.dataset.step));
      });
    });
  }

  /* ---------------- Tab 5: 经验与审计 ---------------- */
  async function loadCards(kind, group = "", page = 1) {
    const bucket = state.cards[kind];
    bucket.group = group;
    bucket.page = page;
    const qs = new URLSearchParams({ kind, page: String(page) });
    if (group) qs.set("group", group);
    try {
      const res = await fetch(`/api/ashare/cards?${qs.toString()}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      bucket.data = await res.json();
    } catch (e) {
      bucket.data = { error: String(e), groups: [], cards: [], page: 1, pages: 1, total: 0 };
    }
    if (state.activeTab === "audit" && state.auditSubTab === kind) {
      renderAuditTab();
    }
  }

  function highlightLeaks(text) {
    let safe = esc(text || "");
    const meta = state.episode?.meta || {};
    const terms = [meta.code, meta.name]
      .filter(t => t && String(t).trim().length >= 2)
      .map(t => String(t).trim());
    if (meta.code && /^\d{6}\./.test(meta.code)) {
      terms.push(meta.code.slice(0, 6));
    }
    for (const term of new Set(terms)) {
      const escapedTerm = esc(term).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      safe = safe.replace(new RegExp(escapedTerm, "g"), `<mark>$&</mark>`);
    }
    return safe;
  }

  function renderAuditTab() {
    document.querySelectorAll(".subtab-btn").forEach(b => {
      b.classList.toggle("active", b.dataset.subtab === state.auditSubTab);
    });
    const box = $("auditSubContent");
    const sub = state.auditSubTab;

    if (sub === "trading" || sub === "selection") {
      const bucket = state.cards[sub];
      if (!bucket.data) {
        box.innerHTML = `<div class="hint-empty">加载中...</div>`;
        loadCards(sub, bucket.group, bucket.page);
        return;
      }
      const d = bucket.data;
      if (d.error) {
        box.innerHTML = `<div class="hint-empty">加载失败：${esc(d.error)}</div>`;
        return;
      }
      const groups = d.groups || [];
      const chips = groups.length ? `
        <div class="chip-row">
          ${groups.map(g => `
            <button type="button" class="filter-chip ${g.name === d.group ? "active" : ""}" data-group="${esc(g.name)}">
              ${esc(g.name)} (${g.total}${sub === "trading" ? ` · ${g.wins}W/${g.losses}L` : ""})
            </button>
          `).join("")}
        </div>
      ` : "";

      const list = (d.cards || []).map(c => {
        if (sub === "trading") {
          // 动作ΔR = 本步动作相对"不动"的净差；整局净R = 这局最终结算。
          const actR = isNum(c.credit_R) ? Number(c.credit_R)
            : (isNum(c.counterfactual?.delta_R) ? Number(c.counterfactual.delta_R) : null);
          const netR = isNum(c.result?.net_R) ? Number(c.result.net_R)
            : (isNum(c.result?.R) ? Number(c.result.R)
            : (isNum(c.net_R) ? Number(c.net_R) : null));
          const actCls = actR !== null ? (actR >= 0 ? "up" : "down") : "";
          const netCls = netR !== null ? (netR >= 0 ? "up" : "down") : "";
          return `
            <div class="exp-card">
              <div class="exp-head">
                <span class="badge purple">${esc(c.cycle || d.group || "交易卡")}</span>
                <span class="badge ${actCls}">动作ΔR ${actR !== null ? `${fxs(actR, 2)}R` : "—"}</span>
                <span class="badge ${netCls}">整局净R ${netR !== null ? `${fxs(netR, 2)}R` : "—"}</span>
              </div>
              <div style="font-size:11px;color:var(--muted);">${esc(c.outcome || "")} · ${esc(c.decision?.action || c.action || "")}</div>
              <div class="exp-body">${esc(c.reason || c.zone_reason || c.summary || JSON.stringify(c).slice(0, 260))}</div>
              ${c.after ? `<div class="exp-body" style="color:var(--accent);font-size:11px;">复盘：${esc(c.after)}</div>` : ""}
            </div>
          `;
        } else {
          const e20 = isNum(c.excess_20d) ? Number(c.excess_20d)
            : (isNum(c.forward_eval?.excess_20d) ? Number(c.forward_eval.excess_20d) : null);
          const e10 = isNum(c.excess_10d) ? Number(c.excess_10d)
            : (isNum(c.forward_eval?.excess_10d) ? Number(c.forward_eval.excess_10d) : null);
          const sector = c.sector || c.selected_sector || c.features?.sector || c.features?.slice_tag || "—";
          const netR = isNum(c.net_R) ? Number(c.net_R)
            : (isNum(c.result?.net_R) ? Number(c.result.net_R)
            : (isNum(c.result?.R) ? Number(c.result.R) : null));
          const cls = v => isNum(v) ? (Number(v) >= 0 ? "txt-up" : "txt-down") : "";
          return `
            <div class="exp-card">
              <div class="exp-head">
                <span class="badge info">${esc(c.market_regime || c.regime || d.group || "选股卡")}</span>
                <span class="mono" style="font-size:10px;color:var(--muted);">板块 ${esc(sector)}</span>
              </div>
              <div class="kv-grid kv-grid-3">
                <div class="kv"><span class="kv-k">20日超额</span><span class="kv-v ${cls(e20)}">${pct(e20)}</span></div>
                <div class="kv"><span class="kv-k">10日超额</span><span class="kv-v ${cls(e10)}">${pct(e10)}</span></div>
                <div class="kv"><span class="kv-k">整局净R</span><span class="kv-v ${cls(netR)}">${netR !== null ? `${fxs(netR, 3)}R` : "—"}</span></div>
              </div>
              <div style="font-size:11px;color:var(--muted);">${fmtDate(c.as_of_date)} · ${esc(c.selected_alias || c.alias || "")}</div>
              <div class="exp-body">${esc(c.thesis || c.lesson || c.summary || JSON.stringify(c).slice(0, 260))}</div>
            </div>
          `;
        }
      }).join("");

      box.innerHTML = `
        ${chips}
        ${list || `<div class="hint-empty">当前分组暂无${sub === "trading" ? "交易卡" : "选股卡"}。运行回测后将自动沉淀。</div>`}
        <div class="pager">
          <button type="button" class="icon-btn" id="cardPrev" ${d.page <= 1 ? "disabled" : ""}>上一页</button>
          <span>${d.page} / ${d.pages} · 共 ${d.total} 张</span>
          <button type="button" class="icon-btn" id="cardNext" ${d.page >= d.pages ? "disabled" : ""}>下一页</button>
        </div>
      `;
      box.querySelectorAll(".filter-chip").forEach(btn => {
        btn.addEventListener("click", () => loadCards(sub, btn.dataset.group, 1));
      });
      $("cardPrev")?.addEventListener("click", () => loadCards(sub, d.group, Math.max(1, d.page - 1)));
      $("cardNext")?.addEventListener("click", () => loadCards(sub, d.group, Math.min(d.pages, d.page + 1)));
      return;
    }

    // 防作弊审计 + Prompt Trace Inspector
    const ep = state.episode;
    if (!ep) {
      box.innerHTML = `<div class="hint-empty">请先选择一局回放以查看防作弊审计与 Prompt 脱敏轨迹。</div>`;
      return;
    }
    const audit = ep.meta?.audit || {};
    const passed = audit.passed === true;
    const failed = audit.passed === false;
    const viols = Array.isArray(audit.violations) ? audit.violations : [];
    // 三阶段 Prompt 轨迹：选股(select) / 开局定区(plan) / 当前步骤决策(decide)
    const selectTrace = ep.meta?.selection?.trace || null;
    const planTrace = ep.meta?.plan_trace || null;
    const steps = getSteps();
    const curIdx = steps.length ? Math.max(0, Math.min(state.stepIdx, steps.length - 1)) : -1;
    let decideIdx = curIdx;
    let decideTrace = curIdx >= 0 ? stepTrace(steps[curIdx]) : null;
    // P1-14：逐步因果模式下只能向前回溯，绝不能搜索未来的 step 轨迹。
    const fullPath = isFullPathMode();
    if (!decideTrace) {
      // 回退到最近的、真正记录了 trace 的步骤，避免翻到 hold 步就整页空白。
      for (let d = 1; d < steps.length && !decideTrace; d++) {
        const prev = curIdx - d;
        const next = curIdx + d;
        if (prev >= 0 && stepTrace(steps[prev])) {
          decideIdx = prev;
          decideTrace = stepTrace(steps[prev]);
        } else if (fullPath && next < steps.length && stepTrace(steps[next])) {
          decideIdx = next;
          decideTrace = stepTrace(steps[next]);
        }
      }
    }

    const truncBadge = txt => isTruncatedTrace(txt)
      ? `<span class="badge warn">(已截断预览)</span>`
      : "";
    const promptBlock = (label, txt, emptyMsg) => {
      if (!txt) return `<div style="color:var(--muted);font-size:11px;margin-top:4px;">${esc(emptyMsg)}</div>`;
      return `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:6px;font-size:10.5px;color:var(--muted);">
          <span>${esc(label)} · ${String(txt).length} 字</span>${truncBadge(txt)}
        </div>
        <pre class="prompt-pre">${highlightLeaks(txt)}</pre>
      `;
    };
    const stageCard = (title, stageKey, trace, emptyMsg, open) => {
      const t = trace && typeof trace === "object" ? trace : null;
      const body = t
        ? `
          ${promptBlock("System Prompt", t.system || "", "本阶段未记录 system prompt。")}
          ${promptBlock("User Prompt", t.user || "", "本阶段未记录 user prompt。")}
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:6px;font-size:10.5px;color:var(--muted);">
            <span>Raw Output · ${String(t.raw_output || t.response || "").length} 字</span>
            ${truncBadge(t.raw_output || t.response || "")}
          </div>
          <pre class="prompt-pre">${esc(t.raw_output || t.response || "本阶段未记录 raw_output（Dummy 模式下无大模型原始文本）。")}</pre>
        `
        : `<div class="hint-empty" style="padding:14px 10px;">${esc(emptyMsg)}</div>`;
      return `
        <div class="card">
          <details ${open ? "open" : ""}>
            <summary class="card-title" style="cursor:pointer;">
              <span>${esc(title)}</span>
              <span class="badge ${t ? "ok" : ""}">${stageKey} · ${t ? "已记录" : "缺失"}</span>
            </summary>
            ${body}
          </details>
        </div>
      `;
    };

    box.innerHTML = `
      <div class="audit-banner ${passed ? "pass" : (failed ? "fail" : "")}">
        <div>
          <strong style="font-size:13px;">${passed ? "防泄露审计通过 · 零泄露 ✓" : (failed ? "审计发现疑似泄露风险！" : "未执行自动化审计")}</strong>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">检查项数：${audit.checks_run ?? "—"} · 违规数：${viols.length} · 轨迹阶段：select / plan / decide</div>
        </div>
        <span class="badge ${passed ? "ok" : (failed ? "up" : "")}">${passed ? "PASS" : (failed ? "FAIL" : "N/A")}</span>
      </div>
      ${viols.length ? `<ul class="viol-list">${viols.map(v => `<li>${esc(v)}</li>`).join("")}</ul>` : ""}

      ${stageCard("选股阶段 (select)", "select", selectTrace, "本局未记录选股 Prompt 轨迹。", false)}
      ${stageCard("开局定区 (plan)", "plan", planTrace, "本局未记录开局 plan Prompt 轨迹（旧版回放或 Dummy 模式）。", false)}
      ${stageCard(`当前步骤决策 (decide) · #${decideIdx >= 0 ? decideIdx + 1 : "—"}${decideIdx !== curIdx ? ` → 已回退至 #${decideIdx + 1}` : ""}`, "decide", decideTrace, !fullPath && !decideTrace ? "当前及之前步骤尚未触发模型决策轨迹（逐步因果模式下不读取未来步骤）。" : "本步未记录 decide Prompt 轨迹（Dummy 模式或旧版回放）。", true)}
    `;
  }

  /* ---------------- 汇总渲染 ---------------- */
  function renderAll() {
    updateScaleUI();
    renderAuditPill();
    renderCharts();
    renderPlayback();
    renderSelectionTab();
    renderDecisionTab();
    renderPositionTab();
    renderTimelineTab();
    renderAuditTab();
  }

  /* ---------------- API 数据加载 ---------------- */
  async function loadOverview() {
    try {
      const res = await fetch("/api/ashare/overview", { cache: "no-store" });
      if (!res.ok) return;
      const d = await res.json();
      state.overview = d;

      const tr = d.train || {};
      const te = d.test || {};
      const tot = d.total || {};
      const cache = d.cache || {};

      $("kpiEpisodes").textContent = `${tr.episodes || 0} / ${te.episodes || 0}`;
      $("kpiCache").textContent = cache.available
        ? `缓存 ${cache.symbols || 0} 标的 · ${cache.size_mb ?? 0} MB`
        : "缓存目录为空（将按需加载）";

      $("kpiWinRate").textContent = isNum(tot.win_rate) ? `${(tot.win_rate * 100).toFixed(1)}%` : "—";
      $("kpiWinSub").textContent = `训练 ${isNum(tr.win_rate) ? (tr.win_rate * 100).toFixed(0) + "%" : "—"} · 测试 ${isNum(te.win_rate) ? (te.win_rate * 100).toFixed(0) + "%" : "—"}`;

      const nrEl = $("kpiNetR");
      nrEl.textContent = isNum(tot.avg_net_R) ? `${fxs(tot.avg_net_R, 3)}R` : "—";
      nrEl.className = `kpi-val ${isNum(tot.avg_net_R) ? (tot.avg_net_R >= 0 ? "pos" : "neg") : ""}`;
      $("kpiGrossR").textContent = `毛R ${isNum(tot.avg_gross_R) ? fxs(tot.avg_gross_R, 3) + "R" : "—"}`;

      $("kpiCostR").textContent = isNum(tot.avg_cost_R) ? `-${Math.abs(tot.avg_cost_R).toFixed(3)}R` : "—";

      const e10El = $("kpiExcess10");
      e10El.textContent = pct(tot.avg_excess_10d);
      e10El.className = `kpi-val ${isNum(tot.avg_excess_10d) ? (tot.avg_excess_10d >= 0 ? "pos" : "neg") : ""}`;
      $("kpiExcess20").textContent = `20日超额 ${pct(tot.avg_excess_20d)}`;

      const tcTotal = Object.values(d.trading_cards || {}).reduce((acc, row) => acc + Number(row?.total || 0), 0);
      const scTotal = Object.values(d.selection_cards || {}).reduce((acc, n) => acc + Number(n || 0), 0);
      $("kpiTradingCards").textContent = String(tcTotal);
      $("kpiSelectionCards").textContent = String(scTotal);
      $("kpiModelInfo").textContent = d.model?.model ? `${d.model.model}${d.model.has_key ? " ✓" : " (未配Key)"}` : "未配置模型";

      if (d.running_job?.running) {
        updateJobUI(d.running_job);
        startJobPolling();
      }
    } catch (_) {}
  }

  async function loadEpisodes(selectId = "") {
    const seq = ++loadListSeq;
    try {
      const res = await fetch(`/api/ashare/episodes?split=${encodeURIComponent(state.split)}`, { cache: "no-store" });
      if (!res.ok) return;
      const d = await res.json();
      // P2-2：慢请求晚到不得覆盖更快的新选择。
      if (seq !== loadListSeq) return;
      state.episodes = d.episodes || [];
      const sel = $("episodeSelect");
      if (!state.episodes.length) {
        sel.innerHTML = `<option value="">暂无回放局 (${esc(state.split)})</option>`;
        state.episode = null;
        renderAll();
        return;
      }
      sel.innerHTML = state.episodes.map(r => {
        const net = isNum(r.net_R) ? `${fxs(r.net_R, 2)}R` : "—";
        const auditDot = r.audit_passed === true ? "✓" : (r.audit_passed === false ? "!" : "·");
        return `<option value="${esc(r.episode_id)}">[${auditDot}] ${fmtDate(r.as_of_date)} · ${esc(r.alias || "")} ${esc(r.name || r.code || r.episode_id)} · ${esc(r.cycle || "")} (${net})</option>`;
      }).join("");

      const target = selectId && state.episodes.some(r => r.episode_id === selectId)
        ? selectId
        : (state.episode && state.episodes.some(r => r.episode_id === state.episode.episode_id)
          ? state.episode.episode_id
          : state.episodes[0].episode_id);
      sel.value = target;
      await loadEpisodeDetail(target);
    } catch (e) {
      if (seq === loadListSeq) showToast(`加载回放列表失败: ${e}`);
    }
  }

  async function loadEpisodeDetail(episodeId) {
    if (!episodeId) return;
    const seq = ++loadEpSeq;
    stopPlay();
    try {
      const res = await fetch(`/api/ashare/episodes/${encodeURIComponent(episodeId)}`, { cache: "no-store" });
      if (seq !== loadEpSeq) return;
      if (!res.ok) {
        showToast(`无法加载回放局 ${episodeId} (HTTP ${res.status})`);
        return;
      }
      const data = await res.json();
      if (seq !== loadEpSeq) return;
      state.episode = data;
      state.rawBarsAreNorm = detectRawNorm(data);
      state.stepIdx = 0;
      renderAll();
      mainChart.timeScale().fitContent();
    } catch (e) {
      if (seq === loadEpSeq) showToast(`读取回放局失败: ${e}`);
    }
  }

  /* ---------------- 运行回测弹窗 & 轮询 ---------------- */
  function updateJobUI(job) {
    const running = Boolean(job.running);
    const done = Number(job.done || 0);
    const total = Number(job.total || job.episodes || 0);
    const pctVal = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    $("jobStatusLabel").textContent = running ? `运行中 (${job.job_id || ""})` : (job.error ? "任务失败" : (job.job_id ? "已完成" : "空闲就绪"));
    $("jobProgressText").textContent = `${done} / ${total} (${pctVal}%)`;
    $("jobProgressBar").style.width = `${pctVal}%`;
    $("jobLogs").textContent = (job.logs && job.logs.length) ? job.logs.join("\n") : "等待任务日志...";
    $("jobLogs").scrollTop = $("jobLogs").scrollHeight;
    const errBox = $("jobErrorBox");
    if (job.error) {
      errBox.textContent = job.error;
      errBox.hidden = false;
    } else {
      errBox.hidden = true;
    }
    $("startRunBtn").disabled = running;
    if (job.latest_episode) {
      state.latestJobEpisode = job.latest_episode;
      $("loadLatestBtn").hidden = false;
    }
  }

  function startJobPolling() {
    clearInterval(state.jobTimer);
    state.jobTimer = setInterval(async () => {
      try {
        const res = await fetch("/api/ashare/run/status", { cache: "no-store" });
        if (!res.ok) return;
        const job = await res.json();
        updateJobUI(job);
        if (!job.running) {
          clearInterval(state.jobTimer);
          state.jobTimer = null;
          if (!job.error) {
            showToast(`回测完成：${job.done} 局`);
            await loadOverview();
            await loadEpisodes(job.latest_episode || "");
            state.cards.trading.data = null;
            state.cards.selection.data = null;
          }
        }
      } catch (_) {}
    }, 1000);
  }

  async function submitRunJob() {
    const body = {
      split: $("runSplit").value,
      episodes: Math.max(1, Math.min(50, Number($("runEpisodes").value || 3))),
      decider: $("runDecider").value,
      seed: Number($("runSeed").value || 42),
    };
    $("startRunBtn").disabled = true;
    try {
      const res = await fetch("/api/ashare/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || `启动失败 (${res.status})`);
        $("startRunBtn").disabled = false;
        return;
      }
      showToast(`已启动回测任务 ${data.job_id}`);
      startJobPolling();
    } catch (e) {
      showToast(`启动失败: ${e}`);
      $("startRunBtn").disabled = false;
    }
  }

  /* ---------------- 模型设置弹窗 ---------------- */
  async function openConfigDialog() {
    $("cfgFeedback").hidden = true;
    $("cfgKey").value = "";
    try {
      const res = await fetch("/api/ashare/config", { cache: "no-store" });
      const d = await res.json();
      const c = d.config || {};
      $("cfgBase").value = c.base || "";
      $("cfgModel").value = c.model || "";
      $("cfgKeyHint").textContent = c.has_key
        ? `当前状态：已配置 (${c.key_mask || "****"})`
        : "当前状态：未配置 API Key";
    } catch (_) {}
    $("configDialog").showModal();
  }

  async function saveConfig() {
    const fb = $("cfgFeedback");
    fb.hidden = true;
    const payload = {
      base: $("cfgBase").value.trim(),
      model: $("cfgModel").value.trim(),
    };
    const keyVal = $("cfgKey").value.trim();
    if (keyVal) payload.key = keyVal;
    try {
      const res = await fetch("/api/ashare/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = await res.json();
      if (!res.ok) {
        fb.className = "cfg-feedback err";
        fb.textContent = d.error || "保存失败";
        fb.hidden = false;
        return;
      }
      fb.className = "cfg-feedback ok";
      fb.textContent = `已保存：${d.config?.model || ""} (${d.config?.has_key ? "Key已就绪" : "无Key"})`;
      fb.hidden = false;
      $("cfgKey").value = "";
      $("cfgKeyHint").textContent = d.config?.has_key ? `当前状态：已配置 (${d.config.key_mask})` : "当前状态：未配置 API Key";
      loadOverview();
      showToast("模型配置已保存");
    } catch (e) {
      fb.className = "cfg-feedback err";
      fb.textContent = String(e);
      fb.hidden = false;
    }
  }

  /* ---------------- 事件绑定 ---------------- */
  function bindEvents() {
    // Split 切换
    document.querySelectorAll("#splitGroup .seg-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#splitGroup .seg-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        state.split = btn.dataset.split;
        loadEpisodes();
      });
    });

    // Episode 选择
    $("episodeSelect").addEventListener("change", e => {
      if (e.target.value) loadEpisodeDetail(e.target.value);
    });

    // 红涨绿跌切换
    $("colorToggle").addEventListener("click", () => {
      state.colorScheme = state.colorScheme === "cn" ? "intl" : "cn";
      localStorage.setItem("ashare_color_scheme", state.colorScheme);
      applyColorScheme();
      showToast(state.colorScheme === "cn" ? "已切换为 A股红涨绿跌" : "已切换为 国际绿涨红跌");
    });

    // 真实¥ / 100基准切换
    $("scaleToggle").addEventListener("click", () => {
      state.priceMode = state.priceMode === "real" ? "norm" : "real";
      localStorage.setItem("ashare_price_mode", state.priceMode);
      renderAll();
      showToast(state.priceMode === "real" ? "当前视角：真实股价 (¥)" : "当前视角：AI 脱敏 100 基准");
    });

    // 审计徽章跳转
    $("auditPill").addEventListener("click", () => {
      switchTab("audit");
      state.auditSubTab = "prompt";
      renderAuditTab();
    });

    // 副图模式切换
    document.querySelectorAll("#subModeGroup .seg-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#subModeGroup .seg-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        state.subMode = btn.dataset.sub;
        localStorage.setItem("ashare_sub_mode", state.subMode);
        renderCharts();
      });
    });

    // P2-1：60m 逐步因果 vs 全路径复盘
    document.querySelectorAll("#viewModeGroup .seg-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.view === "full" ? "full" : "causal";
        if (state.chartMode === mode) return;
        state.chartMode = mode;
        localStorage.setItem("ashare_chart_mode", mode);
        syncViewModeUI();
        renderAll();
        try { mainChart.timeScale().fitContent(); } catch (_) {}
        showToast(mode === "full"
          ? "已切换为全路径复盘（未来K线仅暗化，可拖看）"
          : "已切换为逐步因果（当前步之后的K线/EMA/成交量已从数据源截断）");
      });
    });

    // 侧边栏 Tab
    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll(".subtab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        state.auditSubTab = btn.dataset.subtab;
        renderAuditTab();
      });
    });

    // 回放控制
    $("pbFirst").addEventListener("click", () => { stopPlay(); setStep(0); });
    $("pbPrev").addEventListener("click", () => { stopPlay(); setStep(state.stepIdx - 1); });
    $("pbNext").addEventListener("click", () => { stopPlay(); setStep(state.stepIdx + 1); });
    $("pbLast").addEventListener("click", () => { stopPlay(); setStep(Math.max(0, getSteps().length - 1)); });
    $("pbPlay").addEventListener("click", togglePlay);
    $("pbSlider").addEventListener("input", e => { stopPlay(); setStep(Number(e.target.value)); });
    $("pbSpeed").addEventListener("change", () => {
      if (state.playing) { togglePlay(); togglePlay(); }
    });

    // 键盘快捷键
    document.addEventListener("keydown", e => {
      const tag = (e.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      if (document.querySelector("dialog[open]")) return;
      if (e.code === "ArrowLeft") { e.preventDefault(); stopPlay(); setStep(state.stepIdx - 1); }
      else if (e.code === "ArrowRight") { e.preventDefault(); stopPlay(); setStep(state.stepIdx + 1); }
      else if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    });

    // 弹窗打开/关闭
    const openRun = () => { $("runDialog").showModal(); };
    $("runBtn").addEventListener("click", openRun);
    $("emptyRunBtn").addEventListener("click", openRun);
    $("startRunBtn").addEventListener("click", submitRunJob);
    $("loadLatestBtn").addEventListener("click", async () => {
      if (state.latestJobEpisode) {
        $("runDialog").close();
        await loadEpisodes(state.latestJobEpisode);
      }
    });
    $("configBtn").addEventListener("click", openConfigDialog);
    $("saveCfgBtn").addEventListener("click", saveConfig);
    document.querySelectorAll("[data-close]").forEach(btn => {
      btn.addEventListener("click", () => $(btn.dataset.close)?.close());
    });
  }

  function switchTab(name) {
    state.activeTab = name;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === `tab-${name}`));
    if (name === "audit") renderAuditTab();
  }

  /* ---------------- 启动 ---------------- */
  function init() {
    document.documentElement.setAttribute("data-color-scheme", state.colorScheme);
    $("colorToggleLabel").textContent = state.colorScheme === "cn" ? "红涨绿跌" : "绿涨红跌";
    document.querySelectorAll("#subModeGroup .seg-btn").forEach(b => {
      b.classList.toggle("active", b.dataset.sub === state.subMode);
    });
    syncViewModeUI();
    bindEvents();
    updateScaleUI();
    loadOverview();
    loadEpisodes();
  }

  init();
})();
