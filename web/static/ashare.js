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
    tp1_partial: "TP1平半仓",
    auto_exit: "自动出场",
    init_zone: "给出区间",
    rezone: "重置区间",
    order_invalidated: "跳空撤单",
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
    reverse_exit: "#fb923c",
    order_invalidated: "#94a3b8",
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
  // 严格数值判定：布尔、null/undefined 与纯空白字符串都不算数字。
  const isNum = v => {
    if (v === null || v === undefined || typeof v === "boolean") return false;
    if (typeof v === "string" && v.trim() === "") return false;
    return Number.isFinite(Number(v));
  };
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
    // P2-1：默认且每次切局都强制「逐步因果」；full 绝不从 localStorage 恢复。
    chartMode: "causal",
    // 显式「显示结果」开关：默认关闭，遮罩局列表净R与 KPI 结果。
    showResults: false,
    // 因果视口自动跟随；用户拖动/缩放后暂停，切局时重置。
    viewportAutoFollow: true,
    // 当前步骤显式查看反事实/reaction（无需切全路径），切步/切局重置。
    showStepPostHoc: false,
    activeTab: "selection",
    auditSubTab: "trading",
    episodes: [],
    episode: null,
    stepIdx: 0,
    playing: false,
    playTimer: null,
    overview: null,
    cards: {
      trading: { group: "", page: 1, source: "all", pendingKey: null },
      selection: { group: "", page: 1, source: "all", pendingKey: null },
    },
    cardCache: new Map(),
    cardSeq: { trading: 0, selection: 0 },
    archiveSeq: 0,
    compressLogSeq: 0,
    archiveKind: "trading",
    compressLogKind: "trading",
    archiveData: null,
    compressLogData: null,
    jobTimer: null,
    liveElapsedTimer: null,
    latestJobEpisode: null,
    liveFollow: true,
    liveVersion: 0,
    lastJobDone: 0,
    liveJob: null,
    liveDismissed: false,
    lastLiveEpisodeId: "",
    lastLiveBarsCount: 0,
    liveObservedBar: null,
    rawBarsAreNorm: false,
  };

  // P2-2：单调递增的异步序号，防止旧请求覆盖新的选择。
  let loadListSeq = 0;
  // P1-5：历史局详情与实时快照共用同一视图代次。任何一次新视图请求都会
  // 作废旧请求；暂停跟随后发起的历史请求恢复跟随时也绝不会反向覆盖实时画面。
  let viewSeq = 0;
  // P1-5：实时轮询单飞标记，in-flight 期间绝不并发启动下一轮。
  let jobPollInFlight = false;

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
    // P2：红涨绿跌必须全图层联动——周期标签、TP1 半仓事件、涨跌停都随当前 palette 派生。
    CYCLE_COLOR["极速上涨"] = p.up;
    CYCLE_COLOR["极速下跌"] = p.down;
    CYCLE_COLOR["上涨通道"] = p.up;
    CYCLE_COLOR["下跌通道"] = p.down;
    CYCLE_COLOR["震荡区间"] = p.accent;
    EV_COLOR.tp1_partial = p.up;
    EV_COLOR.limit_up = p.up;
    EV_COLOR.limit_down = p.down;
    EV_COLOR.filled = p.entry;
    EV_COLOR.fill = p.entry;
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
    // P1-7：新样本显式声明坐标口径，优先消费 price_unit；
    // 仅旧的无 price_unit 样本才回退 anchor/100 启发式。
    const unit = String(ch?.price_unit || meta?.chart?.price_unit || "").toLowerCase();
    if (unit === "real") return false;
    if (unit === "norm" || unit === "normalized" || unit === "100") return true;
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

  function syncReviewModeUI() {
    const full = isFullPathMode();
    const banner = $("reviewModeBanner");
    if (banner) banner.hidden = !full;
    document.body.classList.toggle("review-mode", full);
  }

  function syncResultsToggleUI() {
    const btn = $("showResultsToggle");
    if (!btn) return;
    btn.classList.toggle("active", state.showResults);
    btn.setAttribute("aria-pressed", state.showResults ? "true" : "false");
    const label = $("showResultsLabel");
    if (label) label.textContent = state.showResults ? "隐藏结果" : "显示结果";
    const eye = btn.querySelector(".result-eye");
    if (eye) eye.textContent = state.showResults ? "◉" : "◌";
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
      priceFormatter: p => state.subMode === "vol"
        ? (p >= 1e4 ? `${(p / 1e4).toFixed(1)}万` : String(Math.round(p)))
        : `¥${p.toFixed(2)}`,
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
  // 用户主动拖动/缩放后暂停自动视口跟随，避免回放被强行抢回。
  ["pointerdown", "wheel", "touchstart"].forEach(evt => {
    $("mainChart")?.addEventListener(evt, () => { state.viewportAutoFollow = false; }, { passive: true });
  });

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

  // P2-rezone-gate：审计页的 rezone trace 也必须遵守因果边界。
  // 逐步因果模式下，缺少 step_index 的轨迹只在后续 K 线可见。
  // 旧轨迹若没有 bar_index，按 fail-closed 隐藏，绝不提前剧透未来重规划。
  function rezoneBarIndex(raw) {
    if (!raw || typeof raw !== "object") return null;
    const nested = raw.trace && typeof raw.trace === "object" ? raw.trace : null;
    for (const src of (nested ? [raw, nested] : [raw])) {
      for (const key of ["bar_index", "barIndex", "cur_bar_index"]) {
        if (isNum(src[key])) return Number(src[key]);
      }
    }
    return null;
  }

  function rezoneStepIndex(raw) {
    if (!raw || typeof raw !== "object") return null;
    const nested = raw.trace && typeof raw.trace === "object" ? raw.trace : null;
    for (const src of (nested ? [raw, nested] : [raw])) {
      for (const key of ["step_index", "stepIndex"]) {
        if (isNum(src[key])) return Number(src[key]);
      }
    }
    return null;
  }

  function causalRezoneTraces(traces, curBarIdx, curStepIdx = state.stepIdx) {
    const rows = Array.isArray(traces) ? traces : [];
    if (revealPostHoc()) return rows;
    const limit = isNum(curBarIdx) ? Number(curBarIdx) : -1;
    const stepLimit = isNum(curStepIdx) ? Number(curStepIdx) : -1;
    return rows.filter(raw => {
      // P0-3：同棒较早步骤也看不到后续轨迹——step_index 与 bar_index 双门控。
      const si = rezoneStepIndex(raw);
      if (si !== null && (stepLimit < 0 || si > stepLimit)) return false;
      const bi = rezoneBarIndex(raw);
      return bi !== null && (si === null ? bi < limit : bi <= limit);
    });
  }

  // 与后端字段上限对齐：system/raw=4000（>=3990 判定），user/cards_text=12000（>=11990 判定）。
  function isTruncatedTrace(text, limit = 3990) {
    if (typeof text !== "string") return false;
    return text.length >= Math.max(0, Number(limit)) || /\.\.\.\s*$/.test(text);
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
    // 旧版 skip 事件没有 bar_index，只记录了 from_bar（跳过后的第一根）：
    // 触发棒应为 from_bar - 1，绝不能把行情游标提前到未来棒。必须在 t 之前
    // 判断——引擎的 skip.t 指向的就是 from_bar，会偏移一根。
    if (String(step.event || "") === "skip" && isNum(step.from_bar)) {
      return Math.max(0, Math.min(bars.length - 1, Number(step.from_bar) - 1));
    }
    if (isNum(step.t)) {
      const hit = bars.findIndex(b => Number(b.t) === Number(step.t));
      if (hit >= 0) return hit;
    }
    if (isNum(step.from_bar)) {
      return Math.max(0, Math.min(bars.length - 1, Number(step.from_bar) - 1));
    }
    const startIdx = Number(ch.start_index ?? state.episode?.start_index ?? 0);
    if (isNum(step.step)) {
      return Math.max(0, Math.min(bars.length - 1, startIdx + Number(step.step)));
    }
    return Math.max(0, Math.min(bars.length - 1, startIdx + state.stepIdx));
  }

  // 实时跟随时优先使用引擎 meta.observed_bar_index 推进行情游标；
  // 否则仍按当前决策步的 bar_index 播放，避免“无新决策就卡住”。
  function currentCursorBarIndex(step) {
    const base = stepBarIndex(step);
    const bars = getBars60m();
    if (!bars.length) return base;
    const running = Boolean(state.liveFollow && state.liveJob?.running);
    const obsRaw = state.liveObservedBar ?? state.episode?.meta?.observed_bar_index;
    if (running && isNum(obsRaw)) {
      const obs = Math.max(0, Math.min(bars.length - 1, Number(obsRaw)));
      return Math.max(base, obs);
    }
    return base;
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

  function bandPair(raw) {
    if (Array.isArray(raw) && raw.length >= 2) {
      const a = Number(raw[0]);
      const b = Number(raw[1]);
      if (isNum(a) && isNum(b)) return [Math.min(a, b), Math.max(a, b)];
    }
    if (raw && typeof raw === "object") {
      const a = raw.lo ?? raw.lower ?? raw[0];
      const b = raw.hi ?? raw.upper ?? raw[1];
      if (isNum(a) && isNum(b)) return [Math.min(Number(a), Number(b)), Math.max(Number(a), Number(b))];
    }
    return null;
  }

  // 区间/价格只接受严格大于 0 的有限数值：模型返回 0 表示“未提供”，
  // 绝不能拿 0 覆盖引擎已算出的真实支撑/阻力。
  function positivePrice(v) {
    if (!isNum(v)) return null;
    const n = Number(v);
    return n > 0 ? n : null;
  }

  function stepZoneState(upToIdx) {
    const ep = state.episode;
    const steps = getSteps();
    const lastIdx = Math.min(Math.max(-1, Number(upToIdx)), steps.length - 1);
    const visibleSteps = lastIdx >= 0 ? steps.slice(0, lastIdx + 1) : [];
    const isZoneStep = s => {
      if (!s || typeof s !== "object") return false;
      if (s.event === "init_zone" || s.event === "rezone") return true;
      const z = stepExtra(s).zone;
      return Boolean(z && typeof z === "object" && Object.keys(z).length);
    };
    const hasZoneAnchor = visibleSteps.some(isZoneStep);
    const hasSkipOnlyPrefix = visibleSteps.some(s => s?.event === "skip") && !hasZoneAnchor;
    // R2-P0-6：开局 skip 期间顶层 ep.upper/lower 是“补定区后的未来区间”，
    // 在真正 init_zone/rezone 之前绝不提前展示。
    const allowEpFallback = !hasZoneAnchor && !hasSkipOnlyPrefix;
    // P1-7: 区间价格只接受严格 > 0 的数值；0/负数/空串都视为“未提供”。
    let upper = allowEpFallback ? positivePrice(ep?.upper) : null;
    let lower = allowEpFallback ? positivePrice(ep?.lower) : null;
    let atr = allowEpFallback && isNum(ep?.atr) ? Number(ep.atr) : null;
    let cycle = allowEpFallback ? (ep?.cycle || "") : "";
    let upperBand = null;
    let lowerBand = null;
    for (let k = 0; k <= lastIdx; k++) {
      const s = steps[k];
      if (!s) continue;
      // 引擎真实结构优先：steps[].extra.zone（含真实带宽） > decision > 步骤顶层。
      const zRaw = stepExtra(s).zone;
      const z = (zRaw && typeof zRaw === "object" && Object.keys(zRaw).length ? zRaw : s.zone);
      const zoneStep = s.event === "init_zone" || s.event === "rezone";
      let zoneUpper = null;
      let zoneLower = null;
      if (z && typeof z === "object") {
        zoneUpper = positivePrice(z.upper);
        zoneLower = positivePrice(z.lower);
        if (zoneUpper !== null) upper = zoneUpper;
        if (zoneLower !== null) lower = zoneLower;
        const ub = bandPair(z.upper_band);
        const lb = bandPair(z.lower_band);
        if (ub) upperBand = ub;
        else if (zoneStep) upperBand = null;   // rezone 无带宽时清空旧带宽
        if (lb) lowerBand = lb;
        else if (zoneStep) lowerBand = null;
        if (z.cycle) cycle = z.cycle;
      } else if (zoneStep) {
        // 换区事件必须整组替换：没有带宽就清空，绝不能沿用上一区间。
        upperBand = null;
        lowerBand = null;
      }
      const d = s.decision && typeof s.decision === "object" ? s.decision : null;
      const decUpper = positivePrice(d?.upper);
      const decLower = positivePrice(d?.lower);
      // 仅当 extra.zone 对应值缺失/<=0 时才回退到 decision，且同样要求 >0；
      // 绝不让模型返回的 0 覆盖引擎真实区间，导致中线/带宽/标签不一致。
      if (zoneUpper === null && decUpper !== null) upper = decUpper;
      if (zoneLower === null && decLower !== null) lower = decLower;
      if (d?.cycle) cycle = d.cycle;
      // 步骤顶层是最后兜底，同样不得越过有效的 extra.zone / decision。
      const stepUpper = positivePrice(s.upper);
      const stepLower = positivePrice(s.lower);
      if (zoneUpper === null && decUpper === null && stepUpper !== null) upper = stepUpper;
      if (zoneLower === null && decLower === null && stepLower !== null) lower = stepLower;
      if (isNum(s.atr)) atr = Number(s.atr);
      if (!d?.cycle && s.cycle) cycle = s.cycle;
    }
    return { upper, lower, atr, cycle, upper_band: upperBand, lower_band: lowerBand };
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

  function isReverseExitStep(step) {
    if (!step) return false;
    if (stepExtra(step).reverse_exit === true) return true;
    const act = stepAction(step).toLowerCase();
    const side = String(step.decision?.side || step.side || stepExtra(step).side || "").toLowerCase();
    if (side === "sell") return true;
    return act === "reverse_exit";
  }

  function stepActionLabel(step) {
    const act = stepAction(step).toLowerCase();
    if (!act) return "无动作";
    if (isReverseExitStep(step)) {
      if (act === "place_stop") return "反向平仓(突破)";
      if (act === "place_limit") return "反向平仓(限价)";
      return ACT_LABEL[act] || "反向平仓";
    }
    return ACT_LABEL[act] || act;
  }

  // 兼容旧版未单独落盘 event="tp1_partial" 的历史回放局：找出首次进入 half_closed=true 的步骤序号。
  function legacyTp1StepIndex(steps) {
    if (!Array.isArray(steps) || !steps.length) return -1;
    if (steps.some(s => stepAction(s).toLowerCase() === "tp1_partial")) return -1;
    for (let k = 0; k < steps.length; k++) {
      const pos = steps[k]?.position;
      if (pos && pos.half_closed === true) {
        if (isNum(pos.tp1) && isNum(pos.tp2) && Number(pos.tp1) === Number(pos.tp2)) return -1;
        return k;
      }
    }
    return -1;
  }

  // 严格因果的当前仓位快照（仅使用当前步骤 position/pending 与当前棒收盘价，绝不读取未来字段）。
  function computePositionSnapshot(step, bar) {
    const act = stepAction(step).toLowerCase();
    const pos = step?.position && typeof step.position === "object" && isNum(step.position.entry)
      ? step.position : null;
    const order = step?.pending && typeof step.pending === "object" && isNum(step.pending.entry)
      ? step.pending : null;
    const isAutoExit = act === "auto_exit";
    const curPrice = isNum(step?.bar?.[3]) ? Number(step.bar[3])
      : (isNum(step?.close) ? Number(step.close) : (isNum(bar?.c) ? Number(bar.c) : null));
    const exitPx = isAutoExit && isNum(stepExtra(step).exit) ? Number(stepExtra(step).exit) : null;
    const exitOutcome = isAutoExit ? String(stepExtra(step).outcome || "") : "";

    const hasPos = Boolean(pos) && !isAutoExit;
    const halfClosed = Boolean(pos?.half_closed);
    const hasReverseOrder = Boolean(hasPos && order && pos && order.side && order.side !== pos.side);
    const hasOpenOrder = Boolean(!hasPos && !isAutoExit && order);

    let mode = "flat";
    let remainingPct = 0;
    let closedPct = 0;
    if (isAutoExit) {
      mode = "closed";
      remainingPct = 0;
      closedPct = 100;
    } else if (hasPos) {
      mode = halfClosed ? "half" : "full";
      remainingPct = halfClosed ? 50 : 100;
      closedPct = halfClosed ? 50 : 0;
    } else if (hasOpenOrder) {
      mode = "pending";
    }

    const activeObj = pos || (hasOpenOrder ? order : null);
    const entry = activeObj && isNum(activeObj.entry) ? Number(activeObj.entry) : null;
    const sl = activeObj && isNum(activeObj.sl) ? Number(activeObj.sl) : null;
    const tp1 = activeObj && isNum(activeObj.tp1) ? Number(activeObj.tp1) : null;
    const tp2 = activeObj && isNum(activeObj.tp2) ? Number(activeObj.tp2) : null;
    const tp1ExitPx = pos && isNum(pos.tp1_exit_px) ? Number(pos.tp1_exit_px)
      : (halfClosed && isNum(tp1) ? tp1 : null);
    const risk = pos && isNum(pos.initial_risk) && Number(pos.initial_risk) > 0
      ? Number(pos.initial_risk)
      : (entry !== null && sl !== null && Math.abs(entry - sl) > 0 ? Math.abs(entry - sl) : null);
    const realizedR = pos && isNum(pos.realized_R) ? Number(pos.realized_R) : 0;
    const side = String(activeObj?.side || "buy").toLowerCase();
    const refPx = isAutoExit && exitPx !== null ? exitPx : curPrice;

    let legR = null;
    let remFloatR = null;
    let combinedR = null;
    let stopFloorR = null;
    let pctChange = null;
    if (pos && entry !== null && risk !== null && risk > 0) {
      const remWeight = halfClosed ? 0.5 : 1.0;
      stopFloorR = realizedR - remWeight;
      if (refPx !== null) {
        legR = side === "buy" ? (refPx - entry) / risk : (entry - refPx) / risk;
        remFloatR = remWeight * legR;
        combinedR = realizedR + remFloatR;
        if (entry > 0) pctChange = (side === "buy" ? (refPx - entry) : (entry - refPx)) / entry * 100;
      }
    }
    const rr1 = entry !== null && sl !== null && tp1 !== null && Math.abs(entry - sl) > 0
      ? Math.abs(tp1 - entry) / Math.abs(entry - sl) : null;

    return {
      mode, remainingPct, closedPct, hasPos, halfClosed,
      hasOpenOrder, hasReverseOrder, isAutoExit,
      pos, order, side,
      t1Locked: hasPos ? stepT1Locked(step, bar) : false,
      entry, sl, tp1, tp2, tp1ExitPx, risk, curPrice,
      exitPx, exitOutcome,
      realizedR, legR, remFloatR, combinedR, stopFloorR, pctChange, rr1,
    };
  }

  /* ---------------- 渲染主图 & 副图 ---------------- */
  function renderCharts() {
    const ep = state.episode;
    const empty = $("emptyState");
    const isLivePending = Boolean(ep?.meta?.live && !(epChart(ep).bars_60m || []).length);
    if (!ep || isLivePending) {
      empty.hidden = false;
      const h3 = empty.querySelector("h3");
      const pEl = empty.querySelector("p");
      const btn = $("emptyRunBtn");
      if (isLivePending) {
        if (h3) h3.textContent = state.liveJob?.stage_label || "AI 正在实时选股与加载行情...";
        if (pEl) pEl.textContent = `${ep.episode_id || ""} · 选股日 ${fmtDate(ep.meta?.as_of_date)} · 右侧「选股」面板已实时展示候选股池，60m/1d 行情就绪后将自动绘制。`;
        if (btn) btn.hidden = true;
      } else {
        if (h3) h3.textContent = "尚未加载 A 股回放局";
        if (pEl) pEl.textContent = "点击右上角「运行回测」快速生成训练局（支持 AI 实盘决策与 Dummy 演练模式），或从下拉框切换历史局。";
        if (btn) btn.hidden = false;
      }
      mainCandle.setData([]);
      mainEma.setData([]);
      mainCandle.setMarkers([]);
      subCandle.setData([]);
      subEma.setData([]);
      subVol.setData([]);
      clearPriceLines();
      $("chartStockLabel").textContent = isLivePending
        ? `[LIVE] ${ep.episode_id || ""} · ${ep.meta?.alias || ""} ${ep.meta?.name || "AI选股中"}`.trim()
        : "未选择回放局";
      $("chartStepMeta").textContent = isLivePending ? (state.liveJob?.stage_label || "LIVE") : "—";
      drawOverlays();
      return;
    }
    empty.hidden = true;

    const bars60 = getBars60m();
    const bars1d = getBars1d();
    const curStep = getCurrentStep();
    const curBarIdx = currentCursorBarIndex(curStep);
    const curBar = bars60[curBarIdx] || bars60[bars60.length - 1];
    const curCloseT = isNum(curBar?.close_t ?? curBar?.t) ? Number(curBar.close_t ?? curBar.t) : null;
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
    })).filter(b => isNum(b.time) && [b.open, b.high, b.low, b.close].every(isNum));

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
    const legacyTp1Idx = legacyTp1StepIndex(steps);
    for (let k = 0; k < steps.length; k++) {
      const s = steps[k];
      const bi = stepBarIndex(s);
      // P1-14：逐步因果模式下，同一根 K 线上的后续步骤（如 filled 之后的 auto_exit）
      // 也必须等用户步进到它才出现，否则等于提前泄露未来事件。
      if (!fullPath && (k > state.stepIdx || bi > curBarIdx)) continue;
      const t = barTimeAt(bars60, bi);
      if (!t) continue;
      if (k === legacyTp1Idx) {
        markers.push({
          time: t,
          position: "aboveBar",
          color: EV_COLOR.tp1_partial,
          shape: "arrowDown",
          text: "TP1平50%",
        });
      }
      const evs = extractEvents(s);
      for (const ev of evs) {
        const key = String(ev).toLowerCase();
        if (["place_limit", "place_stop", "buy", "sell", "exit", "reverse_exit", "filled", "tp1_partial", "auto_exit", "close", "cancel", "order_invalidated"].includes(key)) {
          const isRev = isReverseExitStep(s);
          const isBuy = !isRev && ["place_limit", "place_stop", "buy", "filled"].includes(key);
          const color = isRev ? EV_COLOR.reverse_exit : (EV_COLOR[key] || p.accent);
          const label = key === "tp1_partial"
            ? "TP1平50%"
            : (isRev
              ? (key === "sell" || key === "exit" ? "卖出" : "反向平仓单")
              : (ACT_LABEL[key] || ev));
          markers.push({
            time: t,
            position: isBuy ? "belowBar" : "aboveBar",
            color,
            shape: isBuy ? "arrowUp" : "arrowDown",
            text: label,
          });
          // 遍历全部事件：同一根 K 线上的反向平仓/成交/TP1 都要保留。
        }
      }
    }
    markers.sort((a, b) => a.time - b.time);
    mainCandle.setMarkers(markers);

    // 价位虚线：区分持仓(全仓/半仓) vs 开仓挂单 vs 反向平仓触发单 vs 已平仓
    clearPriceLines();
    const snap = computePositionSnapshot(curStep, curBar);
    const addLine = (rawPrice, title, color, style = LW.LineStyle.Dashed) => {
      const pr = scalePrice(rawPrice);
      if (!isNum(pr)) return;
      activePriceLines.push(mainCandle.createPriceLine({
        price: pr, color, lineWidth: 1.5, lineStyle: style,
        axisLabelVisible: true, title,
      }));
    };
    if (snap.hasPos) {
      addLine(snap.entry, snap.halfClosed ? "入场(剩50%)" : "入场(100%)", p.entry, LW.LineStyle.Solid);
      addLine(snap.sl, "止损 SL(锁)", p.sl, LW.LineStyle.Dashed);
      if (snap.halfClosed) {
        addLine(snap.tp1ExitPx ?? snap.tp1, "TP1 ✓已平50%", "rgba(74, 222, 128, 0.55)", LW.LineStyle.Dotted);
        addLine(snap.tp2, "TP2(剩50%)", p.tp, LW.LineStyle.Dashed);
      } else {
        addLine(snap.tp1, "TP1(平50%)", p.tp, LW.LineStyle.Dashed);
        if (isNum(snap.tp2) && snap.tp2 !== snap.tp1) addLine(snap.tp2, "TP2(剩50%)", p.tp, LW.LineStyle.Dotted);
      }
      if (snap.hasReverseOrder && isNum(snap.order?.entry)) {
        const revLbl = snap.order.kind === "stop" ? "反向平仓(突破)" : "反向平仓(限价)";
        addLine(snap.order.entry, revLbl, EV_COLOR.reverse_exit, LW.LineStyle.Dashed);
      }
    } else if (snap.hasOpenOrder) {
      const ordLbl = snap.order.kind === "stop" ? "突破挂单" : "限价挂单";
      addLine(snap.entry, ordLbl, EV_COLOR.order, LW.LineStyle.Dashed);
      addLine(snap.sl, "计划止损", p.sl, LW.LineStyle.Dotted);
      addLine(snap.tp1, "计划TP1", p.tp, LW.LineStyle.Dotted);
      if (isNum(snap.tp2) && snap.tp2 !== snap.tp1) addLine(snap.tp2, "计划TP2", p.tp, LW.LineStyle.Dotted);
    } else if (snap.isAutoExit) {
      if (isNum(snap.entry)) addLine(snap.entry, "入场", "rgba(56, 189, 248, 0.45)", LW.LineStyle.Dotted);
      if (snap.halfClosed && isNum(snap.tp1ExitPx ?? snap.tp1)) {
        addLine(snap.tp1ExitPx ?? snap.tp1, "TP1 ✓已平50%", "rgba(74, 222, 128, 0.45)", LW.LineStyle.Dotted);
      }
      if (isNum(snap.exitPx)) addLine(snap.exitPx, `出场·${snap.exitOutcome || "平仓"}`, EV_COLOR.auto_exit, LW.LineStyle.Solid);
    }

    // 副图：1d 日线大周期（严格过滤 close_t <= 当前60m close_t） vs 60m成交量
    const isDaily = state.subMode === "1d";
    $("subChartTag").textContent = isDaily ? "1d" : "VOL";
    $("subChartTitle").textContent = isDaily ? "日线大周期（零未来截断）" : "60m 成交量";
    subCandle.applyOptions({ visible: isDaily });
    subEma.applyOptions({ visible: isDaily });
    subVol.applyOptions({ visible: !isDaily });

    if (isDaily) {
      const safe1d = (!bars60.length || curCloseT === null) ? [] : bars1d.filter(b => {
        const rawCt = b.close_t ?? b.t;
        if (!isNum(b.t) || !isNum(rawCt)) return false;
        return Number(rawCt) <= curCloseT;
      });
      $("subSafeChip").textContent = `已收盘 ${safe1d.length} / ${bars1d.length} 根 · 零未来函数`;
      subVol.setData([]);
      subCandle.setData(safe1d.map(b => ({
        time: Number(b.t),
        open: scalePrice(b.o),
        high: scalePrice(b.h),
        low: scalePrice(b.l),
        close: scalePrice(b.c),
      })).filter(b => isNum(b.time) && [b.open, b.high, b.low, b.close].every(isNum)));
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

    // P2：因果视口跟随当前决策棒；用户手动拖动/缩放后暂停，切局重置。
    if (!fullPath && state.viewportAutoFollow && bars60.length) {
      const from = Math.max(0, curBarIdx - 55);
      const to = Math.min(bars60.length - 1, curBarIdx + 6);
      try {
        mainChart.timeScale().setVisibleLogicalRange({ from, to: Math.max(from + 1, to) });
      } catch (_) {}
    }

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
    // 右侧价格轴宽度随品种/字号变化，硬编码 56 会把遮罩画进价格轴。
    const priceScaleWidth = (() => {
      try {
        const w = Number(mainChart.priceScale("right").width());
        return isNum(w) && w > 0 ? w : 56;
      } catch (_) {
        return 56;
      }
    })();
    const chartRight = Math.max(0, rect.width - priceScaleWidth);

    const ep = state.episode;
    if (!ep) return;
    const bars60 = getBars60m();
    if (!bars60.length) return;
    const p = palette();
    const curStep = getCurrentStep();
    const curBarIdx = currentCursorBarIndex(curStep);
    const zone = stepZoneState(state.stepIdx);
    const atr = zone.atr || Math.abs((zone.upper || 0) - (zone.lower || 0)) * 0.1 || 0;
    const halfBand = atr * 0.35;

    // 1. 支撑/阻力带
    const drawBand = (centerRaw, color, label, band = null) => {
      const hasBand = Array.isArray(band) && band.length >= 2 && isNum(band[0]) && isNum(band[1]);
      if (!isNum(centerRaw) && !hasBand) return;
      const center = isNum(centerRaw) ? Number(centerRaw) : (Number(band[0]) + Number(band[1])) / 2;
      const topPrice = scalePrice(hasBand ? Number(band[1]) : center + halfBand);
      const botPrice = scalePrice(hasBand ? Number(band[0]) : center - halfBand);
      const midPrice = scalePrice(center);
      const y1 = mainCandle.priceToCoordinate(topPrice);
      const y2 = mainCandle.priceToCoordinate(botPrice);
      const ym = mainCandle.priceToCoordinate(midPrice);
      if (ym === null) return;
      const top = y1 !== null && y2 !== null ? Math.min(y1, y2) : ym - 6;
      const h = y1 !== null && y2 !== null ? Math.max(4, Math.abs(y2 - y1)) : 12;
      ctx.fillStyle = hexAlpha(color, 0.11);
      ctx.fillRect(0, top, chartRight, h);
      ctx.strokeStyle = hexAlpha(color, 0.52);
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, ym);
      ctx.lineTo(chartRight, ym);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = hexAlpha(color, 0.9);
      ctx.font = "600 10px JetBrains Mono, monospace";
      ctx.fillText(`${label} ${fmtPrice(center)}`, 8, Math.max(12, ym - 4));
    };
    // 优先使用引擎真实 upper_band/lower_band，缺失时才按 ATR 估算带宽。
    drawBand(zone.upper, p.res, "阻力", zone.upper_band);
    drawBand(zone.lower, p.sup, "支撑", zone.lower_band);

    // 2. 未来K线暗化遮罩 + 当前决策分隔线
    const curT = barTimeAt(bars60, curBarIdx);
    const curX = curT !== null ? mainChart.timeScale().timeToCoordinate(curT) : null;
    if (isFullPathMode() && curX !== null && curBarIdx < bars60.length - 1) {
      const rightEdge = chartRight;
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
    const legacyTp1Idx = legacyTp1StepIndex(steps);
    for (let k = 0; k < steps.length; k++) {
      const s = steps[k];
      const act = stepAction(s).toLowerCase();
      const isLegacyTp1 = k === legacyTp1Idx;
      if (!isLegacyTp1 && !["place_limit", "place_stop", "cancel", "filled", "tp1_partial", "auto_exit", "close", "sell", "exit", "reverse_exit", "order_invalidated"].includes(act)) continue;
      const bi = stepBarIndex(s);
      // P1-14：逐步因果模式下，同棒/未来事件竖线在用户走到该步之前绝不渲染。
      if (!fullPath && (k > state.stepIdx || bi > curBarIdx)) continue;
      const t = barTimeAt(bars60, bi);
      const x = t !== null ? mainChart.timeScale().timeToCoordinate(t) : null;
      if (x === null || x < 0 || x > chartRight) continue;
      const evCol = isLegacyTp1 ? EV_COLOR.tp1_partial
        : (isReverseExitStep(s) ? EV_COLOR.reverse_exit : (EV_COLOR[act] || "#5eead4"));
      ctx.strokeStyle = hexAlpha(evCol, k <= state.stepIdx ? 0.55 : 0.22);
      ctx.lineWidth = (act === "tp1_partial" || isLegacyTp1) ? 1.4 : 1;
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
    const bi = currentCursorBarIndex(s);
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
    state.showStepPostHoc = false;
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
    const bi = currentCursorBarIndex(s);
    const bar = bars[bi] || {};

    const tPlusOneLocked = stepT1Locked(s, bar);
    const limitUp = isLimitUpBar(bar, s);
    const limitDown = isLimitDownBar(bar, s);
    const actLower = act.toLowerCase();
    const snap = computePositionSnapshot(s, bar);
    const isRev = isReverseExitStep(s);
    const phase = s.phase || s.stage || (actLower === "tp1_partial" ? "自动半仓止盈" : (state.stepIdx === 0 ? "开局定区" : "逐棒推演"));
    const cyc = zone.cycle || ep.cycle || "—";
    const cycColor = CYCLE_COLOR[cyc] || "#5eead4";
    const reason = s.reason || s.decision?.reason || "暂无决策理由。";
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

    const posBadgeHtml = snap.mode === "half"
      ? `<span class="badge tp1">持仓 50% · TP1已止盈</span>`
      : snap.mode === "full"
      ? `<span class="badge info">持仓 100%</span>`
      : snap.mode === "pending"
      ? `<span class="badge purple">挂单待成交 (0%)</span>`
      : snap.mode === "closed"
      ? `<span class="badge warn">已平仓 (0%)</span>`
      : `<span class="badge">空仓 (0%)</span>`;
    const t1BadgeHtml = snap.hasPos
      ? `<span class="badge ${tPlusOneLocked ? "warn" : "ok"}">${tPlusOneLocked ? "T+1 锁仓中" : "T+1 已解锁"}</span>`
      : "";
    const actBadgeCls = actLower === "tp1_partial" ? "tp1" : (isRev ? "rev" : "accent");

    // 本步动作的结构化价位摘要（开仓挂单 / 反向平仓 / 延伸止盈 / 成交 / TP1平半仓 / 自动出场）
    const dec = s.decision || {};
    let actionDetailHtml = "";
    if (actLower === "tp1_partial") {
      actionDetailHtml = `
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">TP1 平半仓价</span><span class="kv-v txt-up">${fmtPrice(s.exit ?? snap.tp1ExitPx ?? snap.tp1)}</span></div>
          <div class="kv"><span class="kv-k">本笔锁定收益</span><span class="kv-v txt-up">${fxs(s.realized_R ?? snap.realizedR, 3)}R</span></div>
          <div class="kv"><span class="kv-k">剩余仓位</span><span class="kv-v">50% (保留原SL ${fmtPrice(s.sl ?? snap.sl)})</span></div>
          <div class="kv"><span class="kv-k">剩余目标 TP2</span><span class="kv-v txt-up">${fmtPrice(s.tp2 ?? snap.tp2)}</span></div>
        </div>`;
    } else if (isRev && isNum(dec.entry) && Number(dec.entry) > 0) {
      actionDetailHtml = `
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">反向平仓触发价</span><span class="kv-v" style="color:#fdba74;">${fmtPrice(dec.entry)}</span></div>
          <div class="kv"><span class="kv-k">触发类型</span><span class="kv-v">${actLower === "place_stop" ? "突破平仓 (仅平仓不开空)" : "限价平仓 (仅平仓不开空)"}</span></div>
        </div>`;
    } else if ((actLower === "place_stop" || actLower === "place_limit") && isNum(dec.entry) && Number(dec.entry) > 0) {
      const rrTxt = isNum(dec.sl) && isNum(dec.tp1) && Math.abs(Number(dec.entry) - Number(dec.sl)) > 0
        ? (Math.abs(Number(dec.tp1) - Number(dec.entry)) / Math.abs(Number(dec.entry) - Number(dec.sl))).toFixed(2)
        : "—";
      actionDetailHtml = `
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">挂单触发价</span><span class="kv-v">${fmtPrice(dec.entry)}</span></div>
          <div class="kv"><span class="kv-k">止损 SL (TP1 RR=${rrTxt})</span><span class="kv-v txt-down">${fmtPrice(dec.sl)}</span></div>
          <div class="kv"><span class="kv-k">TP1 (平50%)</span><span class="kv-v txt-up">${fmtPrice(dec.tp1)}</span></div>
          <div class="kv"><span class="kv-k">TP2 (剩50%)</span><span class="kv-v txt-up">${fmtPrice(dec.tp2)}</span></div>
        </div>`;
    } else if (actLower === "modify" && (Number(dec.tp1) > 0 || Number(dec.tp2) > 0)) {
      actionDetailHtml = `
        <div class="kv-grid">
          ${Number(dec.tp1) > 0 ? `<div class="kv"><span class="kv-k">新 TP1</span><span class="kv-v txt-up">${fmtPrice(dec.tp1)}</span></div>` : ""}
          ${Number(dec.tp2) > 0 ? `<div class="kv"><span class="kv-k">新 TP2</span><span class="kv-v txt-up">${fmtPrice(dec.tp2)}</span></div>` : ""}
          <div class="kv"><span class="kv-k">剩余仓位 / 止损</span><span class="kv-v">${snap.remainingPct}% · SL ${fmtPrice(snap.sl)}</span></div>
        </div>`;
    } else if (actLower === "filled") {
      actionDetailHtml = `
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">实际成交价</span><span class="kv-v">${fmtPrice(stepExtra(s).filled_at ?? snap.entry)}</span></div>
          <div class="kv"><span class="kv-k">建仓仓位</span><span class="kv-v">100% 全仓 · T+1锁仓</span></div>
        </div>`;
    } else if (actLower === "auto_exit") {
      actionDetailHtml = `
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">平仓价 (${esc(snap.exitOutcome || "出场")})</span><span class="kv-v">${fmtPrice(snap.exitPx)}</span></div>
          <div class="kv"><span class="kv-k">平仓前仓位</span><span class="kv-v">${snap.halfClosed ? "剩余50% (含TP1已平半仓)" : "全仓100%"}</span></div>
        </div>`;
    }

    // 执行/出场末步态：filled_at / exit / outcome / realized_R / half_closed 原样展示。
    const extra = stepExtra(s);
    const exitRaw = extra.exit ?? s.exit;
    const exitVal = exitRaw && typeof exitRaw === "object"
      ? (exitRaw.price ?? exitRaw.px ?? exitRaw.entry ?? null)
      : exitRaw;
    const execOutcome = s.outcome || extra.outcome
      || (exitRaw && typeof exitRaw === "object" ? exitRaw.outcome : "") || "";
    const realizedR = s.realized_R ?? extra.realized_R
      ?? ((snap.halfClosed || snap.isAutoExit || snap.mode === "closed") ? snap.realizedR : null);
    const halfClosed = extra.half_closed ?? s.half_closed ?? snap.halfClosed;
    const filledAt = extra.filled_at ?? s.filled_at ?? (actLower === "filled" ? snap.entry : null);
    const hasExec = [filledAt, exitVal, execOutcome, realizedR, halfClosed]
      .some(v => v !== null && v !== undefined && v !== "");
    const execHtml = hasExec ? `
      <div class="kv-grid kv-grid-3">
        <div class="kv"><span class="kv-k">成交价 filled_at</span><span class="kv-v">${fmtPrice(filledAt)}</span></div>
        <div class="kv"><span class="kv-k">出场价 exit</span><span class="kv-v">${fmtPrice(exitVal)}</span></div>
        <div class="kv"><span class="kv-k">结局 outcome</span><span class="kv-v">${esc(execOutcome || "—")}</span></div>
        <div class="kv"><span class="kv-k">已实现 realized_R</span><span class="kv-v ${isNum(realizedR) ? (Number(realizedR) >= 0 ? "up" : "down") : ""}">${isNum(realizedR) ? `${fxs(realizedR, 3)}R` : "—"}</span></div>
        <div class="kv"><span class="kv-k">半仓 half_closed</span><span class="kv-v">${halfClosed === true ? "是 · 已平50%" : (halfClosed === false ? "否" : "—")}</span></div>
      </div>` : "";

    box.innerHTML = `
      <div class="card">
        <div class="card-title">
          <span>第 ${state.stepIdx + 1} / ${getSteps().length} 步</span>
          <span class="badge" style="color:${esc(cycColor)};border-color:${esc(cycColor)}66;">${esc(cyc)}</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <span class="badge info">${esc(phase)}</span>
          <span class="badge ${actBadgeCls}">${esc(stepActionLabel(s))}</span>
          ${posBadgeHtml}
          ${t1BadgeHtml}
          ${limitUp ? `<span class="badge up">涨停板</span>` : ""}
          ${limitDown ? `<span class="badge down">跌停板</span>` : ""}
        </div>
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">脱敏时间 (AI视角)</span><span class="kv-v">${esc(s.rel_label || bar.rel_label || "—")}</span></div>
          <div class="kv"><span class="kv-k">真实交易日</span><span class="kv-v">${fmtDate(s.trade_date || bar.trade_date)}</span></div>
          <div class="kv"><span class="kv-k">当棒收盘 (${state.priceMode === "norm" ? "100基准" : "¥"})</span><span class="kv-v">${fmtPrice(s.bar?.[3] ?? s.close ?? bar.c)}</span></div>
          <div class="kv"><span class="kv-k">EMA20</span><span class="kv-v">${fmtPrice(bar.ema20)}</span></div>
        </div>
        ${actionDetailHtml}
        ${execHtml}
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

      <div class="card">
        <div class="card-title">
          <span>本步反事实 / reaction（显式查看）</span>
          <button type="button" id="stepPostHocBtn" class="pill-btn">${state.showStepPostHoc ? "隐藏本步事后信息" : "查看本步事后信息"}</button>
        </div>
        ${state.showStepPostHoc ? `
          <div class="kv-grid kv-grid-3">
            <div class="kv"><span class="kv-k">反事实 ΔR</span><span class="kv-v">${fxs(cfDelta, 3)}R</span></div>
            <div class="kv"><span class="kv-k">动作 action_R</span><span class="kv-v">${fxs(cfAction, 3)}R</span></div>
            <div class="kv"><span class="kv-k">不动 hold_R</span><span class="kv-v">${fxs(cfHold, 3)}R</span></div>
            <div class="kv"><span class="kv-k">下一棒收盘变化</span><span class="kv-v">${fmtDelta(reaction?.next_close_change, 3)}</span></div>
            <div class="kv"><span class="kv-k">下一棒最高变化</span><span class="kv-v">${fmtDelta(reaction?.next_high_change, 3)}</span></div>
            <div class="kv"><span class="kv-k">下一棒最低变化</span><span class="kv-v">${fmtDelta(reaction?.next_low_change, 3)}</span></div>
          </div>
          ${reactionTxt ? `<div class="reason-box" style="font-size:11.5px;">${esc(reactionTxt)}</div>` : ""}
        ` : `<div class="hint-empty" style="padding:10px;">逐步因果默认隐藏。点击「查看本步事后信息」可显式查看当前已到达步骤 #${state.stepIdx + 1} 的反事实与下一棒反馈，无需切换全路径。</div>`}
      </div>
    `;
    box.querySelector("#stepPostHocBtn")?.addEventListener("click", () => {
      state.showStepPostHoc = !state.showStepPostHoc;
      renderDecisionTab();
    });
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
    const bi = currentCursorBarIndex(s);
    const bar = bars[bi] || {};
    const fullPath = isFullPathMode();
    // P1-14：逐步因果模式下，未到末步不得展示整局结局、R 拆分与 Triple-Barrier 事后标签。
    const showPostHoc = revealPostHoc();
    const posState = stepPositionState(s, fullPath);
    const snap = computePositionSnapshot(s, bar);
    const labels = ep.meta?.labels || {};
    const costBreakdown = ep.meta?.cost_breakdown || s.cost_breakdown || null;

    const curPrice = s.bar?.[3] ?? s.close ?? bar.c ?? null;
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

    const statusBadgeHtml = snap.mode === "half"
      ? `<span class="badge tp1">持仓中 · 剩半仓 50%</span>`
      : snap.mode === "full"
      ? `<span class="badge info">持仓中 · 全仓 100%</span>`
      : snap.mode === "pending"
      ? `<span class="badge purple">挂单待成交 · 0%</span>`
      : snap.mode === "closed"
      ? `<span class="badge warn">已平仓 · 0%</span>`
      : `<span class="badge">空仓 · 0%</span>`;
    const lockBadgeHtml = snap.hasPos
      ? `<span class="badge ${t1Locked ? "warn" : "ok"}">${t1Locked ? "T+1锁仓" : "T+1已解锁"}</span>`
      : "";
    const terminalStatus = String(ep.terminal_status || ep.meta?.terminal_status || "");
    const terminalBadgeHtml = showPostHoc && terminalStatus
      ? (terminalStatus === "open_unsellable"
        ? `<span class="badge warn">终态 · 持仓不可卖</span>`
        : terminalStatus === "unfilled"
        ? `<span class="badge">终态 · 未成交</span>`
        : terminalStatus === "exited"
        ? `<span class="badge info">终态 · 已出场</span>`
        : "")
      : "";

    // 仓位比例可视化条（0% / 50%+50% / 100%）
    let sizeBarInner = "";
    let sizeDesc = "当前无持仓、无挂单";
    if (snap.mode === "full") {
      sizeBarInner = `<div class="pos-seg-active" style="width:100%"></div>`;
      sizeDesc = `100% 满仓持有中 · 等待 TP1 ${fmtPrice(snap.tp1)} 平半仓`;
    } else if (snap.mode === "half") {
      sizeBarInner = `<div class="pos-seg-realized" style="width:50%"></div><div class="pos-seg-active" style="width:50%"></div>`;
      sizeDesc = `TP1 已平 50% @ ${fmtPrice(snap.tp1ExitPx ?? snap.tp1)} (${fxs(snap.realizedR, 2)}R) · 剩余 50% 博 TP2 ${fmtPrice(snap.tp2)}`;
    } else if (snap.mode === "pending") {
      sizeBarInner = `<div class="pos-seg-pending" style="width:100%"></div>`;
      sizeDesc = `挂单中 (${snap.order?.kind === "stop" ? "突破买单" : "限价买单"} @ ${fmtPrice(snap.entry)}) · 尚未成交`;
    } else if (snap.mode === "closed") {
      sizeBarInner = `<div class="pos-seg-realized" style="width:100%;opacity:0.45"></div>`;
      sizeDesc = `已平仓 (${esc(snap.exitOutcome || "自动出场")} @ ${fmtPrice(snap.exitPx)})${snap.halfClosed ? " · 含TP1先平50%" : ""}`;
    }

    // 价格位置轨道（SL — 入场 — TP1 — TP2，仅在持仓或挂单时显示）
    let trackHtml = "";
    if ((snap.hasPos || snap.hasOpenOrder) && isNum(snap.sl) && isNum(snap.entry) && isNum(snap.tp1)) {
      const pts = [snap.sl, snap.entry, snap.tp1];
      if (isNum(snap.tp2)) pts.push(snap.tp2);
      if (isNum(curPrice)) pts.push(Number(curPrice));
      if (snap.hasReverseOrder && isNum(snap.order?.entry)) pts.push(Number(snap.order.entry));
      const lo = Math.min(...pts);
      const hi = Math.max(...pts);
      const span = hi - lo || 1;
      const pctPos = v => Math.max(3, Math.min(97, ((Number(v) - lo) / span) * 100)).toFixed(1);
      const pCol = palette();
      trackHtml = `
        <div class="pos-track-wrap">
          <div class="pos-track-bar">
            <span class="pos-tick" style="left:${pctPos(snap.sl)}%;color:${pCol.sl};">SL</span>
            <span class="pos-tick" style="left:${pctPos(snap.entry)}%;color:${pCol.entry};">入场</span>
            <span class="pos-tick" style="left:${pctPos(snap.tp1ExitPx ?? snap.tp1)}%;color:${pCol.tp};">${snap.halfClosed ? "TP1✓" : "TP1"}</span>
            ${isNum(snap.tp2) && snap.tp2 !== snap.tp1 ? `<span class="pos-tick" style="left:${pctPos(snap.tp2)}%;color:${pCol.tp};">TP2</span>` : ""}
            ${snap.hasReverseOrder && isNum(snap.order?.entry) ? `<span class="pos-tick" style="left:${pctPos(snap.order.entry)}%;color:#fb923c;">反平</span>` : ""}
            ${isNum(curPrice) ? `<span class="pos-needle" style="left:${pctPos(curPrice)}%;"></span><span class="pos-needle-lbl" style="left:${pctPos(curPrice)}%;">现 ${fmtPrice(curPrice)}</span>` : ""}
          </div>
        </div>
      `;
    }

    // 实时因果盈亏拆解（持仓中或刚平仓，绝不泄露未来）
    const rCls = v => isNum(v) ? (Number(v) >= 0 ? "up" : "down") : "";
    const causalPnlHtml = (snap.hasPos || snap.isAutoExit) ? `
      <div class="kv-grid kv-grid-3">
        <div class="kv"><span class="kv-k">TP1 已落袋(50%)</span><span class="kv-v ${snap.halfClosed ? rCls(snap.realizedR) : ""}">${snap.halfClosed ? `${fxs(snap.realizedR, 3)}R` : "未触发"}</span></div>
        <div class="kv"><span class="kv-k">${snap.halfClosed ? "剩半仓浮盈(50%)" : "整仓浮盈(100%)"}</span><span class="kv-v ${rCls(snap.remFloatR)}">${snap.remFloatR !== null ? `${fxs(snap.remFloatR, 3)}R` : "—"}${snap.pctChange !== null ? ` (${pct(snap.pctChange, 1)})` : ""}</span></div>
        <div class="kv"><span class="kv-k">当前合并估算毛R</span><span class="kv-v ${rCls(snap.combinedR)}">${snap.combinedR !== null ? `${fxs(snap.combinedR, 3)}R` : "—"}</span></div>
        <div class="kv"><span class="kv-k">TP1 实际平仓价</span><span class="kv-v txt-up">${snap.halfClosed ? fmtPrice(snap.tp1ExitPx ?? snap.tp1) : "—"}</span></div>
        <div class="kv"><span class="kv-k">初始 1R 风险</span><span class="kv-v">${fmtDelta(snap.risk)}</span></div>
        <div class="kv"><span class="kv-k">触原止损保底毛R</span><span class="kv-v ${rCls(snap.stopFloorR)}">${snap.stopFloorR !== null ? `${fxs(snap.stopFloorR, 2)}R` : "—"}</span></div>
      </div>
    ` : "";

    // 挂单 / 反向平仓触发单详情
    let orderBoxHtml = "";
    if (snap.hasOpenOrder && snap.order) {
      const dist = isNum(curPrice) && isNum(snap.order.entry) ? Number(snap.order.entry) - Number(curPrice) : null;
      orderBoxHtml = `
        <div class="pos-order-box">
          <div class="card-title">
            <span>待成交开仓挂单</span>
            <span class="badge purple">${snap.order.kind === "stop" ? "突破买单" : "限价买单"}</span>
          </div>
          <div class="kv-grid kv-grid-3">
            <div class="kv"><span class="kv-k">挂单价</span><span class="kv-v">${fmtPrice(snap.order.entry)}</span></div>
            <div class="kv"><span class="kv-k">距现价</span><span class="kv-v">${dist !== null ? `${dist >= 0 ? "+" : ""}${fmtDelta(dist)}` : "—"}</span></div>
            <div class="kv"><span class="kv-k">计划 TP1 RR</span><span class="kv-v">${snap.rr1 !== null ? `${snap.rr1.toFixed(2)}R` : "—"}</span></div>
          </div>
        </div>
      `;
    } else if (snap.hasReverseOrder && snap.order) {
      orderBoxHtml = `
        <div class="pos-order-box rev">
          <div class="card-title">
            <span>反向平仓触发单 (仅平仓不开空)</span>
            <span class="badge rev">${snap.order.kind === "stop" ? "突破触发" : "限价触发"}</span>
          </div>
          <div class="kv-grid">
            <div class="kv"><span class="kv-k">平仓触发价</span><span class="kv-v" style="color:#fdba74;">${fmtPrice(snap.order.entry)}</span></div>
            <div class="kv"><span class="kv-k">平仓对象</span><span class="kv-v">剩余 ${snap.remainingPct}% 仓位</span></div>
          </div>
        </div>
      `;
    }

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
          <div style="display:flex;gap:5px;align-items:center;">${statusBadgeHtml}${terminalBadgeHtml}${lockBadgeHtml}</div>
        </div>
        <div class="pos-size-wrap">
          <div class="pos-size-head">
            <span style="color:var(--muted);">剩余仓位</span>
            <strong class="mono" style="color:${snap.mode === "half" ? "#4ade80" : (snap.mode === "full" ? "#7dd3fc" : "var(--text)")};">${snap.remainingPct}% ${snap.halfClosed ? "(已平50%)" : (snap.mode === "full" ? "(全仓)" : "")}</strong>
          </div>
          <div class="pos-size-bar">${sizeBarInner}</div>
          <div class="pos-size-legend"><span>${sizeDesc}</span></div>
        </div>
        ${trackHtml}
        ${causalPnlHtml}
        ${orderBoxHtml}
        <div class="kv-grid">
          <div class="kv"><span class="kv-k">${snap.hasOpenOrder ? "挂单触发价" : (snap.isAutoExit || snap.mode === "closed" ? "已出场 · 入场价" : "入场价")} (${state.priceMode === "norm" ? "100基准" : "¥"})</span><span class="kv-v">${fmtPrice(entryPrice)}</span></div>
          <div class="kv"><span class="kv-k">当前价 (${state.priceMode === "norm" ? "100基准" : "¥"})</span><span class="kv-v">${fmtPrice(curPrice)}</span></div>
          <div class="kv"><span class="kv-k">止损 SL (锁定)</span><span class="kv-v txt-down">${fmtPrice(posState.sl)}</span></div>
          <div class="kv"><span class="kv-k">止盈 TP1${snap.halfClosed ? "✓" : ""} / TP2</span><span class="kv-v txt-up">${fmtPrice(posState.tp1)} / ${fmtPrice(posState.tp2)}</span></div>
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
    const legacyTp1Idx = legacyTp1StepIndex(steps);
    box.innerHTML = `<div class="tl-list">${visibleSteps.map((s, idx) => {
      const act = stepAction(s);
      const actLower = act.toLowerCase();
      const bi = stepBarIndex(s);
      const bar = bars[bi] || {};
      const active = idx === state.stepIdx;
      const snap = computePositionSnapshot(s, bar);
      const isRev = isReverseExitStep(s);
      const actCls = actLower === "tp1_partial" ? "tp1" : (isRev ? "rev" : (actLower === "auto_exit" ? "warn" : "accent"));
      const posChip = snap.mode === "half"
        ? `<span class="badge tp1">剩50%</span>`
        : snap.mode === "full"
        ? `<span class="badge info">全仓100%</span>`
        : snap.mode === "pending"
        ? `<span class="badge purple">挂单</span>`
        : "";
      const legacyTp1Chip = idx === legacyTp1Idx
        ? `<span class="badge tp1">TP1平50% ${fxs(snap.realizedR, 2)}R</span>`
        : "";
      let metaNote = "";
      if (actLower === "tp1_partial") {
        metaNote = `@${fmtPrice(s.exit ?? snap.tp1ExitPx)} (${fxs(s.realized_R ?? snap.realizedR, 2)}R)`;
      } else if (actLower === "filled") {
        metaNote = `@${fmtPrice(stepExtra(s).filled_at ?? snap.entry)}`;
      } else if (actLower === "auto_exit") {
        metaNote = `${esc(snap.exitOutcome || "")}@${fmtPrice(snap.exitPx)}`;
      } else if (isRev && isNum(s.decision?.entry) && Number(s.decision.entry) > 0) {
        metaNote = `@${fmtPrice(s.decision.entry)}`;
      } else if ((actLower === "place_stop" || actLower === "place_limit") && isNum(s.decision?.entry) && Number(s.decision.entry) > 0) {
        metaNote = `@${fmtPrice(s.decision.entry)} SL:${fmtPrice(s.decision.sl)}`;
      } else if (actLower === "modify" && Number(s.decision?.tp2) > 0) {
        metaNote = `TP2→${fmtPrice(s.decision.tp2)}`;
      }
      const tExtra = stepExtra(s);
      const tExitRaw = tExtra.exit ?? s.exit;
      const tExitPx = tExitRaw && typeof tExitRaw === "object"
        ? (tExitRaw.price ?? tExitRaw.px ?? tExitRaw.entry ?? null)
        : tExitRaw;
      const tOutcome = s.outcome || tExtra.outcome
        || (tExitRaw && typeof tExitRaw === "object" ? tExitRaw.outcome : "") || "";
      const tRealized = s.realized_R ?? tExtra.realized_R
        ?? ((snap.halfClosed || snap.isAutoExit) ? snap.realizedR : null);
      const tHalf = tExtra.half_closed ?? s.half_closed ?? snap.halfClosed;
      const execBits = [
        (actLower !== "filled" && isNum(tExtra.filled_at ?? s.filled_at)) ? `成交@${fmtPrice(tExtra.filled_at ?? s.filled_at)}` : "",
        isNum(tExitPx) ? `出场@${fmtPrice(tExitPx)}` : "",
        tOutcome ? `结局 ${esc(tOutcome)}` : "",
        isNum(tRealized) ? `已实现 ${fxs(tRealized, 2)}R` : "",
        tHalf === true ? "half_closed 半仓" : "",
      ].filter(Boolean);
      const execLine = execBits.length ? `<div class="tl-exec mono">${execBits.join(" · ")}</div>` : "";
      const reason = String(s.reason || s.decision?.reason || "").slice(0, 56);
      return `
        <button type="button" class="tl-item ${active ? "active" : ""}" data-step="${idx}">
          <div class="tl-top">
            <span class="tl-idx">#${idx + 1} · ${esc(s.phase || (actLower === "tp1_partial" ? "半仓止盈" : "决策"))}</span>
            <span class="tl-time">${esc(s.rel_label || bar.rel_label || "")} · ${fmtDate(s.trade_date || bar.trade_date)}</span>
          </div>
          <div class="tl-mid">
            <span class="badge ${actCls}">${esc(stepActionLabel(s))}</span>
            ${posChip}
            ${legacyTp1Chip}
            <span class="mono" style="font-size:10.5px;color:var(--text-dim);">${metaNote || fmtPrice(s.bar?.[3] ?? s.close ?? bar.c)}</span>
            ${snap.t1Locked ? `<span class="badge warn">T+1</span>` : ""}
            ${isLimitDownBar(bar, s) ? `<span class="badge down">跌停</span>` : ""}
            ${isLimitUpBar(bar, s) ? `<span class="badge up">涨停</span>` : ""}
          </div>
          ${execLine}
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
  // P1-5：缓存键必须完整包含 kind|group|source|split|page，任一维度变化都
  // 不得命中旧缓存（尤其是切换训练/测试后绝不能展示旧 split 的卡）。
  function cardsCacheKey(kind, group, page, source, split) {
    return [
      kind || "", group || "", source || "all", split || "all", Number(page) || 1,
    ].join("|");
  }

  function invalidateCardsCache() {
    state.cardCache.clear();
    for (const kind of Object.keys(state.cards)) {
      state.cardSeq[kind] += 1;
      state.cards[kind].pendingKey = null;
    }
  }

  async function loadCards(kind, group = "", page = 1, source = null) {
    const bucket = state.cards[kind];
    if (!bucket) return;
    if (source !== null) bucket.source = source;
    bucket.group = group;
    bucket.page = page;
    const splitAtRequest = state.split;
    const cacheKey = cardsCacheKey(kind, group, page, bucket.source, splitAtRequest);
    const seq = ++state.cardSeq[kind];
    bucket.pendingKey = null;
    const cached = state.cardCache.get(cacheKey);
    const renderIfActive = () => {
      if (state.activeTab === "audit" && state.auditSubTab === kind) renderAuditTab();
    };
    if (cached && !cached.error) {
      renderIfActive();
      return;
    }

    bucket.pendingKey = cacheKey;
    const qs = new URLSearchParams({
      kind,
      page: String(page),
      source: bucket.source || "all",
      split: splitAtRequest || "all",
    });
    if (group) qs.set("group", group);
    let data;
    try {
      const res = await fetch(`/api/ashare/cards?${qs.toString()}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (e) {
      data = { error: String(e), groups: [], cards: [], page: 1, pages: 1, total: 0 };
    }
    if (seq !== state.cardSeq[kind]) return;
    bucket.pendingKey = null;
    if (state.split !== splitAtRequest) return;
    state.cardCache.set(cacheKey, data);
    renderIfActive();
  }

  async function loadArchive(kind = state.archiveKind) {
    state.archiveKind = kind;
    const seq = ++state.archiveSeq;
    try {
      const res = await fetch(`/api/ashare/cards/archive?kind=${encodeURIComponent(kind)}&limit=200`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (seq !== state.archiveSeq) return;
      state.archiveData = data;
    } catch (e) {
      if (seq !== state.archiveSeq) return;
      state.archiveData = { kind, error: String(e), cards: [], groups: [], total: 0 };
    }
    if (state.activeTab === "audit" && state.auditSubTab === "archive") renderAuditTab();
  }

  async function loadCompressLog(kind = state.compressLogKind) {
    state.compressLogKind = kind;
    const seq = ++state.compressLogSeq;
    try {
      const res = await fetch(`/api/ashare/cards/compress-log?kind=${encodeURIComponent(kind)}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (seq !== state.compressLogSeq) return;
      state.compressLogData = data;
    } catch (e) {
      if (seq !== state.compressLogSeq) return;
      state.compressLogData = { kind, error: String(e), logs: [], total: 0 };
    }
    if (state.activeTab === "audit" && state.auditSubTab === "compressLog") renderAuditTab();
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
      const key = cardsCacheKey(sub, bucket.group, bucket.page, bucket.source, state.split);
      const d = state.cardCache.get(key);
      if (!d || bucket.pendingKey === key) {
        box.innerHTML = `<div class="hint-empty">加载中...</div>`;
        if (bucket.pendingKey !== key) loadCards(sub, bucket.group, bucket.page);
        return;
      }
      if (d.error) {
        box.innerHTML = `<div class="hint-empty">加载失败：${esc(d.error)}</div>`;
        return;
      }
      const groups = d.groups || [];
      const curSource = bucket.source || "all";
      const groupTotal = d.group === "全部" ? d.total : groups.reduce((acc, g) => acc + Number(g.total || 0), 0);
      const chips = `
        <div class="chip-row">
          <button type="button" class="filter-chip ${d.group === "全部" ? "active" : ""}" data-group="全部">
            全部 (${groupTotal}${sub === "trading" ? " · 统一动作贡献口径" : ""})
          </button>
          ${groups.map(g => `
            <button type="button" class="filter-chip ${g.name === d.group ? "active" : ""}" data-group="${esc(g.name)}">
              ${esc(g.name)} (${g.total}${sub === "trading" ? ` · ${g.wins}W/${g.losses}L` : ""})
            </button>
          `).join("")}
        </div>
        <div class="chip-row source-row" aria-label="卡片来源筛选">
          ${[["all", "全部来源"], ["ai", "AI"], ["dummy", "Dummy"]].map(([val, label]) => `
            <button type="button" class="filter-chip source-chip ${curSource === val ? "active" : ""}" data-source="${val}">
              ${label}
            </button>
          `).join("")}
        </div>
      `;
      const ov = state.overview || {};
      const byDecider = ov.by_decider && typeof ov.by_decider === "object" ? ov.by_decider : {};
      const bySplitDecider = ov.by_split_decider && typeof ov.by_split_decider === "object"
        ? ov.by_split_decider : {};
      const deciderSource = Object.keys(bySplitDecider).length ? bySplitDecider : byDecider;
      const revealResults = Boolean(state.showResults);
      const deciderRows = Object.entries(deciderSource).map(([name, row]) => {
        const wr = revealResults && isNum(row?.win_rate) ? `${(Number(row.win_rate) * 100).toFixed(1)}%` : "—";
        const nr = revealResults && isNum(row?.avg_net_R) ? `${fxs(row.avg_net_R, 3)}R` : "—";
        return `<span class="badge">${esc(name)} · ${Number(row?.episodes || 0)}局 · 胜率 ${wr} · 均净R ${nr}</span>`;
      }).join("");
      const envRows = Array.isArray(ov.ashare_environment_stats) ? ov.ashare_environment_stats.slice(0, 6) : [];
      const envHtml = envRows.map(row => `
        <div class="env-row mono">
          <span>${esc(row.decider || "—")}/${esc(row.split || "—")}/${esc(row.measure || "—")} · ${esc(row.cycle || "—")}/${esc(row.action || "—")}</span>
          <span>${esc(row.market_regime || "—")} · 板块${esc(row.sector_rank_bucket || "—")} · ${Number(row.count || 0)}局 · 胜率 ${revealResults && isNum(row.win_rate) ? (Number(row.win_rate) * 100).toFixed(1) + "%" : "—"} · 均净R ${revealResults && isNum(row.mean_net_R) ? fxs(row.mean_net_R, 3) : "—"}</span>
        </div>
      `).join("");
      const overviewCard = `
        <div class="card env-summary-card">
          <div class="card-title">
            <span>环境统计 / Decider 对比</span>
            <span class="mono" style="font-size:10px;">入场率 ${isNum(ov.entry_rate) ? (Number(ov.entry_rate) * 100).toFixed(1) + "%" : "—"} · 不可卖顺延 ${Number(ov.unsellable_deferred || 0)}</span>
          </div>
          <div class="chip-row">${deciderRows || `<span class="badge">暂无 decider 统计（运行回测或 summary.json 后显示）</span>`}</div>
          ${envHtml || `<div class="hint-empty" style="padding:8px;">暂无环境统计明细。</div>`}
        </div>
      `;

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
              <div style="font-size:11px;color:var(--muted);">${esc(c.result?.outcome || c.outcome || "")} · ${esc(c.decision?.action || c.action || "")}</div>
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
        ${overviewCard}
        ${list || `<div class="hint-empty">当前分组暂无${sub === "trading" ? "交易卡" : "选股卡"}。运行回测后将自动沉淀。</div>`}
        <div class="pager">
          <button type="button" class="icon-btn" id="cardPrev" ${d.page <= 1 ? "disabled" : ""}>上一页</button>
          <span>${d.page} / ${d.pages} · 共 ${d.total} 张</span>
          <button type="button" class="icon-btn" id="cardNext" ${d.page >= d.pages ? "disabled" : ""}>下一页</button>
        </div>
      `;
      box.querySelectorAll(".filter-chip").forEach(btn => {
        if (btn.dataset.source) {
          btn.addEventListener("click", () => loadCards(sub, d.group || bucket.group, 1, btn.dataset.source));
          return;
        }
        btn.addEventListener("click", () => loadCards(sub, btn.dataset.group, 1, curSource));
      });
      $("cardPrev")?.addEventListener("click", () => loadCards(sub, d.group, Math.max(1, d.page - 1), curSource));
      $("cardNext")?.addEventListener("click", () => loadCards(sub, d.group, Math.min(d.pages, d.page + 1), curSource));
      return;
    }

    if (sub === "archive") {
      const kind = state.archiveKind || "trading";
      const kindChips = `
        <div class="chip-row source-row">
          <button type="button" class="filter-chip ${kind === "trading" ? "active" : ""}" data-archive-kind="trading">交易卡归档</button>
          <button type="button" class="filter-chip ${kind === "selection" ? "active" : ""}" data-archive-kind="selection">选股卡归档</button>
        </div>`;
      const data = state.archiveData && state.archiveData.kind === kind ? state.archiveData : null;
      if (!data) {
        box.innerHTML = `${kindChips}<div class="hint-empty">正在读取 compressed_out 归档卡...</div>`;
        loadArchive(kind);
        return;
      }
      if (data.error) {
        box.innerHTML = `${kindChips}<div class="hint-empty">归档卡读取失败：${esc(data.error)}</div>`;
        return;
      }
      const cards = Array.isArray(data.cards) ? data.cards : [];
      const groups = Array.isArray(data.groups) ? data.groups : [];
      const list = cards.map(c => {
        const out = c.result?.outcome || c.outcome || "";
        const reason = c.reason || c.zone_reason || c.thesis || c.summary || "";
        const score = isNum(c.credit_R) ? Number(c.credit_R)
          : (isNum(c.counterfactual?.delta_R) ? Number(c.counterfactual.delta_R) : null);
        return `
          <div class="exp-card archive-card">
            <div class="exp-head">
              <span class="badge purple">${esc(c.cycle || c.market_regime || c.regime || "归档卡")}</span>
              <span class="badge">${esc(c.card_id || "—")}</span>
              ${score !== null ? `<span class="badge ${score >= 0 ? "up" : "down"}">动作ΔR ${fxs(score, 2)}R</span>` : `<span class="badge">未归因</span>`}
            </div>
            <div style="font-size:11px;color:var(--muted);">${esc(out)} · ${esc(c.decision?.action || c.action || "")}</div>
            <div class="exp-body">${esc(reason || JSON.stringify(c).slice(0, 260))}</div>
          </div>`;
      }).join("");
      box.innerHTML = `
        <div class="readonly-note">只读视图 · 读取 <code>compressed_out/*.jsonl</code> · 共 ${Number(data.total || 0)} 张</div>
        ${kindChips}
        <div class="chip-row">${groups.map(g => `<span class="badge">${esc(g.name)} · ${Number(g.total || 0)}</span>`).join("") || `<span class="badge">暂无归档文件</span>`}</div>
        ${list || `<div class="hint-empty">暂无归档卡。压缩触发阈值后，被淘汰的经验卡会进入 compressed_out。</div>`}
      `;
      box.querySelectorAll("[data-archive-kind]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.archiveData = null;
          loadArchive(btn.dataset.archiveKind);
        });
      });
      return;
    }

    if (sub === "compressLog") {
      const kind = state.compressLogKind || "trading";
      const kindChips = `
        <div class="chip-row source-row">
          <button type="button" class="filter-chip ${kind === "trading" ? "active" : ""}" data-log-kind="trading">交易卡压缩日志</button>
          <button type="button" class="filter-chip ${kind === "selection" ? "active" : ""}" data-log-kind="selection">选股卡压缩日志</button>
        </div>`;
      const data = state.compressLogData && state.compressLogData.kind === kind ? state.compressLogData : null;
      if (!data) {
        box.innerHTML = `${kindChips}<div class="hint-empty">正在读取 _compress_log.jsonl...</div>`;
        loadCompressLog(kind);
        return;
      }
      if (data.error) {
        box.innerHTML = `${kindChips}<div class="hint-empty">压缩日志读取失败：${esc(data.error)}</div>`;
        return;
      }
      const logs = Array.isArray(data.logs) ? data.logs : [];
      const list = logs.map(log => `
        <div class="exp-card archive-card">
          <div class="exp-head">
            <span class="badge info">${esc(log.cycle || log.regime || "压缩")}</span>
            <span class="badge">${esc(log.source || "legacy")}</span>
            <span class="badge purple">${esc(log.side || "—")}</span>
            <span class="badge">keep ${Number(log.kept?.length ?? log.kept ?? 0)} · drop ${Number(log.dropped?.length ?? log.dropped ?? 0)}</span>
          </div>
          <pre class="prompt-pre">${esc(JSON.stringify(log, null, 2))}</pre>
        </div>
      `).join("");
      box.innerHTML = `
        <div class="readonly-note">只读视图 · 读取 <code>_compress_log.jsonl</code> · 共 ${Number(data.total || 0)} 条</div>
        ${kindChips}
        ${list || `<div class="hint-empty">暂无压缩日志。经验卡达到压缩触发阈值后会记录淘汰审计。</div>`}
      `;
      box.querySelectorAll("[data-log-kind]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.compressLogData = null;
          loadCompressLog(btn.dataset.logKind);
        });
      });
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

    const truncBadge = (txt, limit = 3990) => isTruncatedTrace(txt, limit)
      ? `<span class="badge warn">(已截断预览)</span>`
      : "";
    const promptBlock = (label, txt, emptyMsg, limit = 3990) => {
      if (!txt) return `<div style="color:var(--muted);font-size:11px;margin-top:4px;">${esc(emptyMsg)}</div>`;
      return `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:6px;font-size:10.5px;color:var(--muted);">
          <span>${esc(label)} · ${String(txt).length} 字</span>${truncBadge(txt, limit)}
        </div>
        <pre class="prompt-pre">${highlightLeaks(txt)}</pre>
      `;
    };
    const stageCard = (title, stageKey, trace, emptyMsg, open) => {
      const t = trace && typeof trace === "object" ? trace : null;
      const body = t
        ? `
          ${promptBlock("System Prompt", t.system || "", "本阶段未记录 system prompt。")}
          ${promptBlock("User Prompt", t.user || "", "本阶段未记录 user prompt。", 11990)}
          ${promptBlock("Cards Text", t.cards_text || "", "本阶段未注入经验卡文本。", 11990)}
          ${Array.isArray(t.attempts) && t.attempts.length ? `
            <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:6px;font-size:10.5px;color:var(--muted);">
              <span>Attempts · ${t.attempts.length} 次</span>
            </div>
            <pre class="prompt-pre">${esc(JSON.stringify(t.attempts, null, 2))}</pre>
          ` : ""}
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:6px;font-size:10.5px;color:var(--muted);">
            <span>Raw Output · ${String(t.raw_output || t.response || "").length} 字</span>
            ${truncBadge(t.raw_output || t.response || "", 3990)}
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

    const allRezoneTraces = Array.isArray(ep.meta?.rezone_traces) ? ep.meta.rezone_traces : [];
    const auditCurBarIdx = curIdx >= 0
      ? stepBarIndex(steps[curIdx])
      : Number(epChart(ep).start_index || 0);
    // 逐步因果模式下只显示当前 K 线之前发生的重规划，避免审计页剧透未来。
    const rezoneTraces = causalRezoneTraces(allRezoneTraces, auditCurBarIdx, curIdx);
    const rezoneHidden = Math.max(0, allRezoneTraces.length - rezoneTraces.length);
    const rezoneHtml = `
      <div class="card">
        <div class="card-title"><span>区间重置轨迹 (meta.rezone_traces)</span><span class="badge ${rezoneTraces.length ? "ok" : ""}">${rezoneTraces.length} 次${rezoneHidden ? ` · 因果隐藏 ${rezoneHidden}` : ""}</span></div>
        ${rezoneTraces.length ? rezoneTraces.map((raw, i) => {
          const t = raw && typeof raw === "object" && raw.trace && typeof raw.trace === "object" ? raw.trace : (raw || {});
          return `
            <div class="rezone-item">
              <div class="mono" style="font-size:10.5px;color:var(--muted);margin-top:6px;">#${i + 1} ${esc(t.phase || raw?.reason || "rezone")}</div>
              ${promptBlock("System Prompt", t.system || "", "本次 rezone 未记录 system prompt。", 3990)}
              ${promptBlock("User Prompt", t.user || "", "本次 rezone 未记录 user prompt。", 11990)}
              ${t.raw_output || t.response ? `<pre class="prompt-pre">${esc(t.raw_output || t.response)}</pre>` : ""}
            </div>`;
        }).join("") : `<div class="hint-empty" style="padding:10px;">${rezoneHidden ? `因果模式下已隐藏 ${rezoneHidden} 条未来区间重置轨迹（走到末步或切换全路径查看）。` : "本局未触发区间重置，或旧版回放未记录 rezone trace。"}</div>`}
      </div>`;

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
      ${rezoneHtml}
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
      if (!res.ok) {
        showToast(`概览加载失败 (HTTP ${res.status})`);
        return;
      }
      const d = await res.json();
      state.overview = d;

      const tr = d.train || {};
      const te = d.test || {};
      const tot = d.total || {};
      const cache = d.cache || {};

      $("kpiEpisodes").textContent = `${tr.episodes || 0} / ${te.episodes || 0}`;
      $("kpiCache").textContent = cache.error
        ? `缓存异常：${cache.error}`
        : (cache.available
          ? `缓存 ${cache.symbols || 0} 标的 · ${cache.size_mb ?? 0} MB`
          : "缓存尚未就绪（将按需加载）");

      // 默认关闭「显示结果」：局列表净R与 KPI 收益全部遮罩，避免一眼剧透。
      if (!state.showResults) {
        $("kpiWinRate").textContent = "—";
        $("kpiWinSub").textContent = "结果已遮罩 · 点击「显示结果」查看";
        const nrEl = $("kpiNetR");
        nrEl.textContent = "—";
        nrEl.className = "kpi-val";
        $("kpiGrossR").textContent = "毛R —";
        $("kpiCostR").textContent = "—";
        const e10El = $("kpiExcess10");
        e10El.textContent = "—";
        e10El.className = "kpi-val";
        $("kpiExcess20").textContent = "20日超额 —";
      } else {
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
      }

      const tcTotal = Object.values(d.trading_cards || {}).reduce((acc, row) => acc + Number(row?.total || 0), 0);
      const scTotal = Object.values(d.selection_cards || {}).reduce((acc, n) => acc + Number(n || 0), 0);
      $("kpiTradingCards").textContent = String(tcTotal);
      $("kpiSelectionCards").textContent = String(scTotal);
      $("kpiModelInfo").textContent = d.model?.model ? `${d.model.model}${d.model.has_key ? " ✓" : " (未配Key)"}` : "未配置模型";

      if (d.running_job?.running) {
        updateJobUI(d.running_job);
        if (!state.jobTimer) startJobPolling();
      }
    } catch (e) {
      showToast(`概览加载失败：${e}`);
    }
  }

  async function loadEpisodes(selectId = "", options = {}) {
    const { preserveCurrent = false } = options;
    const seq = ++loadListSeq;
    const viewAtRequest = viewSeq;
    const followAtRequest = Boolean(state.liveJob?.running && state.liveFollow);
    try {
      const res = await fetch(`/api/ashare/episodes?split=${encodeURIComponent(state.split)}`, { cache: "no-store" });
      if (!res.ok) return;
      const d = await res.json();
      // P2-2：慢请求晚到不得覆盖更快的新选择。
      if (seq !== loadListSeq) return;
      const keepView = preserveCurrent || followAtRequest || viewAtRequest !== viewSeq
        || (state.liveJob?.running && state.liveFollow);
      state.episodes = d.episodes || [];
      const sel = $("episodeSelect");
      if (!state.episodes.length) {
        sel.innerHTML = `<option value="">暂无回放局 (${esc(state.split)})</option>`;
        if (!keepView) {
          state.episode = null;
          renderAll();
        }
        return;
      }
      sel.innerHTML = state.episodes.map(r => {
        const net = isNum(r.net_R) ? `${fxs(r.net_R, 2)}R` : "—";
        const base = `${esc(r.episode_id)} · ${fmtDate(r.as_of_date)} · ${esc(r.alias || "")} ${esc(r.name || r.code || "")} · ${esc(r.cycle || "")}`;
        const label = state.showResults ? `${base} · 净R ${net}` : base;
        return `<option value="${esc(r.episode_id)}">${label}</option>`;
      }).join("");

      if (keepView) {
        if (state.episode && state.episodes.some(r => r.episode_id === state.episode.episode_id)) {
          sel.value = state.episode.episode_id;
        }
        return;
      }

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
    // P1-5：与实时快照共用视图代次；本次历史请求会作废所有在途实时请求。
    const seq = ++viewSeq;
    stopPlay();
    // 防剧透硬约束：每次切局都回到逐步因果，绝不让 full 从 localStorage 恢复。
    state.chartMode = "causal";
    state.viewportAutoFollow = true;
    state.showStepPostHoc = false;
    localStorage.removeItem("ashare_chart_mode");
    syncViewModeUI();
    syncReviewModeUI();
    try {
      const res = await fetch(`/api/ashare/episodes/${encodeURIComponent(episodeId)}`, { cache: "no-store" });
      if (seq !== viewSeq) return;
      if (!res.ok) {
        showToast(`无法加载回放局 ${episodeId} (HTTP ${res.status})`);
        return;
      }
      const data = await res.json();
      if (seq !== viewSeq) return;
      state.episode = data;
      state.rawBarsAreNorm = detectRawNorm(data);
      state.stepIdx = 0;
      renderAll();
      mainChart.timeScale().fitContent();
    } catch (e) {
      if (seq === viewSeq) showToast(`读取回放局失败: ${e}`);
    }
  }

  /* ---------------- 运行回测弹窗 & 实时训练追踪 ---------------- */
  const STAGE_ZH = {
    idle: "空闲",
    starting: "初始化",
    connecting: "连接行情",
    selecting: "AI 选股",
    loading_data: "加载行情",
    planning: "开局定区",
    trading: "逐棒决策",
    saving_cards: "提炼经验卡",
    episode_done: "本局完成",
    done: "全部完成",
    stopped: "已停止",
    error: "异常中断",
  };

  function fmtTokens(n) {
    const v = Number(n || 0);
    if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
    return String(v);
  }

  function fmtElapsed(startedTs) {
    if (!isNum(startedTs)) return "00:00";
    const sec = Math.max(0, Math.floor(Date.now() / 1000 - Number(startedTs)));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${pad2(m)}:${pad2(s)}`;
  }

  // 关闭「显示结果」时，遮罩任务日志及实时思考中的结局和收益。
  function maskResultText(text) {
    return String(text || "")
      .replace(/结局\s*[=:：][^\r\n·—]*?(?=\s+净R|[·—]|\r?$)/gm, "结局=***")
      .replace(/本局推演结束（[^）\r\n]*）/g, "本局推演结束")
      .replace(/净R\s*[=:：]?\s*[-+]?\d+(?:\.\d+)?R?/g, "净R=***")
      .replace(/[-+]?\d+(?:\.\d+)?R\b/g, "***R")
      .replace(/胜率\s*[\d.]+%/g, "胜率 ***");
  }

  function syncFollowButton() {
    const btn = $("liveFollowBtn");
    if (!btn) return;
    btn.classList.toggle("active", state.liveFollow);
    btn.textContent = state.liveFollow ? "● 实时追踪中" : "○ 切回实时追踪";
  }

  function renderLiveBanner(job) {
    const bar = $("liveTrainBar");
    if (!bar) return;
    const hasJob = Boolean(job && (job.running || job.job_id));
    if (!hasJob || (!job.running && state.liveDismissed)) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const running = Boolean(job.running);
    const stopped = Boolean(job.stopped);
    const hasErr = Boolean(job.error);
    bar.classList.toggle("is-error", hasErr);
    bar.classList.toggle("is-done", !running && !hasErr && !stopped);

    const pill = $("liveStatePill");
    const stateTxt = $("liveStateText");
    if (running) {
      pill.className = "live-pill running";
      stateTxt.textContent = job.stop_requested ? "正在停止..." : `LIVE ${String(job.decider || "").toUpperCase()} 训练中`;
    } else if (hasErr) {
      pill.className = "live-pill error";
      stateTxt.textContent = "训练异常";
    } else if (stopped) {
      pill.className = "live-pill stopped";
      stateTxt.textContent = "已停止";
    } else {
      pill.className = "live-pill done";
      stateTxt.textContent = "训练完成";
    }

    const stageKey = String(job.stage || (running ? "starting" : "done"));
    $("liveStageBadge").textContent = STAGE_ZH[stageKey] || stageKey;

    const posEl = $("livePositionBadge");
    if (posEl) {
      let pStatus = String(job.position_status || "flat");
      let pSummary = String(job.position_summary || (pStatus === "flat" ? "空仓" : pStatus));
      // 终局持仓徽章消费 terminal_status，区分已出场/未成交/持仓不可卖。
      const term = String(job.terminal_status || "");
      if (term) {
        if (term === "exited") {
          pStatus = "closed";
          pSummary = "已平仓 · 0%";
        } else if (term === "unfilled") {
          pStatus = "flat";
          pSummary = "未成交结束 · 0%";
        } else if (term === "open_unsellable") {
          pStatus = "unsellable";
          pSummary = "持仓不可卖 · T+1/跌停";
        }
      }
      // P1-5：关闭「显示结果」时，实时持仓摘要里的结算 R 同样必须遮罩。
      if (!state.showResults) pSummary = maskResultText(pSummary);
      posEl.className = `live-pos-badge ${pStatus} mono`;
      posEl.textContent = pSummary;
      posEl.title = pSummary;
    }

    const headParts = [];
    if (job.current_episode_id) headParts.push(job.current_episode_id);
    if (job.current_as_of_date) headParts.push(fmtDate(job.current_as_of_date));
    if (job.current_symbol) headParts.push(job.current_symbol);
    if (job.current_cycle) headParts.push(job.current_cycle);
    if (job.current_rel_label) headParts.push(job.current_rel_label);
    $("liveEpisodeHeadline").textContent = headParts.length
      ? headParts.join(" · ")
      : (job.stage_label || "等待启动...");

    const done = Number(job.done || 0);
    const total = Number(job.total || job.episodes || 0);
    const skipped = Number(job.skipped || 0);
    const missing = Number(job.data_missing || 0);
    const calls = Number(job.calls || 0);
    const toks = Number(job.prompt_tokens || 0) + Number(job.completion_tokens || 0);
    const tc = Number(job.cards_added_trading || 0);
    const sc = Number(job.cards_added_selection || 0);
    const elapsed = running ? fmtElapsed(job.started_ts) : "";

    const mParts = [`${done}/${total}局`];
    if (skipped || missing) mParts.push(`跳过${skipped}${missing ? `/缺${missing}` : ""}`);
    if (calls) mParts.push(`LLM ${calls}次`);
    if (toks) mParts.push(`${fmtTokens(toks)} tok`);
    if (tc || sc) mParts.push(`新卡 交易+${tc}/选股+${sc}`);
    if (elapsed) mParts.push(elapsed);
    $("liveMetrics").textContent = mParts.join(" · ");

    const batchPct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    $("liveBatchPct").textContent = `${done}/${total} (${batchPct}%)`;
    $("liveBatchBar").style.width = `${batchPct}%`;

    const maxBars = Number(job.max_bars || 0);
    const barStep = Number(job.current_bar_step || 0);
    const stepPct = maxBars > 0 ? Math.min(100, Math.round((barStep / maxBars) * 100)) : (running ? 15 : 100);
    $("liveStepPct").textContent = maxBars > 0 ? `${barStep}/${maxBars} 棒` : (STAGE_ZH[stageKey] || "—");
    $("liveStepBar").style.width = `${stepPct}%`;

    const actLbl = ACT_LABEL[String(job.last_action || "").toLowerCase()] || job.last_action || "";
    const thought = hasErr
      ? `错误：${job.error}`
      : [job.stage_label || "", actLbl && !String(job.stage_label || "").includes(actLbl) ? `动作: ${actLbl}` : "", job.last_reason || ""]
        .filter(Boolean)
        .join(" — ");
    const thoughtText = thought || "等待 AI 响应...";
    $("liveThoughtText").textContent = state.showResults ? thoughtText : maskResultText(thoughtText);

    $("liveFollowBtn").hidden = !running;
    $("liveStopBtn").hidden = !running;
    $("liveStopBtn").disabled = Boolean(job.stop_requested);
    $("liveDismissBtn").hidden = running;
    syncFollowButton();
  }

  function updateJobUI(job) {
    state.liveJob = job;
    const running = Boolean(job.running);
    const done = Number(job.done || 0);
    const total = Number(job.total || job.episodes || 0);
    const pctVal = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    const calls = Number(job.calls || 0);
    const toks = Number(job.prompt_tokens || 0) + Number(job.completion_tokens || 0);
    const tc = Number(job.cards_added_trading || 0);
    const sc = Number(job.cards_added_selection || 0);

    $("jobStatusLabel").textContent = running
      ? `${job.stage_label || "运行中"} (${job.job_id || ""})`
      : (job.error ? "任务失败" : (job.stopped ? "已手动停止" : (job.job_id ? "已完成" : "空闲就绪")));
    $("jobProgressText").textContent = `${done} / ${total} (${pctVal}%)`;
    $("jobProgressBar").style.width = `${pctVal}%`;

    const metaRow = $("jobMetaRow");
    if (metaRow) {
      metaRow.textContent = `阶段：${STAGE_ZH[job.stage] || job.stage || "空闲"} · 尝试 ${job.attempted || 0} / 跳过 ${job.skipped || 0} · LLM ${calls} 次 (${fmtTokens(toks)} tok) · 新卡 交易+${tc} / 选股+${sc}`;
    }

    const recentBox = $("jobRecentList");
    if (recentBox) {
      const items = Array.isArray(job.recent_results) ? job.recent_results : [];
      if (!items.length) {
        recentBox.hidden = true;
      } else {
        recentBox.hidden = false;
        recentBox.innerHTML = items.slice(-12).reverse().map(it => {
          if (!it.episode_id) {
            return `<span class="job-recent-chip skip">${fmtDate(it.as_of_date)} ${esc(it.outcome || "跳过")}</span>`;
          }
          // P1-5：关闭「显示结果」时连盈亏颜色类一并遮罩，避免颜色剧透。
          const cls = state.showResults && isNum(it.net_R)
            ? (Number(it.net_R) >= 0 ? "pos" : "neg") : "";
          const rTxt = state.showResults && isNum(it.net_R) ? ` ${fxs(it.net_R, 2)}R` : "";
          return `<button type="button" class="job-recent-chip ${cls}" data-ep="${esc(it.episode_id)}">${esc(it.episode_id)} ${esc(it.symbol || "")}${rTxt}</button>`;
        }).join("");
        recentBox.querySelectorAll("button[data-ep]").forEach(btn => {
          btn.addEventListener("click", async () => {
            state.liveFollow = false;
            syncFollowButton();
            $("runDialog").close();
            await loadEpisodes(btn.dataset.ep);
          });
        });
      }
    }

    const logsText = (job.logs && job.logs.length) ? job.logs.join("\n") : "等待任务日志...";
    $("jobLogs").textContent = state.showResults ? logsText : maskResultText(logsText);
    $("jobLogs").scrollTop = $("jobLogs").scrollHeight;
    const errBox = $("jobErrorBox");
    if (job.error) {
      errBox.textContent = job.error;
      errBox.hidden = false;
    } else {
      errBox.hidden = true;
    }
    $("startRunBtn").disabled = running;
    const stopBtn = $("stopRunBtn");
    if (stopBtn) {
      stopBtn.hidden = !running;
      stopBtn.disabled = Boolean(job.stop_requested);
    }

    // 顶栏按钮显示实时运行状态
    const runBtn = $("runBtn");
    if (runBtn) {
      runBtn.classList.toggle("is-running", running);
      const span = runBtn.querySelector("span");
      if (span) span.textContent = running ? `训练中 ${done}/${total}` : "运行回测";
    }

    if (job.latest_episode) {
      state.latestJobEpisode = job.latest_episode;
      $("loadLatestBtn").hidden = false;
    }
    renderLiveBanner(job);
  }

  async function fetchLiveEpisode(force = false) {
    if (!state.liveFollow) return;
    // P1-5：与历史详情加载共用视图代次，旧实时响应绝不能覆盖新历史画面，
    // 暂停后发起的历史请求也不能在恢复跟随后反向覆盖实时画面。
    const reqId = ++viewSeq;
    const jobIdAtRequest = String(state.liveJob?.job_id || "");
    try {
      const res = await fetch("/api/ashare/run/live", { cache: "no-store" });
      if (!res.ok) {
        // R2-P0-5：非 200 保留上次有效快照，并显式提示错误，绝不静默丢弃。
        if (reqId === viewSeq && state.liveFollow) {
          showToast(`实时回放快照读取失败 (HTTP ${res.status})，保留上次有效画面`);
        }
        return;
      }
      const d = await res.json();
      // 暂停跟随/切换任务后，旧响应绝不能把历史画面抢回实时。
      if (reqId !== viewSeq || !state.liveFollow) return;
      const respJobId = String(d.job_id || "");
      if (jobIdAtRequest && respJobId && respJobId !== jobIdAtRequest) return;
      if (!force && Number(d.live_version || 0) <= state.liveVersion) return;
      state.liveVersion = Number(d.live_version || 0);
      if (!d.episode || typeof d.episode !== "object") return;
      stopPlay();
      const ep = d.episode;
      const newEpId = String(ep.episode_id || "");
      const newBarsCount = (epChart(ep).bars_60m || []).length;
      const shouldFit = newEpId !== state.lastLiveEpisodeId || (state.lastLiveBarsCount === 0 && newBarsCount > 0);
      if (newEpId !== state.lastLiveEpisodeId) {
        state.viewportAutoFollow = true;
        state.showStepPostHoc = false;
      }
      state.lastLiveEpisodeId = newEpId;
      state.lastLiveBarsCount = newBarsCount;
      const obsRaw = Number(ep?.meta?.observed_bar_index);
      state.liveObservedBar = Number.isFinite(obsRaw) && obsRaw >= 0 ? obsRaw : null;

      state.episode = ep;
      state.rawBarsAreNorm = detectRawNorm(ep);
      const steps = ep.steps || [];
      state.stepIdx = Math.max(0, steps.length - 1);
      renderAll();
      if (shouldFit && newBarsCount > 0) {
        try { mainChart.timeScale().fitContent(); } catch (_) {}
      }
    } catch (e) {
      if (reqId === viewSeq && state.liveFollow) {
        showToast(`实时回放快照异常：${e}，保留上次有效画面`);
      }
    }
  }

  function startJobPolling() {
    // P1-5：单飞轮询——上一轮未完成时绝不启动新一轮，避免 >800ms 的
    // status/live 快照被连续并发请求互相作废。
    if (state.jobTimer !== null && state.jobTimer !== undefined) return;
    clearTimeout(state.jobTimer);
    clearInterval(state.jobTimer);
    clearInterval(state.liveElapsedTimer);
    state.liveElapsedTimer = setInterval(() => {
      if (state.liveJob?.running) renderLiveBanner(state.liveJob);
    }, 1000);

    const pollOnce = async () => {
      if (jobPollInFlight) return;
      jobPollInFlight = true;
      try {
        const res = await fetch("/api/ashare/run/status", { cache: "no-store" });
        if (!res.ok) return;
        const job = await res.json();
        updateJobUI(job);

        const jobDone = Number(job.done || 0);
        if (jobDone > state.lastJobDone) {
          state.lastJobDone = jobDone;
          invalidateCardsCache();
          // 新任务产出后，归档卡与压缩日志的旧缓存必须同步失效。
          state.archiveData = null;
          state.compressLogData = null;
          state.archiveSeq = Number(state.archiveSeq || 0) + 1;
          state.compressLogSeq = Number(state.compressLogSeq || 0) + 1;
          loadOverview();
          loadEpisodes("", { preserveCurrent: true });
          if (state.activeTab === "audit") {
            renderAuditTab();
          }
        }

        if (job.running && state.liveFollow && Number(job.live_version || 0) > state.liveVersion) {
          await fetchLiveEpisode();
        }

        if (!job.running) {
          viewSeq += 1;   // 终态后禁止任何在途 live 响应覆盖最终选择
          clearTimeout(state.jobTimer);
          clearInterval(state.jobTimer);
          clearInterval(state.liveElapsedTimer);
          state.jobTimer = null;
          state.liveElapsedTimer = null;
          invalidateCardsCache();
          state.archiveData = null;
          state.compressLogData = null;
          state.archiveSeq = Number(state.archiveSeq || 0) + 1;
          state.compressLogSeq = Number(state.compressLogSeq || 0) + 1;
          // 终态按任务自身的 split 刷新列表，避免测试集任务跑完仍停在训练视图。
          const jobSplit = String(job.split || "").toLowerCase();
          if (jobSplit === "train" || jobSplit === "test") {
            state.split = jobSplit;
            document.querySelectorAll("#splitGroup .seg-btn").forEach(b => {
              b.classList.toggle("active", b.dataset.split === jobSplit);
            });
          }
          const completedCount = Number(
            job.completed != null ? job.completed : (job.done || 0)
          );
          const tempLiveId = String(job.current_episode_id || state.lastLiveEpisodeId || "");
          const viewingTempSnapshot = Boolean(
            state.episode && (
              state.episode.meta?.live === true
              || (tempLiveId && String(state.episode.episode_id || "") === tempLiveId)
            )
          );
          if (completedCount === 0 && (!state.episode || viewingTempSnapshot)) {
            // 零完成：清掉实时临时快照，避免把半局/失败局伪装成完整回放。
            state.episode = null;
            state.lastLiveEpisodeId = "";
            state.lastLiveBarsCount = 0;
            state.liveObservedBar = null;
            state.stepIdx = 0;
            renderAll();
          }
          await loadOverview();
          if (state.activeTab === "audit") renderAuditTab();
          if (job.error) {
            showToast(`训练任务失败：${job.error}`, 4000);
          } else if (Number(job.errors || 0) > 0 && completedCount === 0) {
            showToast(`训练失败：${job.last_error || `错误 ${job.errors} 次且 0 局完成`}`, 5000);
          } else {
            showToast(job.stopped ? `训练已停止：已完成 ${completedCount} 局` : `训练完成：共 ${completedCount} 局`);
            if (completedCount > 0 && (state.liveFollow || !state.episode)) {
              await loadEpisodes(job.latest_episode || "");
            } else {
              await loadEpisodes("", { preserveCurrent: true });
            }
          }
        }
      } catch (_) {
        // 网络抖动保留上次有效画面，本轮结束后照常安排下一轮。
      } finally {
        jobPollInFlight = false;
        // 只有任务仍在轮询（jobTimer !== null）才用 setTimeout 安排下一轮；
        // 终态分支已置 null，绝不再自动复活轮询。
        if (state.jobTimer !== null && state.jobTimer !== undefined) {
          state.jobTimer = setTimeout(pollOnce, 800);
        }
      }
    };

    state.jobTimer = setTimeout(pollOnce, 0);
  }

  async function stopRunJob() {
    try {
      const res = await fetch("/api/ashare/run/stop", { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "当前无运行中任务");
        return;
      }
      showToast("已发送停止指令，完成当前步骤后安全停止");
      if (state.liveJob) {
        state.liveJob.stop_requested = true;
        updateJobUI(state.liveJob);
      }
    } catch (e) {
      showToast(`停止失败: ${e}`);
    }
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
      state.liveFollow = true;
      state.liveVersion = 0;
      state.lastJobDone = 0;
      state.liveDismissed = false;
      state.lastLiveEpisodeId = "";
      state.lastLiveBarsCount = 0;
      state.liveObservedBar = null;
      viewSeq += 1;
      $("runDialog").close();
      showToast(`已启动训练 ${data.job_id}，正在主界面实时追踪 AI 进度`);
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
      if (!res.ok) throw new Error(d.error || `HTTP ${res.status}`);
      const c = d.config || {};
      $("cfgBase").value = c.base || "";
      $("cfgModel").value = c.model || "";
      $("cfgKeyHint").textContent = c.has_key
        ? `当前状态：已配置 (${c.key_mask || "****"})`
        : "当前状态：未配置 API Key";
    } catch (e) {
      const fb = $("cfgFeedback");
      fb.className = "cfg-feedback err";
      fb.textContent = `读取模型配置失败：${e}`;
      fb.hidden = false;
      showToast(`读取模型配置失败：${e}`);
    }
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
        if (state.activeTab === "audit") renderAuditTab();
      });
    });

    // Episode 选择
    $("episodeSelect").addEventListener("change", e => {
      if (e.target.value) {
        if (state.liveJob?.running && state.liveFollow) {
          state.liveFollow = false;
          syncFollowButton();
          showToast("已暂停实时追踪，可随时点击「切回实时追踪」恢复");
        }
        loadEpisodeDetail(e.target.value);
      }
    });

    // 显式「显示结果」开关：默认关闭，遮罩局列表 net_R 与 KPI 收益。
    $("showResultsToggle")?.addEventListener("click", () => {
      state.showResults = !state.showResults;
      syncResultsToggleUI();
      loadOverview();
      loadEpisodes("", { preserveCurrent: true });
      if (state.liveJob) updateJobUI(state.liveJob);
      if (state.activeTab === "audit") renderAuditTab();
      showToast(state.showResults
        ? "已显式显示局列表净R与 KPI 结果（详情仍默认逐步因果）"
        : "已遮罩局列表净R与 KPI 结果，避免剧透");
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
        // 绝不持久化 full：刷新/切局必须回到 causal。
        localStorage.removeItem("ashare_chart_mode");
        if (mode === "causal") {
          state.viewportAutoFollow = true;
          state.showStepPostHoc = false;
        }
        syncViewModeUI();
        syncReviewModeUI();
        renderAll();
        if (mode === "full") {
          try { mainChart.timeScale().fitContent(); } catch (_) {}
        }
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

    // 弹窗打开/关闭与实时进度条按钮
    const openRun = () => { $("runDialog").showModal(); };
    $("runBtn").addEventListener("click", openRun);
    $("emptyRunBtn").addEventListener("click", openRun);
    $("startRunBtn").addEventListener("click", submitRunJob);
    $("stopRunBtn")?.addEventListener("click", stopRunJob);
    $("liveStopBtn")?.addEventListener("click", stopRunJob);
    $("liveLogsBtn")?.addEventListener("click", openRun);
    $("liveDismissBtn")?.addEventListener("click", () => {
      state.liveDismissed = true;
      $("liveTrainBar").hidden = true;
    });
    $("liveFollowBtn")?.addEventListener("click", async () => {
      state.liveFollow = !state.liveFollow;
      // 暂停/恢复都作废旧的在途实时请求，避免旧响应抢回画面。
      viewSeq += 1;
      syncFollowButton();
      if (state.liveFollow) {
        showToast("已恢复实时追踪当前 AI 训练局");
        await fetchLiveEpisode(true);
      } else {
        showToast("已暂停实时追踪，可自由浏览历史局");
      }
    });
    $("loadLatestBtn").addEventListener("click", async () => {
      if (state.latestJobEpisode) {
        state.liveFollow = false;
        syncFollowButton();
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
    // 防剧透硬约束：页面初始化绝不恢复 full；只有用户手动点击「全路径」才生效。
    state.chartMode = "causal";
    state.showStepPostHoc = false;
    localStorage.removeItem("ashare_chart_mode");
    document.querySelectorAll("#subModeGroup .seg-btn").forEach(b => {
      b.classList.toggle("active", b.dataset.sub === state.subMode);
    });
    syncViewModeUI();
    syncReviewModeUI();
    syncResultsToggleUI();
    applyColorScheme();
    bindEvents();
    updateScaleUI();
    loadOverview();
    loadEpisodes();
  }

  init();
})();
