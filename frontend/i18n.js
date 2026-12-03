// Idioma de la página. El texto se escribe en español; en inglés se traduce al mostrarse,
// con el diccionario de i18n_en.js (texto de la página, mensajes del servidor y gráficas).
(() => {
  const KEY = "springplot_lang";
  let lang = "es";
  try { if (localStorage.getItem(KEY) === "en") lang = "en"; } catch (e) { /* sin almacenamiento */ }

  const norm = s => s.replace(/\s+/g, " ").trim();
  const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const NUM = "([-+−]?(?:\\d+(?:\\.\\d+)?|\\.\\d+)(?:[eE][-+]?\\d+)?|—)";
  const EXACT = new Map(), RULES = [], CACHE = new Map(), MISSING = new Set();
  // texto que todavía parece español (para revisar el diccionario)
  const SPANISH = /[áéíóúñ¿¡]|\b(de|del|la|las|los|el|que|con|para|por|una|se|sin|es|al|como|más|está|están)\b/i;

  // Cada entrada es [español, inglés]. {n} es un número y {s} un texto; en inglés, {1}, {2}… los repiten
  // y {t1}, {t2}… los traducen. Las entradas sin marcas también se reemplazan dentro de textos más largos.
  function build(pairs) {
    for (const [es, en] of pairs) {
      const k = norm(es);
      const head = /^\p{L}/u.test(k) ? "(?<!\\p{L})" : "", tail = /\p{L}$/u.test(k) ? "(?!\\p{L})" : "";
      if (!/\{[ns]\}/.test(k)) {
        EXACT.set(k, en);
        if (k.length >= 8) RULES.push({re:new RegExp(head + reEsc(k) + tail, "gu"), en, len:k.length});
        continue;
      }
      const parts = k.split(/(\{[ns]\})/);
      const re = parts.map((p, i) => p === "{n}" ? NUM : p === "{s}" ? (i === parts.length - 2 && !parts[i + 1] ? "(.+)$" : "(.+?)") : reEsc(p)).join("");
      RULES.push({re:new RegExp(head + re + tail, "gu"), en, len:k.length});
    }
    RULES.sort((a, b) => b.len - a.len);
  }
  const fill = (en, g) => en.replace(/\{(t?)(\d)\}/g, (_, t, i) => t ? tr(g[i - 1] || "") : (g[i - 1] ?? ""));

  function tr(s) {
    if (lang !== "en" || typeof s !== "string") return s;
    const n = norm(s);
    if (!/\p{L}/u.test(n)) return s;
    let out = CACHE.get(n);
    if (out === undefined) {
      out = EXACT.get(n);
      if (out === undefined) {
        out = n;
        for (const r of RULES) if (r.re.test(out)) { r.re.lastIndex = 0; out = out.replace(r.re, (...m) => fill(r.en, m.slice(1, -2))); }
      }
      CACHE.set(n, out);
      if (SPANISH.test(out)) MISSING.add(n);
    }
    if (out === n) return s;
    return s.match(/^\s*/)[0] + out + s.match(/\s*$/)[0];
  }

  // Texto de la página
  const SKIP = "script,style,.js-plotly-plot,.katex,#prevt,#fname,#xc,#yc,#y2c,#sheet,#sample,.notr,.l-es,.l-en";
  const ATTRS = ["title", "placeholder", "aria-label"];
  const TXT = new WeakMap(), ATT = new WeakMap();
  function doText(n) {
    const p = n.parentElement;
    if (!p || p.closest(SKIP)) return;
    const i = TXT.get(n), es = i && n.data === i[1] ? i[0] : n.data, want = tr(es);
    TXT.set(n, [es, want]);
    if (n.data !== want) n.data = want;
  }
  function doAttrs(el) {
    let m = ATT.get(el);
    for (const a of ATTRS) {
      if (!el.hasAttribute(a)) continue;
      if (!m) ATT.set(el, m = {});
      const v = el.getAttribute(a), i = m[a], es = i && v === i[1] ? i[0] : v, want = tr(es);
      m[a] = [es, want];
      if (v !== want) el.setAttribute(a, want);
    }
  }
  function walk(root) {
    if (root.nodeType === 3) return doText(root);
    if (root.nodeType !== 1 || root.closest(SKIP)) return;
    doAttrs(root);
    const w = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT,
      {acceptNode:x => x.nodeType === 1 && x.matches(SKIP) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT});
    for (let x = w.nextNode(); x; x = w.nextNode()) x.nodeType === 3 ? doText(x) : doAttrs(x);
  }
  const obs = new MutationObserver(recs => {
    for (const r of recs) {
      if (r.type === "childList") r.addedNodes.forEach(walk);
      else if (r.type === "characterData") doText(r.target);
      else if (r.type === "attributes") doAttrs(r.target);
    }
  });
  const watch = () => obs.observe(document.body, {childList:true, subtree:true, characterData:true, attributes:true, attributeFilter:ATTRS});

  // Gráficas: nombres de las curvas, títulos y textos de ayuda
  const BACK = new Map();
  const fwd = s => { const e = tr(s); if (e !== s) BACK.set(e, s); return e; };
  const back = s => BACK.get(s) ?? s;
  function relabelLayout(o, f, depth) {
    if (!o || typeof o !== "object" || depth > 4) return;
    for (const k of Object.keys(o)) {
      const v = o[k];
      if ((k === "title" || k === "text") && typeof v === "string") o[k] = f(v);
      else if (Array.isArray(v)) { if (k === "annotations") v.forEach(a => relabelLayout(a, f, depth + 1)); }
      else if (v && typeof v === "object" && !(v instanceof Node)) relabelLayout(v, f, depth + 1);
    }
  }
  function relabel(data, layout, f) {
    (data || []).forEach(t => {
      if (typeof t.name === "string") t.name = f(t.name);
      if (typeof t.hovertemplate === "string") t.hovertemplate = f(t.hovertemplate);
      if (t.colorbar) relabelLayout(t.colorbar, f, 0);
    });
    relabelLayout(layout, f, 0);
  }
  let reactOrig = null;
  function patchPlotly() {
    if (typeof Plotly === "undefined" || Plotly.__i18n) return;
    Plotly.__i18n = true;
    reactOrig = Plotly.react.bind(Plotly);
    for (const fn of ["newPlot", "react"]) {
      const orig = Plotly[fn].bind(Plotly);
      Plotly[fn] = (gd, data, layout, config) => { if (lang === "en" && Array.isArray(data)) relabel(data, layout, fwd); return orig(gd, data, layout, config); };
    }
    const toImg = Plotly.toImage.bind(Plotly);
    Plotly.toImage = (fig, opts) => { if (lang === "en" && fig && !(fig instanceof Node) && Array.isArray(fig.data)) relabel(fig.data, fig.layout, fwd); return toImg(fig, opts); };
  }
  // ancho de las columnas de la leyenda con los nombres nuevos
  function legendWidth(gd) {
    const lg = gd.layout && gd.layout.legend;
    if (!lg || lg.entrywidthmode !== "pixels") return;
    const ctx = (legendWidth.c ||= document.createElement("canvas").getContext("2d"));
    ctx.font = '12.5px "Public Sans", sans-serif';
    const names = gd.data.filter(t => t.showlegend !== false && t.name).map(t => String(t.name).replace(/<[^>]+>/g, ""));
    lg.entrywidth = Math.ceil(Math.max(60, ...names.map(s => ctx.measureText(s).width)) + 10);
  }

  const hooks = [];
  let titleEs = null;
  function setLang(l) {
    lang = l === "en" ? "en" : "es";
    try { localStorage.setItem(KEY, lang); } catch (e) { /* sin almacenamiento */ }
    document.documentElement.lang = lang;
    if (titleEs === null) titleEs = document.title;
    document.title = tr(titleEs);
    document.querySelectorAll("[data-lang]").forEach(b => { b.classList.toggle("on", b.dataset.lang === lang); b.setAttribute("aria-pressed", b.dataset.lang === lang); });
    if (lang === "en") { walk(document.body); watch(); } else { obs.disconnect(); walk(document.body); }
    patchPlotly();
    document.querySelectorAll(".js-plotly-plot").forEach(gd => {
      if (!gd.data || !reactOrig) return;
      relabel(gd.data, gd.layout, lang === "en" ? fwd : back);
      legendWidth(gd);
      reactOrig(gd, gd.data, gd.layout).then(() => { if (window.fitLegend && gd.id) window.fitLegend(gd.id); });
    });
    hooks.forEach(h => { try { h(lang); } catch (e) { console.error(e); } });
  }

  window.I18N = {
    tr, setLang, build, missing:MISSING,
    get lang() { return lang; },
    onChange:h => hooks.push(h),
    init() {
      build(window.I18N_EN || []);
      document.querySelectorAll("[data-lang]").forEach(b => b.onclick = () => { if (b.dataset.lang !== lang) setLang(b.dataset.lang); });
      patchPlotly();
      setLang(lang);
    },
  };
})();
