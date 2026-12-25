/* The page. Every number, bar and letter comes from the model in engine.js. */
'use strict';
(() => {
const $ = s => document.querySelector(s), root = document.documentElement;
const { Engine, softmax, draw, seeded } = makeEngine();
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const css = n => getComputedStyle(root).getPropertyValue(n).trim();
const el = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const num = n => Math.round(n).toLocaleString('en-US');
const show = c => c === ' ' ? '\u2423' : c === '\n' ? '\u21b5' : c;            // open box for a space, bent arrow for a new line
const nameOf = c => c === ' ' ? 'a space' : c === '\n' ? 'a new line' : `\u201c${c}\u201d`;
const pct = p => p >= .995 ? '100%' : p < .001 ? '<0.1%' : (p * 100).toFixed(p < .1 ? 1 : 0) + '%';
const top = (p, k) => [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, k);
const redraw = [];                                                             // called when the theme or size changes

/* ---------- theme ---------- */
$('#theme').addEventListener('click', () => {
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark'; try { localStorage.setItem('theme', root.dataset.theme); } catch (e) { /* private mode */ }
  redraw.forEach(f => f());
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => redraw.forEach(f => f()));
let resizing = 0; addEventListener('resize', () => { cancelAnimationFrame(resizing); resizing = requestAnimationFrame(() => redraw.forEach(f => f())); });
function sharp(cv) { const d = Math.min(devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d); } const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); return [c, w, h]; }

/* ---------- the model in use ---------- */
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
function unpack(M) {
  const T = M.tensors, get = k => {
    const t = T[k]; if (t.f) return new Float32Array(bytes(t.f));
    const s = new Float32Array(bytes(t.s)), q = new Int8Array(bytes(t.q)), out = new Float32Array(q.length), n = q.length / s.length;
    for (let r = 0, i = 0; r < s.length; r++) for (let c = 0; c < n; c++, i++) out[i] = q[i] * s[r];
    return out;
  };
  const b = i => { const p = `blocks.${i}.`; return {
    qkv: get(p + 'mmha.mha.in_proj_weight'), qkvB: get(p + 'mmha.mha.in_proj_bias'), proj: get(p + 'mmha.mha.out_proj.weight'), projB: get(p + 'mmha.mha.out_proj.bias'),
    g1: get(p + 'norm1.weight'), b1: get(p + 'norm1.bias'), g2: get(p + 'norm2.weight'), b2: get(p + 'norm2.bias'),
    up: get(p + 'feedforward.0.weight'), upB: get(p + 'feedforward.0.bias'), down: get(p + 'feedforward.2.weight'), downB: get(p + 'feedforward.2.bias') }; };
  return { emb: get('embeding.weight'), head: get('unembed.weight'), headB: get('unembed.bias'), blocks: Array.from({ length: M.cfg.layers }, (_, i) => b(i)) };
}
/* model = {cfg, weights, vocab, stoi}. Everything on the page reads this one variable. */
let model = null;
function describe(cfg, weights, vocab) { return { cfg, weights, vocab, stoi: new Map(vocab.map((c, i) => [c, i])) }; }
const STRAIGHT = { '\u201c': '"', '\u201d': '"', '\u2018': "'", '\u2019': "'", '\u2014': '-', '\u2013': '-' };
const encode = (m, text) => [...text].map(c => m.stoi.get(c) ?? m.stoi.get(STRAIGHT[c])).filter(i => i > 0);

/* Writes letter after letter. When the window is full it starts again from the newest half. */
class Writer {
  constructor(m, ids) { this.m = m; this.e = Engine(m.cfg, m.weights); this.ids = ids.length ? ids.slice() : [Math.max(1, m.stoi.get('\n') || 1)]; this.ms = 0; this.avg = 0; this.scores = this.e.feed(this.ids.slice(-m.cfg.context)); }
  next(risk, random = Math.random) {
    const p = softmax(this.scores, risk); p[0] = 0; const id = draw(p, random()); this.ids.push(id);
    if (this.e.used >= this.m.cfg.context) { this.e.reset(); this.scores = this.e.feed(this.ids.slice(-(this.m.cfg.context >> 1))); return { id, p }; }
    const t = performance.now(); this.scores = this.e.step(id); this.ms = performance.now() - t; this.count = (this.count || 0) + 1;
    this.sum = (this.sum || 0) + this.ms; if (this.count >= 40) { this.avg = this.sum / this.count; this.sum = this.count = 0; }
    return { id, p };
  }
  get rate() { const ms = this.avg || (this.count ? this.sum / this.count : 0); return ms ? 1000 / ms : 0; }
  peek(risk) { const p = softmax(this.scores, risk); p[0] = 0; return p; }
}

/* ---------- the lock: candidates roll until the chosen letter lines up with the text ---------- */
const lock = (() => {
  const cv = $('#lock'), written = $('#written'); let w = null, line = [], given = '', out = '', cur = null, t0 = 0, playing = !calm.matches, seen = true, pace = 'watch', single = false, raf = 0, lastStats = 0;
  const ROWS = 7, LEN = { watch: 620, quick: 130 };
  const ease = x => x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x);
  const risk = () => +$('#risk').value;

  function start(text) {
    let ids = encode(model, text); w = new Writer(model, ids); given = w.ids.map(i => model.vocab[i]).join(''); out = '';
    line = [...given].map(c => ({ c, p: null })); cur = null; single = false; write(); stats(true); kick();
  }
  function choose() {
    const { id, p } = w.next(risk()); let rows = top(p, ROWS); if (!rows.includes(id)) rows[ROWS - 1] = id;
    return { c: model.vocab[id], p: p[id], at: rows.indexOf(id), rows: rows.map(i => ({ c: model.vocab[i], p: p[i] })) };
  }
  function settle() { line.push({ c: cur.c, p: cur.p }); if (line.length > 160) line.splice(0, line.length - 160); out += cur.c; cur = null; }
  function write() {
    const all = given + out, cut = all.length > 1400 ? all.length - 1100 : 0;
    written.replaceChildren(...(cut ? [] : [el('span', { className: 'given', textContent: given })]), document.createTextNode(cut ? all.slice(cut) : out));
    written.classList.toggle('long', false); if (written.scrollHeight > written.clientHeight + 2) written.scrollTop = written.scrollHeight;
  }
  function stats(force) {
    const now = performance.now(); if (!force && now - lastStats < 250) return; lastStats = now;
    $('#g-rate').textContent = w.rate ? num(w.rate) : '\u2013'; $('#g-ms').textContent = w.ms ? w.ms.toFixed(2) + ' ms' : '\u2013'; $('#g-see').textContent = w.e.used; $('#g-ctx').textContent = model.cfg.context;
  }

  function paint(now) {
    const [c, W, H] = sharp(cv), size = Math.max(30, Math.min(W * .052, 62)), cell = size * .64, rowH = Math.min(size * 1.18, (H - 20) / 6.2), x0 = Math.round(W * (W < 700 ? .56 : .6)), y0 = H * .4;
    const ink = css('--ink'), soft = css('--soft'), blue = css('--blue'), lineC = css('--line'), page = css('--panel');
    c.textBaseline = 'middle'; c.textAlign = 'center'; const font = s => { c.font = `400 ${s}px "Plex Mono",ui-monospace,Consolas,monospace`; };
    const f = cur ? Math.min(1, (now - t0) / (LEN[pace] || LEN.quick)) : 0, roll = cur ? ease((f - .34) / .3) : 0, slide = cur ? ease((f - .72) / .28) : 0;
    // the letters so far
    font(size); const shift = slide * cell;
    for (let i = line.length - 1, x = x0 - cell - shift; i >= 0 && x > -cell; i--, x -= cell) {
      const { c: ch, p } = line[i], fade = Math.min(1, (x + cell) / (W * .16)); c.globalAlpha = Math.max(0, fade) * (ch === '\n' ? .4 : 1);
      if (ch !== ' ') { c.fillStyle = p === null ? soft : ink; c.fillText(show(ch), x, y0); }
      if (p !== null) { const h = 3 + p * 44; c.globalAlpha = Math.max(0, fade); c.fillStyle = blue; c.fillRect(x - cell * .36, y0 + size * .72, cell * .72, h); }
    }
    c.globalAlpha = 1;
    // the next slot: rows of candidates; row `at` is rolled to the reading line
    const rows = cur ? cur.rows : top(w.peek(risk()), ROWS).map((i, k, a) => ({ c: model.vocab[i], p: null, i })); let peek = cur ? null : w.peek(risk());
    const barW = Math.min(W - x0 - cell * 1.6 - 74, 440), offset = roll * (cur ? cur.at : 0);
    c.strokeStyle = lineC; c.lineWidth = 1.5; c.fillStyle = page; if (slide < 1) { c.globalAlpha = 1 - slide; c.beginPath(); c.roundRect(x0 - cell * .56, y0 - rowH * .52, cell * 1.12, rowH * 1.04, 8); c.stroke(); }
    rows.forEach((r, k) => {
      const y = y0 + (k - offset) * rowH, picked = cur && k === cur.at, p = r.p ?? peek[r.i], away = Math.abs(y - y0) / rowH; if (y < -rowH || y > H + rowH) return;
      const base = Math.max(.12, 1 - away * .17), a = picked ? 1 : base * (1 - slide); if (a <= 0) return;
      const x = x0 - (picked ? shift : 0); c.globalAlpha = a; font(size); c.textAlign = 'center'; c.fillStyle = picked && roll > .5 ? blue : ink; c.fillText(show(r.c), x, y);
      c.globalAlpha = a * (1 - slide); const grow = cur && pace === 'watch' ? ease(f / .2) : 1, bw = Math.max(2, p * barW * grow); c.fillStyle = picked && roll > .5 ? blue : soft; c.globalAlpha *= picked && roll > .5 ? 1 : .55; c.beginPath(); c.roundRect(x0 + cell * .95, y - 5, bw, 10, [0, 4, 4, 0]); c.fill();
      c.globalAlpha = a * (1 - slide); font(15); c.textAlign = 'left'; c.fillStyle = soft; c.fillText(pct(p), x0 + cell * .95 + bw + 9, y);
    });
    c.globalAlpha = 1;
  }
  function frame(now) {
    raf = 0; if (!w) return;
    if (playing || single || cur) {
      if (pace === 'full' && playing && !single) {
        if (cur) settle(); const until = performance.now() + 9; let n = 0;
        while (performance.now() < until && n++ < 400) { cur = choose(); settle(); }
        write();
      } else {
        if (!cur) { cur = choose(); t0 = now; }
        else if (now - t0 >= (LEN[pace] || LEN.quick)) { settle(); write(); if (single) single = false; else if (playing) { cur = choose(); t0 = now; } }
      }
      stats();
    }
    paint(now); if (seen && !document.hidden && (playing || single || cur)) raf = requestAnimationFrame(frame);
  }
  const kick = () => { if (!raf && w) raf = requestAnimationFrame(frame); };
  function setPlaying(on) { playing = on; $('#pause span').textContent = on ? 'Pause' : 'Play'; $('#pause use').setAttribute('href', on ? '#i-pause' : '#i-play'); kick(); }
  $('#pause').addEventListener('click', () => setPlaying(!playing));
  $('#one').addEventListener('click', () => { if (playing) setPlaying(false); if (cur) { settle(); write(); } single = true; kick(); });
  document.querySelectorAll('[name=pace]').forEach(r => r.addEventListener('change', () => { pace = r.value; if (!playing) setPlaying(true); }));
  $('#risk').addEventListener('input', () => { $('#riskout').textContent = risk().toFixed(1); kick(); });
  $('#promptform').addEventListener('submit', e => { e.preventDefault(); if (model) { start($('#prompt').value); setPlaying(true); } });
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen) { t0 = cur ? Math.max(t0, performance.now() - 1) : t0; kick(); } }).observe(cv);
  document.addEventListener('visibilitychange', kick); redraw.push(kick); setPlaying(playing);
  document.fonts?.ready.then(kick);
  return { start };
})();

/* ---------- inside one guess ---------- */
const inside = (() => {
  const box = $('#probe'); let T = null, focus = -1, tally = null, timer = 0;
  const L = $('#a-layer'), Hd = $('#a-head');
  function setup() {
    const { layers, heads, width, vocab } = model.cfg; L.replaceChildren(...Array.from({ length: layers }, (_, i) => new Option(i + 1, i))); Hd.replaceChildren(new Option('All together', -1), ...Array.from({ length: heads }, (_, i) => new Option(i + 1, i)));
    document.querySelectorAll('[data-f=vocab]').forEach(e => e.textContent = vocab); document.querySelectorAll('[data-f=width]').forEach(e => e.textContent = width);
    run();
    // open on the head that is looking most firmly at one earlier letter
    const n = T.ids.length; let best = 0; T.steps[n - 1].att.forEach((m, l) => { for (let h = 0; h < heads; h++) for (let s = 0; s < n - 1; s++) if (m[h * n + s] > best) { best = m[h * n + s]; L.value = l; Hd.value = h; } }); drawAttn();
  }
  function run() {
    let ids = encode(model, box.value).slice(-Math.min(64, model.cfg.context)); if (!ids.length) ids = [Math.max(1, model.stoi.get('\n') || 1)];
    const e = Engine(model.cfg, model.weights), steps = []; let scores; for (const id of ids) { const tr = {}; scores = e.step(id, tr).slice(); steps.push(tr); }
    T = { ids, chars: ids.map(i => model.vocab[i]), steps, scores, e }; focus = ids.length - 1; tally = null;
    drawIds(); drawMaps(); drawAttn(true); drawLens(); drawOdds();
  }
  function drawIds() { $('#ids').replaceChildren(...T.ids.map((id, i) => el('span', { className: i === T.ids.length - 1 ? 'last' : '' }, el('b', { textContent: show(T.chars[i]) }), el('i', { textContent: id })))); }

  function drawMaps() {
    const C = model.cfg.width, n = T.ids.length, w = model.weights, parse = s => { const m = s.match(/\w\w/g).map(h => parseInt(h, 16)); return m; };
    const hex = v => { const c = css(v); return parse(c.length === 4 ? c.replace(/\w/g, '$&$&') : c); }, mid = hex('--panel'), hi = hex('--blue'), lo = hex('--orange');
    [['#m-letter', (t, i) => w.emb[T.ids[t] * C + i]], ['#m-pos', (t, i) => T.e.pe[t * C + i]], ['#m-sum', (t, i) => w.emb[T.ids[t] * C + i] + T.e.pe[t * C + i]]].forEach(([id, at]) => {
      const cv = $(id); cv.width = C; cv.height = n; const c = cv.getContext('2d'), im = c.createImageData(C, n);
      for (let t = 0, k = 0; t < n; t++) for (let i = 0; i < C; i++, k += 4) { const v = Math.max(-1, Math.min(1, at(t, i) / 1.6)), to = v > 0 ? hi : lo, a = Math.abs(v); for (let j = 0; j < 3; j++) im.data[k + j] = mid[j] + (to[j] - mid[j]) * a; im.data[k + 3] = 255; }
      c.putImageData(im, 0, 0);
    });
  }

  function weights() {
    const maps = T.steps[focus].att[+L.value], n = focus + 1, h = +Hd.value, H = model.cfg.heads, a = new Float32Array(n);
    for (let s = 0; s < n; s++) if (h < 0) { for (let k = 0; k < H; k++) a[s] += maps[k * n + s] / H; } else a[s] = maps[h * n + s];
    return a;
  }
  function drawAttn(build) {
    const row = $('#attn .cells'), svg = $('#attn svg');
    if (build) row.replaceChildren(...T.chars.map((c, i) => { const b = el('button', { type: 'button', textContent: show(c) }); b.setAttribute('aria-label', `Letter ${i + 1}, ${nameOf(c)}`); const go = () => { if (focus !== i) { focus = i; drawAttn(); } }; b.addEventListener('pointerenter', go); b.addEventListener('focus', go); b.addEventListener('click', go); return b; }));
    const frame = $('#attn'); frame.style.setProperty('--w', T.chars.length * 1.4 + 'rem'); if (build) frame.scrollLeft = 1e5;
    const a = weights(), W = row.clientWidth, H = svg.clientHeight, n = T.chars.length, x = i => (i + .5) * W / n; let arcs = '';
    [...row.children].forEach((b, i) => { const v = i <= focus ? a[i] : 0; b.style.setProperty('--a', Math.min(1, v * 1.6)); b.classList.toggle('hot', v > .35); b.classList.toggle('on', i === focus); b.classList.toggle('future', i > focus); });
    a.forEach((v, i) => { if (v < .02 || i === focus) return; const h = Math.min(H - 4, 18 + Math.abs(x(focus) - x(i)) * .42); arcs += `<path d="M${x(focus)} ${H}C${x(focus)} ${H - h * 1.3} ${x(i)} ${H - h * 1.3} ${x(i)} ${H}" stroke-width="${1 + v * 9}" opacity="${Math.min(1, .2 + v * 1.2)}"/>`; });
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.innerHTML = arcs;
    const best = top(a, 3).filter(i => a[i] > .04);
    $('#attn-say').textContent = `Letter ${focus + 1}, ${nameOf(T.chars[focus])}, reads mostly from ` + best.map(i => `${i === focus ? 'itself' : nameOf(T.chars[i]) + ' at ' + (i + 1)} (${pct(a[i])})`).join(', ') + '.' + (focus < T.chars.length - 1 ? ' Faded letters come later, so it cannot see them.' : '');
  }

  function drawLens() {
    const after = T.steps.at(-1).after, names = ['Before any layer', ...after.slice(1).map((_, i) => i + 2 === after.length ? `After layer ${i + 1}, final` : `After layer ${i + 1}`)];
    $('#lens').replaceChildren(...after.map((v, k) => {
      const p = softmax(T.e.lens(v), 1); p[0] = 0; const best = top(p, 5), d = el('div'); d.setAttribute('aria-hidden', 'true');
      best.forEach(i => { const c = el('i', { textContent: p[i] > .045 ? show(model.vocab[i]) : '' }); c.title = `${nameOf(model.vocab[i])} ${pct(p[i])}`; c.style.flexBasis = p[i] * 100 + '%'; d.append(c); });
      return el('div', { className: 'lens-row' }, el('span', { textContent: names[k] }), d, el('span', { className: 'vh', textContent: best.slice(0, 3).map(i => `${nameOf(model.vocab[i])} ${pct(p[i])}`).join(', ') }));
    }));
  }

  const probs = () => { const p = softmax(T.scores, +$('#t').value); p[0] = 0; return p; };
  function drawOdds() {
    const p = probs(), list = top(p, 10), box = $('#odds');
    if (box.children.length !== list.length) box.replaceChildren(...list.map(() => el('div', {}, el('b'), el('span', {}, el('i'), el('u', { hidden: true })), el('em'))));
    list.forEach((i, k) => { const [b, s, e] = box.children[k].children; b.textContent = show(model.vocab[i]); s.children[0].style.setProperty('--p', p[i]); e.textContent = pct(p[i]); s.children[1].hidden = !tally; if (tally) s.children[1].style.setProperty('--n', tally[i] / tally.n); });
  }
  let rolling = 0;
  $('#roll').addEventListener('click', () => {
    if (!model) return; cancelAnimationFrame(rolling); const p = probs(); tally = new Float32Array(p.length); tally.n = 0;
    const go = () => { if (!tally) return; for (let k = 0; k < (calm.matches ? 100 : 2); k++) { tally[draw(p, Math.random())]++; tally.n++; } drawOdds(); const best = top(tally, 1)[0]; $('#odds-say').textContent = `${tally.n} draws. ${nameOf(model.vocab[best])[0].toUpperCase() + nameOf(model.vocab[best]).slice(1)} came up ${tally[best]} times; the model gave it ${pct(p[best])}.`; if (tally.n < 100) rolling = requestAnimationFrame(go); };
    go();
  });
  $('#t').addEventListener('input', () => { $('#t-out').textContent = (+$('#t').value).toFixed(1); tally = null; if (T) drawOdds(); });
  box.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => model && run(), 40); });
  L.addEventListener('change', () => drawAttn()); Hd.addEventListener('change', () => drawAttn());
  redraw.push(() => { if (T) { drawMaps(); drawAttn(); } });
  return { setup };
})();

/* ---------- the race: the same model with and without its memory ---------- */
(() => {
  const FULL = 120; let N = FULL; const PROMPT = '"I can see nothing," said I, ', btn = $('#race'); let workers = [], lanes = [], url = '';
  /* Runs inside a worker, so the page stays smooth while the slow lane works. */
  const body = `onmessage=({data:{cfg,weights,ids,total,keep}})=>{const {Engine,softmax,draw,seeded}=makeEngine(),e=Engine(cfg,weights),r=seeded(11);
    for(let i=0;i<20;i++){e.reset();e.feed(ids)}                       // let the browser optimise the code first, for both lanes
    e.reset();e.multiplications=0;let all=ids.slice(),t=performance.now(),last=t,s=e.feed(all),fresh=[];const start=t;
    for(let n=1;n<=total;n++){const p=softmax(s,.6);p[0]=0;const id=draw(p,r());all.push(id);fresh.push(id);
      if(n<total){if(keep)s=e.step(id);else{e.reset();s=e.feed(all)}}
      const now=performance.now();if(now-last>60||n===total){postMessage({fresh,n,ms:now-start,mult:e.multiplications,done:n===total});fresh=[];last=now}}}`;
  const lane = (id, keep) => ({ keep, box: $(id), n: 0, big: $(id + ' .n'), cv: $(id + ' canvas'), work: $(id + ' .work'), text: $(id + ' .lane-text') });
  function paint(l) {
    const [c, W, H] = sharp(l.cv), band = l.cv.closest('.band'), col = n => getComputedStyle(band).getPropertyValue(n), bw = W / N, max = N + PROMPT.length;
    for (let i = 0; i < N; i++) { const h = l.keep ? 1 : (i + PROMPT.length) / max * (H - 2); c.fillStyle = col(i < l.n ? (l.keep ? '--blue' : '--orange') : '--line'); const hh = Math.max(3, h); c.fillRect(i * bw, H - hh, Math.max(1, bw - 1), hh); }
  }
  function reset() { lanes.forEach(l => { l.n = 0; l.big.textContent = '\u2013'; l.text.textContent = PROMPT; l.work.textContent = l.keep ? 'Each bar is one new letter. Its height is how many letters were read to get it: always one.' : 'Here the height grows, because every letter before it is read again.'; paint(l); }); }
  function go() {
    workers.forEach(w => w.terminate()); const seedIds = encode(model, PROMPT).slice(-(model.cfg.context >> 2)); N = Math.min(FULL, model.cfg.context - seedIds.length); reset(); btn.disabled = true; let left = 2;
    url = url || URL.createObjectURL(new Blob([makeEngine.toString() + ';' + body], { type: 'text/javascript' }));
    workers = lanes.map(l => {
      const w = new Worker(url); w.onerror = () => { l.work.textContent = 'This browser would not start the race.'; btn.disabled = false; };
      w.onmessage = ({ data: d }) => {
        l.n = d.n; l.big.textContent = num(d.n / d.ms * 1000); l.text.textContent += d.fresh.map(i => model.vocab[i]).join(''); paint(l);
        l.work.textContent = `${d.done ? 'Finished' : 'Written'} ${d.n} letters in ${d.ms < 1000 ? num(d.ms) + ' ms' : (d.ms / 1000).toFixed(1) + ' s'}, about ${(d.mult / d.n / 1e6).toFixed(1)} million multiplications for each one.`;
        if (d.done) { w.terminate(); if (!--left) { btn.disabled = false; btn.querySelector('span').textContent = 'Race again'; } }
      };
      w.postMessage({ cfg: model.cfg, weights: model.weights, ids: seedIds, total: N, keep: l.keep }); return w;
    });
  }
  lanes = [lane('#lane-new', true), lane('#lane-old', false)]; reset(); redraw.push(() => lanes.forEach(paint));
  btn.addEventListener('click', () => model && go());
})();

/* ---------- a small line chart, shared by the two loss curves ---------- */
function chart(box, { thin, main, dots, onDot, xLabel, h = 300 }) {
  const W = Math.max(280, box.clientWidth), H = h, m = { l: 34, r: 12, t: 10, b: 34 }, pts = [...(thin || []), ...(main || [])]; if (!pts.length) { box.replaceChildren(); return; }
  const X = Math.max(...pts.map(p => p[0]), 1), Y1 = Math.ceil(Math.max(...pts.map(p => p[1])) * 2) / 2, Y0 = Math.min(1, Math.floor(Math.min(...pts.map(p => p[1])) * 2) / 2), x = v => m.l + v / X * (W - m.l - m.r), y = v => m.t + (Y1 - v) / (Y1 - Y0) * (H - m.t - m.b);
  const path = a => a.map((p, i) => (i ? 'L' : 'M') + x(p[0]).toFixed(1) + ' ' + y(p[1]).toFixed(1)).join(''); let g = '';
  const gap = Y1 - Y0 > 2 ? 1 : .5; for (let v = Math.ceil(Y0 / gap) * gap; v <= Y1 + 1e-6; v += gap) g += `<path class="grid" d="M${m.l} ${y(v)}H${W - m.r}"/><text x="0" y="${y(v) + 4}">${v.toFixed(gap < 1 ? 1 : 0)}</text>`;
  const st = [1, 2, 5].flatMap(k => [1, 10, 100, 1000, 1e4].map(t => k * t)).sort((a, b) => a - b).find(s => X / s <= 5) || X; for (let v = 0; v <= X; v += st) g += `<text x="${x(v)}" y="${H - 12}" text-anchor="${v ? 'middle' : 'start'}">${num(v)}</text>`;
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${xLabel}">${g}<text x="${W - m.r}" y="${H + 4}" text-anchor="end">${xLabel}</text>${thin ? `<path class="thin" d="${path(thin)}"/>` : ''}${main ? `<path class="main" d="${path(main)}"/>` : ''}${(dots || []).map((d, i) => `<circle class="${onDot ? 'dot' : 'tdot'}" data-i="${i}" cx="${x(d[0])}" cy="${y(d[1])}" r="${onDot ? 6 : 4.5}"/>`).join('')}</svg>`;
  if (onDot) box.firstChild.addEventListener('pointermove', e => { const r = box.firstChild.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * W; let b = 0; dots.forEach((d, i) => { if (Math.abs(x(d[0]) - px) < Math.abs(x(dots[b][0]) - px)) b = i; }); onDot(b); });
}

/* ---------- what it wrote as it learned ---------- */
function learning(M) {
  const S = M.snapshots, s = $('#snap'); let on = -1; s.max = S.length - 1;
  const pick = i => { if (i === on) return; on = i; s.value = i; const d = S[i], e = d.step / M.log.perEpoch; $('#snap-step').textContent = d.step ? `Step ${num(d.step)}` + (e >= 1 ? `, after ${Math.round(e)} passes over the text`.replace('1 passes', '1 pass') : '') : 'Before training'; $('#snap-loss').textContent = `Loss ${d.loss.toFixed(2)}`; $('#snap-text').textContent = d.text; s.setAttribute('aria-valuetext', $('#snap-step').textContent); document.querySelectorAll('#curve .dot').forEach((c, k) => c.classList.toggle('on', k === i)); };
  const paint = () => { chart($('#curve'), { main: M.log.test, dots: S.map(d => [d.step, d.loss]), onDot: pick, xLabel: 'training steps' }); const k = on < 0 ? S.length - 1 : on; on = -1; pick(k); };
  s.addEventListener('input', () => pick(+s.value)); redraw.push(paint); paint();
}

function facts(M) {
  const c = M.cfg; $('#facts').replaceChildren(...[[num(M.params), 'numbers learned in training'], [c.layers + ' layers', `with ${c.heads} attention heads each`], [c.context + ' letters', 'is as far back as it can see'], [(M.chars / 1e6).toFixed(1) + ' million', 'characters of text to learn from'],
    [String(c.vocab - 1), 'different characters it knows'], [M.test.toFixed(2), `test loss; random guessing would score ${M.guess.toFixed(2)}`], [Math.exp(-M.test).toFixed(2).replace('0.', '') + '%', 'typical probability it gives to the right next letter'], ['1.1 MB', 'is all your browser had to load for the model']].map(([b, s]) => el('div', {}, el('b', { textContent: b }), el('span', { textContent: s }))));
}

/* ---------- start ---------- */
function use(m) { model = m; inside.setup(); lock.start($('#prompt').value); }
window.CharGPTPage = { use, describe, chart, Writer, encode, redraw, num, el };
window.modelReady = () => { const M = window.CHARGPT_MODEL; if (!M || model) return; use(describe(M.cfg, unpack(M), M.vocab)); learning(M); facts(M); };
window.modelFailed = () => { $('#written').textContent = 'The model file, assets/js/model.js, did not load. Reload the page to try again.'; };
window.modelReady();

/* The trainer and its library are large, so they load only when someone gets near that section. */
new IntersectionObserver((e, o) => { if (e.some(x => x.isIntersecting)) { o.disconnect(); document.body.append(el('script', { src: 'assets/js/trainer.js' })); } }, { rootMargin: '600px' }).observe($('#train'));
})();
