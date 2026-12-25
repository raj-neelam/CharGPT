/* Train CharGPT in the browser with TensorFlow.js.
   The model is the notebook's (post-norm blocks, sinusoidal positions, GELU), so a trained one runs in engine.js.
   Kept fast by: batches cut from one Int32Array, loss read back only now and then, one shared mask,
   and samples written by engine.js, which remembers earlier letters, instead of a full GPU pass per letter. */
'use strict';
(() => {
  const { describe, chart, Writer, encode, redraw, num, el, use } = window.CharGPTPage, $ = s => document.querySelector(s);
  const load = src => new Promise((ok, no) => document.head.append(el('script', { src, onload: ok, onerror: () => no(new Error('Could not load ' + src)) })));
  const once = {}, need = src => once[src] ||= load(src);
  const pause = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });   // unlike setTimeout, no forced 4 ms wait

  /* ---------- the model ---------- */
  function build(cfg) {
    const { vocab: V, width: C, context: N, layers: L, heads: H, ff: F } = cfg, D = C / H;
    const glorot = (i, o) => tf.variable(tf.randomUniform([i, o], -Math.sqrt(6 / (i + o)), Math.sqrt(6 / (i + o)))), zero = n => tf.variable(tf.zeros([n])), one = n => tf.variable(tf.ones([n]));
    const even = (i, o) => tf.variable(tf.randomUniform([i, o], -1 / Math.sqrt(i), 1 / Math.sqrt(i)));           // PyTorch's default for a linear layer
    const p = { emb: tf.variable(tf.randomNormal([V, C])), head: even(C, V), headB: zero(V), blocks: Array.from({ length: L }, () => ({ qkv: glorot(C, 3 * C), qkvB: zero(3 * C), proj: even(C, C), projB: zero(C), g1: one(C), b1: zero(C), g2: one(C), b2: zero(C), up: even(C, F), upB: zero(F), down: even(F, C), downB: zero(C) })) };
    const pos = tf.keep(tf.tidy(() => { const a = new Float32Array(N * C); for (let t = 0; t < N; t++) for (let i = 0; i < C; i += 2) { const k = t * Math.exp(-i * Math.log(10000) / C); a[t * C + i] = Math.sin(k); a[t * C + i + 1] = Math.cos(k); } return tf.tensor(a, [1, N, C]); }));
    const mask = tf.keep(tf.tidy(() => tf.sub(1, tf.linalg.bandPart(tf.ones([N, N]), -1, 0)).mul(-1e9)));
    const norm = (x, g, b) => { const d = x.sub(x.mean(-1, true)); return d.mul(d.square().mean(-1, true).add(1e-5).rsqrt()).mul(g).add(b); };
    const gelu = x => x.mul(x.mul(Math.SQRT1_2).erf().add(1)).mul(.5);
    function forward(ids, B, drop) {
      const cut = x => drop ? tf.dropout(x, drop) : x, S = Math.sqrt(D);
      let x = tf.gather(p.emb, ids.flatten()).reshape([B, N, C]).add(pos).reshape([B * N, C]);
      for (const b of p.blocks) {
        const [q, k, v] = tf.split(x.matMul(b.qkv).add(b.qkvB), 3, 1).map(t => t.reshape([B, N, H, D]).transpose([0, 2, 1, 3]));
        const a = q.matMul(k, false, true).div(S).add(mask).softmax(-1).matMul(v).transpose([0, 2, 1, 3]).reshape([B * N, C]);
        x = norm(x.add(cut(a.matMul(b.proj).add(b.projB))), b.g1, b.b1);
        x = norm(x.add(cut(gelu(x.matMul(b.up).add(b.upB)).matMul(b.down).add(b.downB))), b.g2, b.b2);
      }
      return x.matMul(p.head).add(p.headB);
    }
    const all = [p.emb, p.head, p.headB, ...p.blocks.flatMap(b => Object.values(b))];
    return {
      cfg, forward, all, params: all.reduce((s, v) => s + v.size, 0),
      /* Copy the weights out for engine.js, which stores matrices as [out][in]. */
      async weights() {
        const get = async v => { if (v.rank < 2 || v === p.emb) return new Float32Array(await v.data()); const t = v.transpose(), d = new Float32Array(await t.data()); t.dispose(); return d; };
        const blocks = []; for (const b of p.blocks) { const o = {}; for (const k in b) o[k] = await get(b[k]); blocks.push(o); }
        return { emb: await get(p.emb), head: await get(p.head), headB: await get(p.headB), blocks };
      },
      dispose() { tf.dispose([...all, pos, mask]); }
    };
  }

  /* ---------- text ---------- */
  const corpus = $('#corpus'), form = $('#settings'), say = (t) => { $('#status').textContent = t; };
  let text = '', net = null, run = null, opt = null, vocab = [], thin = [], main = [], tests = [], stepNo = 0, passNo = 0, stopping = false, busy = false;
  const setText = (t, from) => { corpus.value = t; measure(from); };
  function measure(from) { text = corpus.value.replace(/\r\n?/g, '\n'); $('#corpus-say').textContent = text ? `${num(text.length)} characters, ${new Set(text).size} different ones${from ? ', from ' + from : ''}.` + (text.length < 20000 ? ' That is short, so expect it to memorise.' : text.length > 2e6 ? ' That is a lot for a browser; one pass will take a while.' : '') : 'A few hundred thousand characters work well.'; }
  const stories = async () => { await need('assets/js/stories.js'); setText(window.CHARGPT_STORIES, 'the first Sherlock Holmes stories'); };
  $('#use-stories').addEventListener('click', () => stories().catch(e => say(e.message)));
  corpus.addEventListener('input', () => measure());
  async function read(f) {
    if (!f) return; const kind = f.name.split('.').pop().toLowerCase();
    try {
      if (kind === 'pdf') {
        const base = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf'; await need(base + '.min.js'); pdfjsLib.GlobalWorkerOptions.workerSrc = base + '.worker.min.js';
        const doc = await pdfjsLib.getDocument({ data: await f.arrayBuffer() }).promise, out = []; for (let i = 1; i <= doc.numPages; i++) out.push((await (await doc.getPage(i)).getTextContent()).items.map(s => s.str).join(' ')); setText(out.join('\n'), f.name);
      } else if (kind === 'json') { const flat = o => typeof o === 'string' ? o : o && typeof o === 'object' ? Object.values(o).map(flat).filter(Boolean).join('\n') : ''; const t = await f.text(); let v = t; try { v = flat(JSON.parse(t)); } catch (e) { /* use it as plain text */ } setText(v, f.name); }
      else setText(await f.text(), f.name);
    } catch (e) { say(`Could not read ${f.name}. Try saving it as a .txt file.`); }
  }
  $('#file').addEventListener('change', e => { read(e.target.files[0]); e.target.value = ''; });
  corpus.addEventListener('dragover', e => { e.preventDefault(); corpus.classList.add('over'); }); corpus.addEventListener('dragleave', () => corpus.classList.remove('over'));
  corpus.addEventListener('drop', e => { corpus.classList.remove('over'); if (e.dataTransfer.files[0]) { e.preventDefault(); read(e.dataTransfer.files[0]); } });

  /* ---------- settings ---------- */
  const val = k => +form.elements[k].value;
  const conf = V => ({ vocab: V, width: val('width'), context: val('context'), layers: val('layers'), heads: val('heads'), ff: val('width') * val('ffMul') });
  function size() { const c = conf(77), C = c.width, n = c.vocab * C * 2 + c.vocab + c.layers * (4 * C * C + 4 * C + 4 * C + 2 * C * c.ff + c.ff + C); $('#size-say').textContent = `About ${num(n)} numbers to learn. The model at the top of the page has 812,877.`; }
  form.addEventListener('input', size); size();

  /* ---------- training ---------- */
  const plot = () => chart($('#t-curve'), { thin, main, dots: tests, xLabel: 'steps, orange marks are held-out loss', h: 210 });
  redraw.push(() => main.length && plot());
  function cutter(data, N, B) { const x = new Int32Array(B * N), y = new Int32Array(B * N); return starts => { for (let b = 0; b < B; b++) { x.set(data.subarray(starts[b], starts[b] + N), b * N); y.set(data.subarray(starts[b] + 1, starts[b] + N + 1), b * N); } return [x, y]; }; }
  const lossOf = (n, x, y, B, drop) => tf.losses.softmaxCrossEntropy(y, n.forward(x, B, drop));
  function tensors(xy, B, N, V) { return [tf.tensor2d(xy[0].slice(), [B, N], 'int32'), tf.tidy(() => tf.oneHot(tf.tensor1d(xy[1].slice(), 'int32'), V).toFloat())]; }

  async function sample(label, loss) {
    const w = await net.weights(); run = describe(net.cfg, w, vocab); const box = el('p'), card = el('article', {}, el('header', {}, el('b', { textContent: label }), el('span', { textContent: loss == null ? '' : 'held-out loss ' + loss.toFixed(2) })), box);
    $('#samples').querySelector(':scope > .fine')?.remove(); $('#samples').prepend(card);
    const wr = new Writer(run, encode(run, '\n')), n = val('sample'); for (let i = 0; i < n; i++) wr.next(.7); box.textContent = wr.ids.slice(1).map(i => vocab[i]).join('');
  }

  async function train(more) {
    if (busy) return; busy = true; stopping = false; $('#go').disabled = true; $('#further').hidden = true;
    try {
      if (!text) await stories();
      say('Loading TensorFlow.js.'); await need('assets/vendor/tf.min.js'); await tf.ready();
      if (!more) {
        vocab = ['~', ...[...new Set(text)].filter(c => c !== '~').sort()]; const cfg = conf(vocab.length);
        if (cfg.width % cfg.heads) throw new Error('Width must divide evenly by the number of heads.');
        net?.dispose(); opt?.dispose(); net = build(cfg); opt = tf.train.adam(val('lr')); thin = []; main = []; tests = []; stepNo = passNo = 0; $('#samples').replaceChildren(); $('#t-curve').replaceChildren(); $('#adopt-row').hidden = true;
      }
      const { context: N, vocab: V } = net.cfg, ix = new Map(vocab.map((c, i) => [c, i])), data = Int32Array.from([...text].map(c => ix.get(c)).filter(i => i !== undefined));
      const split = Math.floor(data.length * .95), stride = N >> 1, starts = []; for (let s = 0; s + N + 1 <= split; s += stride) starts.push(s);
      const held = []; for (let s = split; s + N + 1 <= data.length; s += stride) held.push(s);
      const B = Math.min(val('batch'), starts.length), per = Math.floor(starts.length / B), passes = val('epochs'), total = per * passes, hi = val('lr'), lo = Math.min(hi, val('lrEnd')), cut = cutter(data, N, B), drop = val('dropout');
      if (!per) throw new Error('The text is too short for this window. Add more text or let it see fewer letters.');
      $('#stop').hidden = false; if (!more) await sample('Before training', null);
      say(`Training on ${tf.getBackend() === 'webgl' ? 'your graphics card' : 'the processor'}. The first step is the slowest.`);
      let ema = main.length ? main.at(-1)[1] : null, mark = 0, markAt = 0, lastPlot = 0, every = 1, nextRead = 0;   // read the loss about five times a second: waiting for it stalls the card
      for (let k = 0; k < total && !stopping; k++) {
        if (k % per === 0) for (let i = starts.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [starts[i], starts[j]] = [starts[j], starts[i]]; }
        // a short warm-up, then a smooth fall from the first learning rate to the last
        opt.learningRate = (!more && k < 20 ? (k + 1) / 20 : 1) * (lo + (hi - lo) * .5 * (1 + Math.cos(Math.PI * k / total)));
        const b = k % per, [x, y] = tensors(cut(starts.slice(b * B, (b + 1) * B)), B, N, V);
        const read = k >= nextRead || k === total - 1, loss = opt.minimize(() => lossOf(net, x, y, B, drop), read, net.all); x.dispose(); y.dispose(); stepNo++;
        if (read) {
          const v = (await loss.data())[0]; loss.dispose(); if (!Number.isFinite(v)) throw new Error('The loss blew up. Try a lower first learning rate.');
          ema = ema === null ? v : ema * .7 + v * .3; thin.push([stepNo, v]); main.push([stepNo, ema]);
          const now = performance.now(); if (mark) { const r = (k - markAt) / (now - mark) * 1000; $('#s-rate').textContent = r.toFixed(r < 10 ? 1 : 0); $('#s-chars').textContent = num(r * B * N); every = Math.max(1, Math.min(20, Math.round(r / 5))); say(`Pass ${Math.floor(k / per) + 1} of ${passes}, about ${left((total - k) / r)} left.`); } mark = now; markAt = k; nextRead = k + every;
          $('#s-loss').textContent = ema.toFixed(2); $('#bar').style.transform = `scaleX(${(k + 1) / total})`; if (now - lastPlot > 300) { plot(); lastPlot = now; }
          await pause();
        }
        if ((k + 1) % per === 0) {
          passNo++; let sum = 0, n = 0; const cutH = cutter(data, N, B);
          for (let i = 0; i < Math.max(1, Math.floor(held.length / B)) && held.length; i++) { const at = Array.from({ length: B }, (_, j) => held[(i * B + j) % held.length]), [hx, hy] = tensors(cutH(at), B, N, V), l = tf.tidy(() => lossOf(net, hx, hy, B, 0)); sum += (await l.data())[0]; n++; tf.dispose([hx, hy, l]); }
          const t = n ? sum / n : null; if (t !== null) { tests.push([stepNo, t]); $('#s-test').textContent = t.toFixed(2); } plot(); await sample('Pass ' + passNo, t); mark = 0;
        }
      }
      if (stopping && stepNo) await sample('Stopped at step ' + stepNo, tests.at(-1)?.[1] ?? null);
      plot(); say(stopping ? 'Stopped. You can train it further from here.' : `Finished ${passNo} ${passNo === 1 ? 'pass' : 'passes'} over the text.`); $('#adopt-row').hidden = false; $('#further').hidden = false;
    } catch (e) { say(e.message || 'Training stopped because of an error.'); console.error(e); if (net && stepNo) $('#further').hidden = false; }
    busy = false; $('#go').disabled = false; $('#stop').hidden = true;
  }
  const left = s => s > 90 ? Math.round(s / 60) + ' minutes' : Math.max(1, Math.round(s)) + ' seconds';
  form.addEventListener('submit', e => { e.preventDefault(); train(false); });
  $('#further').addEventListener('click', () => train(true)); $('#stop').addEventListener('click', () => { stopping = true; say('Stopping after this step.'); });
  $('#adopt').addEventListener('click', () => { if (run) { use(run); document.querySelector('#top').scrollIntoView(); } });
  stories().catch(() => { });
})();
