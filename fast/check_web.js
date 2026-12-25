// Check that assets/js/engine.js gives the same scores as PyTorch: node fast/check_web.js
const fs = require('fs'), path = require('path'), root = path.join(__dirname, '..');
global.window = {}; global.atob = s => Buffer.from(s, 'base64').toString('latin1');
const read = f => fs.readFileSync(path.join(root, f), 'utf8');
(0, eval)(read('assets/js/engine.js') + ';globalThis.makeEngine=makeEngine'); (0, eval)(read('assets/js/model.js'));
const unpack = eval('(()=>{' + read('assets/js/app.js').match(/const bytes[\s\S]*?\n}\n/)[0] + 'return unpack})()');
const M = window.CHARGPT_MODEL, want = JSON.parse(read('fast/expected.json')), e = makeEngine().Engine(M.cfg, unpack(M));
const got = e.feed(want.ids), worst = Math.max(...want.last.map((v, i) => Math.abs(v - got[i])));
console.log('largest difference from PyTorch:', worst.toExponential(1));
e.reset(); for (let i = 0; i < 256; i++) e.step(1 + i % 70); e.reset();
const t = process.hrtime.bigint(); for (let i = 0; i < 256; i++) e.step(1 + i % 70);
console.log('letters a second:', Math.round(256 / (Number(process.hrtime.bigint() - t) / 1e9)));
if (worst > 1e-3) process.exit(1);
