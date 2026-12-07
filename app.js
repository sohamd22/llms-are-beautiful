/* LLMs are beautiful: what lights up inside Llama 3.3 70B as it reads a prompt and writes its reply.
 *
 * A row of small ink pieces on a white page, one per prompt. Each dot is one of the model's
 * 65,536 features. A dot glows when its feature fires on the current word, then fades to a
 * stain that deepens each time it fires again. The words pinned to a piece name its strongest
 * features.
 *
 * Measured: where each dot sits, which dots fire on which word, how strongly, and the words.
 * Chosen by hand: the color of each piece (COLORS).
 *
 * Everything drawn is a pure function of time, so any frame can be drawn on request.
 * Options: ?speed=2   ?start=3 (begin at the 4th piece)   ?pieces=grief,code,a-joke
 *          ?labels=0 (no pinned words)   ?t=12 (draw the frame at 12 seconds and stop)
 *          ?zoom=1.4 (everything larger, for a video that will be watched small)
 * Keys:    space pauses, left and right arrows change piece, L shows or hides the words,
 *          S or a click turns the sound on and off.
 */
(() => {
  const params = new URLSearchParams(location.search);
  const SPEED = parseFloat(params.get('speed') || '1');
  const ZOOM = parseFloat(params.get('zoom') || '1');
  const FEATS = window.FEATS;      // feature id -> { m: its highest activation, w: words, l: description }
  const N = window.SKY.n;

  // ?pieces=grief,code,a-joke shows only those pieces, in that order (dashes stand for spaces)
  const wanted = (params.get('pieces') || '').split(',').map(s => s.trim().replace(/-/g, ' '));
  const chosen = wanted.map(id => window.RUNS.find(r => r.id === id)).filter(Boolean);
  const RUNS = chosen.length ? chosen : window.RUNS;

  // One color per piece, picked for the mood of the prompt.
  const COLORS = {
    'grief': [62, 78, 104],           // gloomy slate blue
    'joy': [240, 168, 0],             // sunny amber
    'fear': [84, 50, 138],            // dark violet
    'anger': [205, 38, 28],           // red
    'love': [224, 64, 122],           // rose
    'envy': [134, 160, 0],            // sour yellow-green
    'loneliness': [104, 134, 156],    // cold, pale blue-gray
    'awe': [0, 132, 172],             // deep sky cyan
    'embarrassment': [238, 108, 84],  // blush coral
    'pride': [150, 40, 150],          // royal magenta
    'nostalgia': [158, 104, 52],      // sepia
    'disgust': [112, 104, 30],        // murky olive
    'guilt': [110, 36, 48],           // dull maroon
    'a joke': [18, 172, 158],         // playful turquoise
    'arithmetic': [44, 104, 214],     // cool blue
    'a poem': [38, 42, 140],          // night-sea indigo
    'code': [28, 150, 84],            // terminal green
  };
  const DEFAULT_COLOR = [60, 60, 66];
  const PAPER = '#fdfdfb';
  const SERIF = '"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif';

  // ---------- where each feature sits (data/sky.js: int16 x,y pairs, base64) ----------
  const packed = Uint8Array.from(atob(window.SKY.xy), c => c.charCodeAt(0));
  const xy = new Int16Array(packed.buffer);
  const X = new Float32Array(N), Y = new Float32Array(N);
  for (let i = 0; i < N; i++) { X[i] = xy[2 * i] / 32767; Y[i] = -xy[2 * i + 1] / 32767; }

  // ---------- timing ----------
  // Every piece gets the same time, so the row scrolls at one steady speed and a short reply
  // is written more slowly than a long one.
  const LEAD_S = 0.15;      // pause before a piece starts
  const WRITE_S = 3.2;      // reading the prompt and writing the reply
  const TAIL_S = 0.4;       // the last glows settle
  const HOLD_S = 0.45;      // pause on the finished piece
  const PIECE_S = LEAD_S + WRITE_S + TAIL_S + HOLD_S;
  // How a glow behaves, in seconds on screen whatever the speed or the length of the reply.
  const RISE_S = 0.18;      // swell
  const FADE_S = 0.33;      // fade to about a third
  const SETTLE_S = 0.4;     // sink into the stain
  const LABEL_S = 0.35;     // a pinned word fades in

  // ---------- the words pinned to each piece ----------
  const MAX_PINS = 3;
  let showLabels = params.get('labels') !== '0';

  // How strongly a feature fires, from 0 to about 1: its activation against its own highest.
  const strength = (i, act) => Math.pow(Math.min(1.15, Math.max(0, act) / Math.max(FEATS[i].m, 0.5)), 0.7);

  // A word for feature i, or null. A feature has two independent readings: the words it pushes
  // the model toward writing (w), and a description written from the texts that set it off (l).
  // Either alone is noisy, so a word is used only when both contain it.
  const stem = w => w.length > 4 ? w.slice(0, Math.max(4, w.length - 3)) : w;
  const FILLER = new Set('given named now tell main word text another each because thing things made make experience'.split(' '));
  function agreedWord(i) {
    const described = (FEATS[i].l || '').toLowerCase().match(/[a-z]+/g) || [];
    for (const w of FEATS[i].w) {
      for (const d of described) {
        const longer = w.length <= 5 && d.length > w.length && d.startsWith(w);   // "tent" for "tentacles"
        const same = d === w || (w.length >= 4 && d.startsWith(stem(w)) && d.length >= w.length - 1);
        if (!same && !longer) continue;
        const word = longer && d !== w + 's' && d !== w + 'es' ? d : w;           // prefer the whole word
        if (!FILLER.has(word)) return word;
      }
    }
    return null;
  }

  // The strongest features of a piece that have a word, no two with the same word.
  function choosePins(words) {
    const total = new Map();
    for (const word of words) for (const [i, v] of word) total.set(i, (total.get(i) || 0) + v);
    const pins = [];
    for (const [i, v] of [...total].sort((a, b) => b[1] - a[1])) {
      if (pins.length === MAX_PINS || (pins.length && v < pins[0].v * 0.25)) break;   // enough, or too weak
      const word = agreedWord(i);
      if (!word || pins.some(p => stem(p.word) === stem(word) || p.word.startsWith(word) || word.startsWith(p.word))) continue;
      // the word appears once its feature has done a third of its firing
      let sum = 0, at = 0;
      for (; at < words.length; at++) {
        for (const [j, u] of words[at]) if (j === i) sum += u;
        if (sum >= v / 3) break;
      }
      pins.push({ i, word, at, v });
    }
    return pins;
  }

  // ---------- the pieces ----------
  const pieces = RUNS.map(run => {
    // words[n] = the features firing on the nth word, as [feature id, strength]
    const words = run.tokens.map(t => t.a.filter(([i]) => i < N).map(([i, a]) => [i, strength(i, a)]));
    const wordS = WRITE_S / words.length;               // seconds per word
    return {
      prompt: run.prompt, words, wordS,
      pins: choosePins(words),
      color: COLORS[run.id] || DEFAULT_COLOR,
      // glow timings, in words
      rise: RISE_S * SPEED / wordS,
      fade: FADE_S * SPEED / wordS,
      settle: SETTLE_S * SPEED / wordS,
      gone: 12 * FADE_S * SPEED / wordS,                // after this long a glow is too faint to see
      sprite: null, finished: null, layout: null,       // drawing caches, filled in later
    };
  });
  const LOOP_S = pieces.length * PIECE_S;

  // ---------- canvas ----------
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  const tile = document.createElement('canvas');        // the piece being written, repainted each frame
  const tileCtx = tile.getContext('2d');
  let W = 0, H = 0, DPR = 1;
  let PX = 1;               // one pixel of text or line, after zoom
  let R = 0;                // radius of a piece
  let GAP = 0;              // distance between pieces
  let CY = 0;               // height of the row
  let TILE = 0;             // side of the square a piece is painted in
  let shape = null;         // the faint map of every feature, the same behind each piece

  // A soft round dot in the given color.
  function softDot([r, g, b]) {
    const c = document.createElement('canvas'); c.width = c.height = 96;
    const x = c.getContext('2d'), grad = x.createRadialGradient(48, 48, 0, 48, 48, 48);
    for (const [stop, alpha] of [[0, 1], [0.22, 0.82], [0.5, 0.36], [0.78, 0.09], [1, 0]])
      grad.addColorStop(stop, `rgba(${r},${g},${b},${alpha})`);
    x.fillStyle = grad; x.fillRect(0, 0, 96, 96);
    return c;
  }

  function resize() {
    DPR = Math.min(2, window.devicePixelRatio || 1);
    W = canvas.width = Math.round(innerWidth * DPR);
    H = canvas.height = Math.round(innerHeight * DPR);
    PX = DPR * ZOOM;
    R = Math.min(H * 0.17, W * 0.085) * ZOOM;
    GAP = R * 3.5;
    CY = H * 0.42;
    TILE = tile.width = tile.height = Math.ceil(R * 2.5);

    shape = document.createElement('canvas');
    shape.width = shape.height = TILE;
    const s = shape.getContext('2d'), d = Math.max(1, PX * 0.75);
    s.fillStyle = 'rgba(40,40,45,0.075)';
    for (let i = 0; i < N; i += 3) {
      if (X[i] * X[i] + Y[i] * Y[i] > 0.66) continue;   // leave out the stragglers at the rim
      s.fillRect(TILE / 2 + X[i] * R - d / 2, TILE / 2 + Y[i] * R - d / 2, d, d);
    }
    for (const p of pieces) { p.finished = null; p.layout = null; p.sprite = p.sprite || softDot(p.color); }
  }

  const clamp01 = u => Math.max(0, Math.min(1, u));
  const ease = u => { u = clamp01(u); return u * u * (3 - 2 * u); };
  // One word's glow, u words after that word began: a quick swell, then a long fade.
  const glow = (p, u) => u <= 0 || u >= p.gone ? 0 : u < p.rise ? ease(u / p.rise) : Math.exp(-(u - p.rise) / p.fade);

  // Paint a piece's dots as they stand at word position `at` (Infinity = finished).
  function paintDots(p, c, at) {
    c.clearRect(0, 0, TILE, TILE);
    const stain = new Map(), lit = new Map();
    const last = Math.min(p.words.length - 1, Math.floor(at));
    for (let n = 0; n <= last; n++) {
      const settled = ease((at - n) / p.settle), g = glow(p, at - n);
      for (const [i, v] of p.words[n]) {
        stain.set(i, (stain.get(i) || 0) + v * settled);
        if (g > 0.004) lit.set(i, (lit.get(i) || 0) + v * g);
      }
    }
    for (const [i, s] of stain) {
      const l = Math.min(1, lit.get(i) || 0);
      const stainAlpha = 0.5 * (1 - Math.exp(-s / 3));            // deepens with each firing, never solid
      const alpha = 1 - (1 - stainAlpha) * (1 - 0.95 * l);        // the stain plus the glow on top
      if (alpha < 0.01) continue;
      const r = R * 0.05 * (1 + 0.55 * l);
      c.globalAlpha = alpha;
      c.drawImage(p.sprite, TILE / 2 + X[i] * R - r, TILE / 2 + Y[i] * R - r, 2 * r, 2 * r);
    }
    c.globalAlpha = 1;
  }

  function wrap(text, maxWidth) {
    const lines = []; let line = '';
    for (const word of text.split(' ')) {
      const longer = line ? line + ' ' + word : word;
      if (line && ctx.measureText(longer).width > maxWidth) { lines.push(line); line = word; } else line = longer;
    }
    if (line) lines.push(line);
    return lines;
  }

  // Where each pinned word goes, relative to the middle of the piece. A word sits just outside
  // the shape, in the direction its dot lies from the middle. Words whose dots are close
  // together would overlap, so those are turned apart a little at a time.
  function layoutPins(p, textHeight) {
    const ring = R * 0.98, pad = 4 * PX;
    const labels = p.pins.map(pin => ({
      word: pin.word, at: pin.at, dotX: X[pin.i] * R, dotY: Y[pin.i] * R,
      angle: Math.atan2(Y[pin.i], X[pin.i]), w: ctx.measureText(pin.word).width, h: textHeight,
    })).sort((a, b) => a.angle - b.angle);
    const place = l => {
      const c = Math.cos(l.angle), s = Math.sin(l.angle);
      l.endX = c * ring; l.endY = s * ring;                                           // where the line ends
      l.textX = l.endX + c * (l.w / 2 + pad); l.textY = l.endY + s * (l.h / 2 + pad); // middle of the word
    };
    const overlap = (a, b) => Math.abs(a.textX - b.textX) < (a.w + b.w) / 2 + pad
                           && Math.abs(a.textY - b.textY) < (a.h + b.h) / 2 + pad / 2;
    labels.forEach(place);
    for (let pass = 0, moved = true; moved && pass < 80; pass++) {
      moved = false;
      for (let a = 0; a < labels.length; a++) for (let b = a + 1; b < labels.length; b++) {
        if (!overlap(labels[a], labels[b])) continue;
        labels[a].angle -= 0.03; labels[b].angle += 0.03;
        place(labels[a]); place(labels[b]); moved = true;
      }
    }
    return labels;
  }

  // Draw piece p centered at x. `age` is seconds since it began (negative = not yet).
  function drawPiece(p, x, age) {
    const started = age >= 0;
    const at = (age - LEAD_S) / p.wordS;                // position in words, fractional
    ctx.drawImage(shape, x - TILE / 2, CY - TILE / 2);

    if (started && at > 0) {
      let dots = tile;
      if (at < p.words.length + p.gone) paintDots(p, tileCtx, at);
      else {                                            // every glow has faded: paint once and reuse
        if (!p.finished) {
          p.finished = document.createElement('canvas'); p.finished.width = p.finished.height = TILE;
          paintDots(p, p.finished.getContext('2d'), Infinity);
        }
        dots = p.finished;
      }
      ctx.globalCompositeOperation = 'multiply';        // overlapping dots deepen, like ink
      ctx.drawImage(dots, x - TILE / 2, CY - TILE / 2);
      ctx.globalCompositeOperation = 'source-over';
    }

    // the prompt, gray until its piece begins
    ctx.font = `400 ${17 * PX}px ${SERIF}`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = `rgba(20,20,24,${started ? Math.min(1, 0.38 + age / 0.5) : 0.38})`;
    let y = CY + R * 1.3 + 22 * PX;
    for (const line of wrap(p.prompt, R * 2.25)) { ctx.fillText(line, x, y); y += 24 * PX; }

    // the pinned words, each joined to its dot by a hairline
    if (!started || !showLabels) return;
    const size = 12 * PX, [r, g, b] = p.color.map(v => Math.round(v * 0.7));
    ctx.font = `400 ${size}px ${SERIF}`;
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 0.75 * PX;
    if (!p.layout) p.layout = layoutPins(p, size);
    for (const l of p.layout) {
      const alpha = clamp01((at - l.at) * p.wordS / (LABEL_S * SPEED));
      if (alpha <= 0) continue;
      ctx.strokeStyle = `rgba(${r},${g},${b},${0.4 * alpha})`;
      ctx.beginPath(); ctx.moveTo(x + l.dotX, CY + l.dotY); ctx.lineTo(x + l.endX, CY + l.endY); ctx.stroke();
      ctx.fillStyle = `rgba(${r},${g},${b},${0.92 * alpha})`;
      ctx.fillText(l.word, x + l.textX, CY + l.textY);
    }
  }

  // Draw the whole row at time t (seconds). The row scrolls one piece per PIECE_S, forever.
  function draw(t) {
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, W, H);
    const current = t / PIECE_S;                        // which piece is being written, fractional
    const startX = W * 0.66;                            // where a piece sits as it begins
    const first = Math.max(0, Math.floor(current - startX / GAP) - 1);
    const last = Math.ceil(current + (W - startX) / GAP) + 1;
    for (let n = first; n <= last; n++)
      drawPiece(pieces[n % pieces.length], startX + (n - current) * GAP, n <= current ? t - n * PIECE_S : -1);
  }

  // ---------- run ----------
  resize();
  // scripts/record.mjs uses this to draw the frame at any number of seconds of playback
  window.player = { loopSeconds: LOOP_S / SPEED, draw: seconds => draw(seconds * SPEED) };
  if (params.has('t')) { draw(parseFloat(params.get('t')) * SPEED); return; }

  let t = Math.max(0, Math.min(pieces.length - 1, parseInt(params.get('start') || '0', 10))) * PIECE_S;
  let previous = performance.now(), paused = false;

  // data/sound.m4a is the soundtrack for every piece in order at normal speed (scripts/sound.py),
  // so there is none for a selection of pieces or another speed. A browser only lets a page
  // make sound after a click or a key press, so it starts silent.
  const audio = document.getElementById('sound'), hint = document.getElementById('hint');
  const hasSound = !chosen.length && SPEED === 1;
  let soundOn = false;
  hint.hidden = !hasSound;
  function toggleSound() {
    if (!hasSound) return;
    soundOn = !soundOn;
    hint.hidden = true;
    if (soundOn && !paused) audio.play().catch(() => { soundOn = false; });
    else audio.pause();
  }
  // Keep the sound in step with the picture after a pause or a jump to another piece.
  function syncSound() {
    const off = Math.abs(audio.currentTime - t % LOOP_S);
    if (soundOn && off > 0.15 && LOOP_S - off > 0.15) audio.currentTime = t % LOOP_S;
  }

  requestAnimationFrame(function frame(now) {
    if (!paused) t += Math.min(0.1, (now - previous) / 1000) * SPEED;
    previous = now;
    draw(t);
    syncSound();
    requestAnimationFrame(frame);
  });
  addEventListener('resize', resize);
  addEventListener('click', toggleSound);
  addEventListener('keydown', e => {
    const piece = Math.floor(t / PIECE_S);
    const intoPiece = t - piece * PIECE_S;              // seconds since the current piece began
    if (e.key === ' ') {
      paused = !paused;
      if (soundOn) paused ? audio.pause() : audio.play();
      e.preventDefault();
    }
    if (e.key === 's' || e.key === 'S') toggleSound();
    if (e.key === 'l' || e.key === 'L') showLabels = !showLabels;
    if (e.key === 'ArrowRight') t = (piece + 1) * PIECE_S;
    // left restarts the current piece, or goes to the one before if it has only just begun
    if (e.key === 'ArrowLeft') t = Math.max(0, intoPiece > 1 ? piece : piece - 1) * PIECE_S;
  });
})();
