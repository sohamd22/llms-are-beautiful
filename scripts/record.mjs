// Render the animation to a video, frame by frame, so it can never stutter.
//
//   node scripts/record.mjs                              every piece, one seamless loop -> out/llms-are-beautiful.mp4
//   node scripts/record.mjs --pieces grief,code,a-joke   only these pieces, in this order
//   node scripts/record.mjs --fps 60 --gif --name demo   60 frames a second, plus a GIF -> out/llms-are-beautiful-demo.*
//
// Options: --pieces a,b,c   --labels 0 (no pinned words)   --speed 2   --seconds 10   --name x
//          --zoom 1.4 (everything larger, for a video that will be watched small)
//          --fps 30   --width 1280 --height 640 --scale 1.5 (1920x960 output)
//          --gif   --gif-width 640   --gif-fps 15
//
// Needs ffmpeg and a Chromium-family browser (Brave, Chrome, Chromium or Edge; or set BROWSER).
// The page draws any moment on request, so the script asks for each frame in turn and
// screenshots it. It records the second pass through the row: that pass starts and ends in
// the same state, so the result loops without a jump.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

// "--fps 60 --gif" -> { fps: '60', gif: '1' }
const args = Object.fromEntries(process.argv.slice(2).join(' ').split('--').filter(Boolean)
  .map(a => a.trim().split(/\s+/)).map(([k, v]) => [k, v ?? '1']));
const SPEED = parseFloat(args.speed ?? 1);
const FPS = parseInt(args.fps ?? 30, 10);
const WIDTH = parseInt(args.width ?? 1280, 10), HEIGHT = parseInt(args.height ?? 640, 10);
const SCALE = parseFloat(args.scale ?? 1.5);          // output pixels per page pixel
const GIF_WIDTH = parseInt(args['gif-width'] ?? 640, 10), GIF_FPS = parseInt(args['gif-fps'] ?? 15, 10);
const SECONDS = args.seconds ? parseFloat(args.seconds) : null;   // default: one full loop
// A free port chosen fresh each run, so the script can never attach to a browser left over from
// an earlier run (which would silently record that run's settings).
const PORT = await new Promise(ok => {
  const server = createServer().listen(0, '127.0.0.1', () => {
    const { port } = server.address();
    server.close(() => ok(port));
  });
});

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'out');
mkdirSync(outDir, { recursive: true });
const NAME = args.name ? `llms-are-beautiful-${args.name}` : 'llms-are-beautiful';
const mp4 = join(outDir, `${NAME}.mp4`), gif = join(outDir, `${NAME}.gif`);

const browser = process.env.BROWSER || [
  '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
].find(existsSync);
if (!browser) throw new Error('No Chromium-family browser found; set BROWSER to its path.');

const profile = mkdtempSync(join(tmpdir(), 'llms-are-beautiful-'));
const page = pathToFileURL(join(root, 'index.html')).href + `?t=0&speed=${SPEED}`
  + (args.labels === '0' ? '&labels=0' : '') + (args.pieces ? `&pieces=${args.pieces}` : '')
  + (args.zoom ? `&zoom=${args.zoom}` : '');
const chrome = spawn(browser, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  `--window-size=${WIDTH},${HEIGHT}`, `--force-device-scale-factor=${SCALE}`, '--hide-scrollbars',
  '--no-first-run', '--disable-gpu', page], { stdio: 'ignore' });
process.on('exit', () => chrome.kill('SIGKILL'));     // also on a crash, so no browser is left behind

const sleep = ms => new Promise(r => setTimeout(r, ms));
const run = (cmd, a) => new Promise((ok, bad) => {
  const p = spawn(cmd, a, { stdio: ['ignore', 'ignore', 'inherit'] });
  p.on('exit', c => (c === 0 ? ok() : bad(new Error(`${cmd} exited with ${c}`))));
});

try {
  let target;
  for (let i = 0; i < 100 && !target; i++) {
    await sleep(150);
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      target = list.find(t => t.type === 'page' && t.url.startsWith('file:'));
    } catch { /* browser still starting */ }
  }
  if (!target) throw new Error('Could not reach the browser.');

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });

  // Send the browser a command and wait for its answer.
  let id = 0;
  const waiting = new Map();
  ws.onmessage = e => {
    const answer = JSON.parse(e.data);
    if (!waiting.has(answer.id)) return;
    waiting.get(answer.id)(answer);
    waiting.delete(answer.id);
  };
  const send = (method, params = {}) => new Promise(ok => {
    waiting.set(++id, ok);
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async expr => {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true });
    if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.text);
    return r.result.result.value;
  };

  // The headless window's page area is smaller than --window-size, so set it exactly.
  await send('Emulation.setDeviceMetricsOverride', { width: WIDTH, height: HEIGHT, deviceScaleFactor: SCALE, mobile: false });
  await evaluate("dispatchEvent(new Event('resize'))");

  let loop;
  for (let i = 0; i < 100 && !loop; i++) {
    await sleep(100);
    loop = await evaluate('window.player && window.player.loopSeconds');
  }
  if (!loop) throw new Error('The page did not load.');
  const seconds = SECONDS ?? loop, frames = Math.round(seconds * FPS);
  console.log(`${seconds.toFixed(1)} s at ${FPS} fps: ${frames} frames, ${WIDTH * SCALE}x${HEIGHT * SCALE}`);

  const ff = spawn('ffmpeg', ['-loglevel', 'error', '-y',
    '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4],
    { stdio: ['pipe', 'ignore', 'inherit'] });
  const ffDone = new Promise((ok, bad) => ff.on('exit', c => (c === 0 ? ok() : bad(new Error(`ffmpeg exited with ${c}`)))));

  const started = Date.now();
  for (let f = 0; f < frames; f++) {
    await evaluate(`player.draw(${loop + f / FPS})`);             // second pass: see the note at the top
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    if (!ff.stdin.write(Buffer.from(shot.result.data, 'base64'))) await new Promise(r => ff.stdin.once('drain', r));
    if (f % 100 === 0) console.log(`  frame ${f} of ${frames} (${((Date.now() - started) / 1000).toFixed(0)} s)`);
  }
  ff.stdin.end();
  await ffDone;
  ws.close();
  console.log('wrote', mp4);

  if (args.gif) {
    // GIF: a 256-color palette built from the whole clip, with light dithering for the soft dots
    const filter = `fps=${GIF_FPS},scale=${GIF_WIDTH}:-1:flags=lanczos,split[a][b];`
      + '[a]palettegen=max_colors=256:stats_mode=full[p];'
      + '[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle';
    await run('ffmpeg', ['-loglevel', 'error', '-y', '-i', mp4, '-filter_complex', filter, '-loop', '0', gif]);
    console.log('wrote', gif);
  }
} finally {
  chrome.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
