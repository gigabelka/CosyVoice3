// Simulate the long-form player page (cosyvoice/api/longform_player.html) in Node:
// run its real script against stubbed DOM/WebAudio/WebSocket, feed recorded server
// timelines, and assert the start-buffer policies behave as designed.
//
//   node tools/check_player_buffer.mjs
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const htmlPath = path.join(root, 'cosyvoice', 'api', 'longform_player.html');
const html = readFileSync(htmlPath, 'utf8');
const match = html.match(/<script>([\s\S]*)<\/script>/);
if (!match) throw new Error('script block not found in ' + htmlPath);
const scriptBody = match[1];

const SAMPLE_RATE = 24000;
const START_MODE_KEY = 'longform_start_buffer_mode';
const CLEAN_KEY = 'longform_clean_sessions';
let failures = 0;

function check(label, ok, detail) {
  const mark = ok ? 'PASS' : 'FAIL';
  console.log(`${mark} ${label}${detail ? ' — ' + detail : ''}`);
  if (!ok) failures += 1;
}

function makeElement(id) {
  return {
    id, value: '', textContent: '', innerHTML: '', min: '', max: '', step: '',
    disabled: false, files: [], style: {}, listeners: {},
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    parentElement: { classList: { toggle() {}, add() {}, remove() {} } },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    appendChild() {},
    click() { for (const fn of this.listeners.click || []) fn(); },
  };
}

function pcmBuffer(seconds) {
  const samples = Math.max(2, Math.round(seconds * SAMPLE_RATE));
  const data = new Int16Array(samples);
  for (let i = 0; i < samples; i += 1) data[i] = 500;
  return data.buffer;
}

class FakeSource {
  constructor(ctx) {
    this.ctx = ctx;
    this.buffer = null;
    this.onended = null;
    this.startAt = null;
    this.endAt = null;
  }

  start(at) {
    this.startAt = at;
    this.endAt = at + this.buffer.duration;
    this.ctx.schedule.push(this);
  }

  connect() {}

  stop() {}
}

function makeHarness() {
  const elements = new Map();
  const storage = new Map();
  const harness = {
    elements, storage, sockets: [], contexts: [], sessions: 0, timers: new Set(), nextTimerId: 1,
  };

  class FakeAudioContext {
    constructor() {
      this.currentTime = 0;
      this.sampleRate = SAMPLE_RATE;
      this.destination = {};
      this.schedule = [];
      this.closed = false;
      harness.contexts.push(this);
    }

    resume() { return Promise.resolve(); }

    close() { this.closed = true; return Promise.resolve(); }

    createBuffer(channels, length, rate) {
      return { duration: length / rate, length, sampleRate: rate, copyToChannel() {} };
    }

    createBufferSource() { return new FakeSource(this); }
  }

  const windowStub = {
    location: { protocol: 'http:', host: 'localhost' },
    AudioContext: null,
    localStorage: {
      getItem: (key) => (storage.has(key) ? storage.get(key) : null),
      setItem: (key, value) => storage.set(key, String(value)),
    },
    addEventListener() {},
    setInterval(fn) {
      const id = harness.nextTimerId++;
      harness.timers.add({ id, fn });
      return id;
    },
    clearInterval(id) {
      for (const item of harness.timers) if (item.id === id) harness.timers.delete(item);
    },
  };

  class FakeWebSocket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this.sent = [];
      harness.sockets.push(this);
    }
    send(data) { this.sent.push(String(data)); }
    close() { this.readyState = 3; }
  }

  async function fakeFetch(url) {
    if (url === '/longform/options') {
      return { ok: true, json: async () => ({ modes: [], pretrained_voices: [], saved_voices: [],
        is_cosyvoice3: true, defaults: {}, limits: {}, sampling_supported: true }) };
    }
    if (url === '/longform/sessions') {
      harness.sessions += 1;
      return { ok: true, json: async () => ({ session_id: 's' + harness.sessions, sample_rate: SAMPLE_RATE }) };
    }
    throw new Error('unexpected fetch ' + url);
  }

  const documentStub = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeElement(id));
      return elements.get(id);
    },
    createElement() { return makeElement('option'); },
  };

  windowStub.AudioContext = FakeAudioContext;
  const run = new Function('document', 'window', 'WebSocket', 'fetch', 'AbortController', 'console', scriptBody);
  run(documentStub, windowStub, FakeWebSocket, fakeFetch, AbortController, console);
  harness.window = windowStub;
  return harness;
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 25));

function statusOf(harness) {
  return harness.elements.get('status').textContent;
}

function playbackStats(ctx) {
  const played = ctx.schedule.filter((s) => s.startAt != null).sort((a, b) => a.startAt - b.startAt);
  if (!played.length) return { firstStart: null, gaps: [], maxGap: 0, totalGap: 0 };
  const gaps = [];
  let cursor = played[0].endAt;
  for (const source of played.slice(1)) {
    if (source.startAt > cursor + 0.02) gaps.push(source.startAt - cursor);
    cursor = Math.max(cursor, source.endAt);
  }
  return { firstStart: played[0].startAt, gaps, maxGap: gaps.length ? Math.max(...gaps) : 0,
           totalGap: gaps.reduce((total, gap) => total + gap, 0) };
}

function underrunCount(socket) {
  return socket.sent.map((message) => { try { return JSON.parse(message).type; } catch (error) { return null; } })
    .filter((type) => type === 'underrun').length;
}

function makeTimeline() {
  // chunk arrivals as recorded in the fp16+graph trace: (arrival time, duration)
  const events = [];
  events.push({ t: 0.2, kind: 'json', payload: { type: 'started', sample_rate: SAMPLE_RATE, segments: 3,
    settings: { seed: 42, target_tokens: 120, boundary_overlap_ms: 10, sampling: {} } } });
  const segment0 = [[0.55, 1.23], [1.01, 2.0], [3.23, 4.0], [3.65, 4.0], [4.02, 3.24], [4.52, 1.23]];
  for (const [t, dur] of segment0) events.push({ t, kind: 'audio', dur });
  let cursor = 4.52;
  for (let segment = 1; segment <= 2; segment += 1) {
    cursor += 0.5;
    events.push({ t: cursor, kind: 'json', payload: { type: 'segment', state: 'start', index: segment,
      text: 'segment ' + segment, flow_steps: 5 } });
    let remaining = 15.4;
    while (remaining > 0) {
      const dur = Math.min(4, remaining);
      cursor += 0.45;
      events.push({ t: cursor, kind: 'audio', dur });
      remaining -= dur;
    }
  }
  events.push({ t: cursor + 0.3, kind: 'json', payload: { type: 'done' } });
  return events;
}

function withStall(timeline, stallAt, stall) {
  return timeline.map((event) => (event.t >= stallAt ? { ...event, t: event.t + stall } : event));
}

async function playSession(harness, timeline, label) {
  harness.elements.get('text').value = 'Simulated long text.';
  harness.elements.get('mode').value = 'zero_shot';
  harness.elements.get('savedVoice').value = 'test2';
  const generate = harness.elements.get('generate');
  generate.click();
  await settle();
  const socket = harness.sockets[harness.sockets.length - 1];
  if (!socket) throw new Error(label + ': no WebSocket was created, status: ' + statusOf(harness));
  socket.onopen();
  const contextAtStart = harness.contexts[harness.contexts.length - 1];
  let t = 0;
  let index = 0;
  const serverEnd = timeline[timeline.length - 1].t;
  let ticks = 0;
  while (ticks < 1200) {
    ticks += 1;
    t = Math.round((t + 0.1) * 10) / 10;
    contextAtStart.currentTime = t;
    for (const source of contextAtStart.schedule) {
      if (!source.endedFired && source.endAt <= t) {
        source.endedFired = true;
        if (source.onended) source.onended();
      }
    }
    for (const timer of [...harness.timers]) timer.fn();
    while (index < timeline.length && timeline[index].t <= t) {
      const event = timeline[index++];
      if (event.kind === 'json') socket.onmessage({ data: JSON.stringify(event.payload) });
      else socket.onmessage({ data: pcmBuffer(event.dur) });
    }
    if (statusOf(harness) === 'Finished.') break;
    if (statusOf(harness) === 'Speech synthesis failed.') throw new Error(label + ': synthesis failed');
    if (t > serverEnd + 60) throw new Error(label + ': playback never finished');
  }
  if (statusOf(harness) !== 'Finished.') throw new Error(label + ': session did not finish');
  return {
    socket,
    context: contextAtStart,
    underruns: underrunCount(socket),
    stats: playbackStats(contextAtStart),
  };
}

async function scenarioAutoRecovers() {
  console.log('scenario: auto mode — early underrun switches to smooth, clean sessions relax back');
  const harness = makeHarness();
  await settle();
  harness.elements.get('startBuffer').value = 'auto';
  const timeline = makeTimeline();

  const first = await playSession(harness, withStall(timeline, 1.5, 2.0), 'auto/stall session');
  check('auto: stall 2 s causes exactly one underrun', first.underruns === 1, 'underruns=' + first.underruns);
  check('auto: resume pause after the stall is at most 1.05 s', first.stats.maxGap <= 1.05,
    'max gap ' + first.stats.maxGap.toFixed(2) + ' s');
  check('auto: early underrun stores the smooth mode',
    harness.storage.get(START_MODE_KEY) === 'smooth', 'stored=' + harness.storage.get(START_MODE_KEY));

  const second = await playSession(harness, timeline, 'auto/smooth session');
  check('auto: next session starts with the smooth buffer (>= 3.2 s wait)',
    second.stats.firstStart >= 3.2, 'first start ' + second.stats.firstStart.toFixed(2) + ' s');
  check('auto: smooth session survives a 4 s stall without underrun',
    (await playSession(harness, withStall(timeline, 3.8, 4.0), 'auto/smooth+stall')).underruns === 0);

  for (let clean = 3; clean <= 5; clean += 1) {
    await playSession(harness, timeline, 'auto/clean ' + clean);
  }
  check('auto: five clean sessions relax back to fast',
    harness.storage.get(START_MODE_KEY) === 'fast', 'stored=' + harness.storage.get(START_MODE_KEY));
  const relaxed = await playSession(harness, timeline, 'auto/fast again');
  check('auto: relaxed session starts fast again (<= 1.3 s wait)',
    relaxed.stats.firstStart <= 1.3, 'first start ' + relaxed.stats.firstStart.toFixed(2) + ' s');
}

async function scenarioFastStaysFast() {
  console.log('scenario: explicit fast start never self-switches');
  const harness = makeHarness();
  await settle();
  harness.elements.get('startBuffer').value = 'fast';
  const timeline = makeTimeline();
  const stalled = await playSession(harness, withStall(timeline, 1.5, 2.0), 'fast/stall session');
  check('fast: underrun happened once', stalled.underruns === 1, 'underruns=' + stalled.underruns);
  check('fast: storage never switches to smooth', harness.storage.get(START_MODE_KEY) !== 'smooth',
    'stored=' + String(harness.storage.get(START_MODE_KEY)));
  const next = await playSession(harness, timeline, 'fast/next session');
  check('fast: next session still starts fast (<= 1.3 s wait)', next.stats.firstStart <= 1.3,
    'first start ' + next.stats.firstStart.toFixed(2) + ' s');
}

async function scenarioSmoothExplicit() {
  console.log('scenario: explicit smooth start buffers five seconds before playing');
  const harness = makeHarness();
  await settle();
  harness.elements.get('startBuffer').value = 'smooth';
  const timeline = makeTimeline();
  const session = await playSession(harness, withStall(timeline, 3.8, 4.0), 'smooth/stall session');
  check('smooth: starts after the third chunk (>= 3.2 s wait)',
    session.stats.firstStart >= 3.2, 'first start ' + session.stats.firstStart.toFixed(2) + ' s');
  check('smooth: 4 s stall does not empty the buffer', session.underruns === 0, 'underruns=' + session.underruns);
}

async function scenarioCleanIdle() {
  console.log('scenario: idle network produces no underruns and fast start');
  const harness = makeHarness();
  await settle();
  harness.elements.get('startBuffer').value = 'auto';
  const session = await playSession(harness, makeTimeline(), 'idle session');
  check('idle: no underruns', session.underruns === 0, 'underruns=' + session.underruns);
  check('idle: no playback gaps', session.stats.gaps.length === 0,
    'gaps=' + JSON.stringify(session.stats.gaps.map((gap) => gap.toFixed(2))));
  check('idle: auto starts fast (<= 1.3 s wait)', session.stats.firstStart <= 1.3,
    'first start ' + session.stats.firstStart.toFixed(2) + ' s');
}

async function scenarioReset() {
  console.log('scenario: reset defaults clears the remembered auto state');
  const harness = makeHarness();
  await settle();
  harness.elements.get('startBuffer').value = 'auto';
  harness.storage.set(START_MODE_KEY, 'smooth');
  harness.storage.set(CLEAN_KEY, '3');
  harness.elements.get('resetSettings').click();
  check('reset: select returns to auto', harness.elements.get('startBuffer').value === 'auto');
  check('reset: stored mode cleared to fast', harness.storage.get(START_MODE_KEY) === 'fast');
  check('reset: clean-session counter reset', harness.storage.get(CLEAN_KEY) === '0');
}

try {
  await scenarioCleanIdle();
  await scenarioAutoRecovers();
  await scenarioFastStaysFast();
  await scenarioSmoothExplicit();
  await scenarioReset();
} catch (error) {
  failures += 1;
  console.log('FAIL harness crashed — ' + error.message);
  console.log(error.stack);
}
console.log(failures === 0 ? 'ALL CHECKS PASSED' : failures + ' CHECK(S) FAILED');
process.exit(failures === 0 ? 0 : 1);
