// Ties the page together: which run and versions are on screen, the clock, and the controls.
import * as THREE from './vendor/three.min.js';
import { askJson } from './api.js';
import { CameraCrew } from './camera.js';
import { Charts } from './charts.js';
import { el, short } from './dom.js';
import { Fleet } from './fleet.js';
import {
  altitudeWords, Card, fillAbout, fillVersionsTable, showEndings, showHeadline, windWords,
} from './panel.js';
import { loadReplay } from './replay.js';
import { buildScenery, fieldHalfWidth } from './scenery.js';

const LEFT_COLOR = 'var(--left)';
const RIGHT_COLOR = 'var(--right)';
const PAUSE_AT_END = 3; // s to look at the result before the flight starts again
const TIME_LAPSE_SPEED = 4;
const SHORTEST_FRAME = 0.013; // s. Drawing for a 240 Hz monitor would only take the card from training
const QUICK = 34; // ms. A picture that takes longer holds up whatever else needs the graphics card
const LONGEST_BREAK = 500; // ms
const MOST_IN_MEMORY = 12; // replays

const page = Object.fromEntries([...document.querySelectorAll('[id]')].map((node) => [node.id, node]));

const state = {
  runs: [],
  run: null, // name of the run on screen
  data: null, // {info, versions, latest}, straight from the server
  about: null, // {challenge, vehicle, outcomes}
  left: null, // number of the version on screen, or of the left one when comparing
  right: null, // number of the version on the right, or null when not comparing
  wind: null, // m/s, or null to show the flights as they were scored
  time: 0, // s into the flights
  playing: true,
  speed: 1,
  shown: 100,
  camera: 'overview',
  rocket: null, // index of the chosen rocket
  newest: false, // keep up with training
  timeLapse: false,
};

// ------------------------------------------------------------------ The 3D scene

/** True if this browser draws without a graphics card, which is slow. */
function drawsInSoftware() {
  const probe = document.createElement('canvas').getContext('webgl2');
  const names = probe?.getExtension('WEBGL_debug_renderer_info');
  const card = names ? probe.getParameter(names.UNMASKED_RENDERER_WEBGL) : '';
  return /swiftshader|llvmpipe|software|basic render/i.test(card);
}

const simple = drawsInSoftware();
let renderer;
try {
  renderer = new THREE.WebGLRenderer({
    canvas: page.scene, antialias: !simple, powerPreference: 'high-performance',
  });
} catch {
  say('This browser cannot draw 3D graphics. Try the newest Chrome, Edge, Firefox or Safari, and check that '
    + 'hardware acceleration is on in its settings.');
  throw new Error('WebGL is not available');
}
renderer.setPixelRatio(simple ? 0.6 : Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = !simple;
if (simple) {
  page.hint.textContent = 'This browser draws without a graphics card, so the picture is simplified. '
    + 'Check that hardware acceleration is on in its settings.';
}
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.92;
renderer.setScissorTest(true);

const scene = new THREE.Scene();
const scenery = buildScenery(scene, renderer);
const crew = new CameraCrew(page.scene);
const charts = new Charts(page.charts, (version) => choose({ [leading()]: version }));
let card;
let fleets = []; // [left, right]
const tags = [0, 1].map(() => page.stage.appendChild(el('span', { className: 'tag', hidden: true })));
const view = { width: 1, height: 1 };

new ResizeObserver(() => {
  view.width = Math.max(page.stage.clientWidth, 1);
  view.height = Math.max(page.stage.clientHeight, 1);
  renderer.setSize(view.width, view.height, false);
}).observe(page.stage);

function buildFleets() {
  fleets.forEach((fleet) => {
    scene.remove(fleet.group);
    fleet.dispose();
  });
  const { challenge } = state.about;
  // Where the nozzles are. A challenge with a single engine has it in the middle.
  const engines = [90, 210, 330].slice(0, challenge.engines).map((angle, i) => {
    const radius = challenge.engines === 1 ? 0 : 1;
    const a = THREE.MathUtils.degToRad(angle);
    return { channel: `engine_${i + 1}`, x: radius * Math.cos(a), y: radius * Math.sin(a) };
  });
  fleets = [0, 1].map(() => new Fleet(state.data.info.flights, engines));
  fleets.forEach((fleet) => scene.add(fleet.group));
}

// ------------------------------------------------------------------ The clock

let previous = performance.now();
let undrawn = 0; // s since the last picture
let marker = null; // follows the last picture through the graphics card's queue
let sent = 0; // when that picture went there, in ms
let breakUntil = 0; // when the card may have the next one, in ms

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - previous) / 1000, 0.1);
  previous = now;
  if (!sides().every((side) => side.replay)) return;
  if (state.playing && !loading) {
    state.time += dt * (state.timeLapse ? Math.max(state.speed, TIME_LAPSE_SPEED) : state.speed);
    if (state.time > endOfFlights() + PAUSE_AT_END || readyForNext()) nextRound();
  }
  undrawn += dt;
  if (undrawn < SHORTEST_FRAME || cardIsTaken()) return;
  draw(undrawn);
  undrawn = 0;
  const gl = renderer.getContext();
  marker = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  gl.flush();
  sent = performance.now();
}

/**
 * True while the graphics card draws the last picture, and for about as long again if that is slow.
 * The rest of the browser uses the same card, and training may too. If the page kept a slow card busy
 * all the time, clicks would wait for many seconds.
 */
function cardIsTaken() {
  const now = performance.now();
  if (marker) {
    const gl = renderer.getContext();
    if (gl.getSyncParameter(marker, gl.SYNC_STATUS) === gl.UNSIGNALED) return true;
    gl.deleteSync(marker);
    marker = null;
    // The limit is for when the page was hidden in the meantime.
    breakUntil = now + Math.min(now - sent, LONGEST_BREAK) - QUICK;
  }
  return now < breakUntil;
}

/** When following along, don't wait for the last few stragglers. */
function readyForNext() {
  if (!state.timeLapse && !(state.newest && newerVersion())) return false;
  return sides().every(({ replay }) => {
    let done = 0;
    for (let i = 0; i < state.shown; i++) if (replay.endTime(i) + 1.5 < state.time) done++;
    return done >= 0.9 * state.shown;
  });
}

function nextRound() {
  const last = state.data.versions.at(-1).version;
  const side = leading();
  if (state.timeLapse && state[side] < last) return void show({ [side]: state[side] + 1 });
  if (state.timeLapse) setTimeLapse(false);
  if (state.newest && newerVersion()) return void show({ [side]: last });
  state.time = 0;
}

function newerVersion() {
  return state.data.versions.at(-1).version > state[leading()];
}

function endOfFlights() {
  return Math.max(...sides().map((side) => side.replay?.duration(state.shown) ?? 0));
}

/** What is on screen: one version, or two when comparing. */
function sides() {
  const all = [{ fleet: fleets[0], number: state.left, color: LEFT_COLOR }];
  if (state.right !== null) all.push({ fleet: fleets[1], number: state.right, color: RIGHT_COLOR });
  return all.map((side) => ({ ...side, replay: side.fleet?.replay, name: `Version ${side.number}` }));
}

/** The side that the buttons, charts and training act on. */
function leading() {
  return state.right === null ? 'left' : 'right';
}

// ------------------------------------------------------------------ Drawing

let wordsWritten = 0;

function draw(dt) {
  const both = sides();
  const watched = state.rocket ?? 0;
  both.forEach((side) => {
    side.fleet.focus = state.camera === 'overview' ? null : watched;
    side.fleet.update(state.time);
  });
  const width = view.width / both.length;
  crew.update(dt, scope());
  both.forEach((side, i) => {
    crew.aim(subject(side.fleet), width / view.height);
    side.fleet.eye.copy(crew.camera.position);
    scenery.clearAir(crew.camera.position.z);
    fleets.forEach((fleet) => { fleet.group.visible = fleet === side.fleet; });
    renderer.setViewport(i * width, 0, width, view.height);
    renderer.setScissor(i * width, 0, width, view.height);
    renderer.render(scene, crew.camera);
    placeTag(tags[i], side.fleet, i * width, width);
  });
  crew.settle();
  if (both.length === 1) tags[1].hidden = true;

  const end = endOfFlights();
  if (document.activeElement !== page.time || state.playing) page.time.value = (1000 * state.time) / end;
  page['time-text'].textContent = `${Math.min(state.time, end).toFixed(1)} of ${end.toFixed(1)} s`;
  // Ten new readings per second are plenty for a person.
  const now = performance.now();
  if (now - wordsWritten < 100) return;
  wordsWritten = now;
  if (state.rocket !== null) card.show(state.rocket, both, state.time);
  page['altitude-line'].textContent = altitudeWords(both.at(-1).replay, state.shown, state.time);
}

/** What the camera keeps in the picture: one rocket, or all of them. */
function subject(fleet) {
  return state.camera === 'overview' ? fleet.middle : fleet.where[state.rocket ?? 0];
}

function scope() {
  const shown = sides().map((side) => side.fleet);
  return {
    subject: subject(shown[0]),
    half: Math.max(...shown.map((fleet) => fleet.half)),
    aspect: view.width / shown.length / view.height,
  };
}

/** The label that floats above the chosen rocket. */
function placeTag(tag, fleet, left, width) {
  tag.hidden = state.rocket === null;
  if (tag.hidden) return;
  top.copy(fleet.where[state.rocket]);
  top.z += 34;
  const at = crew.toScreen(top, width, view.height);
  tag.hidden = !at.visible || at.x < 0 || at.x > width;
  tag.textContent = `Rocket ${state.rocket + 1}`;
  tag.style.transform = `translate(${left + at.x}px, ${at.y}px) translate(-50%, -100%)`;
}
const top = new THREE.Vector3();

// ------------------------------------------------------------------ Choosing what to show

const replays = new Map(); // the most recently used ones, newest last

async function getReplay(run, version, wind) {
  const key = JSON.stringify([run, version, wind]);
  const found = replays.get(key) ?? loadReplay(run, version, wind);
  replays.delete(key);
  replays.set(key, found);
  if (replays.size > MOST_IN_MEMORY) replays.delete(replays.keys().next().value);
  try {
    return await found;
  } catch (problem) {
    replays.delete(key);
    throw problem;
  }
}

/** Somebody picked a version by hand, so stop moving on by ourselves. */
function choose(changes) {
  state.newest = false;
  setTimeLapse(false);
  return show(changes);
}

let latestRequest = 0;
let loading = false; // the clock waits meanwhile

/** Change the versions or the wind on screen, once the recordings are here. */
async function show(changes) {
  Object.assign(state, changes);
  const request = ++latestRequest;
  loading = true;
  showControls();
  const { run, left, right, wind } = state;
  const slow = setTimeout(() => say(wind === null
    ? 'Loading the flights ...'
    : `Flying ${right === null ? `version ${left}` : 'these versions'} again ${windWords(wind)} ...`), 400);
  try {
    const wanted = [left, right].filter((version) => version !== null);
    const found = await Promise.all(wanted.map((version) => getReplay(run, version, wind)));
    if (request !== latestRequest) return; // something else was chosen in the meantime
    found.forEach((replay, i) => { fleets[i].replay = replay; });
    if (state.playing) state.time = 0;
    say(null);
    showResults();
    if (state.timeLapse && state[leading()] < state.data.versions.at(-1).version) {
      getReplay(run, state[leading()] + 1, wind).catch(() => {}); // have the next one ready
    }
  } catch (problem) {
    if (request === latestRequest) say(problem.message);
  } finally {
    clearTimeout(slow);
    if (request === latestRequest) loading = false;
  }
}

let latestRun = 0;

async function openRun(name, { left, right } = {}) {
  const request = ++latestRun;
  const address = `runs/${encodeURIComponent(name)}`;
  const [data, about] = await Promise.all([askJson(address), askJson(`${address}/about`)]);
  if (request !== latestRun) return; // another run was chosen in the meantime
  const numbers = data.versions.map((v) => v.version);
  const training = data.info.status === 'training';
  Object.assign(state, { run: name, data, about, wind: null, rocket: null, newest: training && left === undefined });
  state.left = numbers.includes(left) ? left : training ? numbers.at(-1) : data.info.best_version ?? numbers.at(-1);
  state.right = numbers.includes(right) ? right : null;
  state.shown = Math.min(state.shown, data.info.flights);
  card = new Card(about.outcomes);
  card.hide();
  buildFleets();
  setShown(state.shown);
  page['run-choice'].value = name;
  page.wind.value = -1;
  setCamera(state.camera, false);
  await show({});
}

function setShown(count) {
  state.shown = count;
  fleets.forEach((fleet) => fleet.setShown(count));
  scenery.lightUp(new THREE.Vector3(), fieldHalfWidth(count));
  if (state.rocket !== null && state.rocket >= count) pickRocket(null);
  showControls();
}

function setCamera(mode, glide = true) {
  state.camera = mode;
  if (mode !== 'overview' && state.rocket === null) state.rocket = 0;
  crew.use(mode, { ...scope(), pad: fleets[0].pads[state.rocket ?? 0], glide });
  page.camera.value = mode;
}

function pickRocket(rocket) {
  state.rocket = rocket;
  if (rocket !== null) page.hint.hidden = true;
  wordsWritten = 0;
  if (rocket === null) {
    card.hide();
    if (state.camera !== 'overview') setCamera('overview');
  } else {
    setCamera(state.camera === 'ground' ? 'ground' : 'follow');
  }
}

function setTimeLapse(on) {
  state.timeLapse = on;
  showControls();
}

// ------------------------------------------------------------------ Words and numbers

function versionInfo(number) {
  return state.data.versions.find((v) => v.version === number);
}

/** What to say about version 0. */
function whereItBegan({ started_from: from, updates }) {
  if (from) return `taken from ${from.replace(':', ', version ')}`;
  return updates ? 'before any training' : 'without training';
}

/** Panels that depend on which versions are on screen. */
function showResults() {
  const both = sides().map((side) => ({
    ...side,
    version: versionInfo(side.number),
    score: side.replay.score,
    wind: state.wind,
    origin: whereItBegan(state.data.info),
  }));
  showHeadline(page.headline, both);
  showEndings(page['endings-rows'], both);
  charts.draw(
    state.data.versions,
    both.map((side) => ({ version: side.number, color: side.color })),
    state.about.challenge.landing_limits,
  );
  if (page['table-dialog'].open) showTable();
  location.replace(`#${new URLSearchParams({
    run: state.run, version: state.left, ...(state.right === null ? {} : { compare: state.right }),
  })}`);
}

function showControls() {
  if (!state.data) return;
  const { info, versions, latest } = state.data;
  const last = versions.at(-1).version;
  const comparing = state.right !== null;
  page.version.max = page.other.max = last;
  page.version.value = state.left;
  page.other.value = state.right ?? last;
  page.other.hidden = page.split.hidden = !comparing;
  page.previous.disabled = state[leading()] <= 0;
  page.next.disabled = state[leading()] >= last;
  const after = (number) => `${short(versionInfo(number).decisions)} decisions`;
  if (!info.updates) page['version-text'].textContent = 'Only one version, without training';
  else if (comparing) page['version-text'].textContent = `Versions ${state.left} and ${state.right} of ${last}`;
  else page['version-text'].textContent = `Version ${state.left} of ${last}, ${after(state.left)}`;
  page.stage.classList.toggle('comparing', comparing);
  if (comparing) {
    for (const [name, version] of [['name-left', state.left], ['name-right', state.right]]) {
      page[name].replaceChildren(`Version ${version}`, el('span', { className: 'when' }, `, ${after(version)}`));
    }
  }

  const training = info.status === 'training';
  if (!training && !newerVersion()) state.newest = false; // there is nothing left to wait for
  page['follow-training'].hidden = !training && !state.newest;
  page['follow-training'].ariaPressed = state.newest;
  page['play-all'].disabled = page.compare.disabled = versions.length < 2;
  page['play-all'].ariaPressed = state.timeLapse;
  page.compare.ariaPressed = comparing;
  page.play.textContent = state.playing ? 'Pause' : 'Play';
  page.shown.max = info.flights;
  page.shown.value = page['shown-text'].textContent = state.shown;
  showWind();

  const { challenge } = state.about;
  page['challenge-line'].textContent = `Challenge ${challenge.number}: ${challenge.name}`;
  page['status-dot'].className = training ? 'training' : '';
  const updates = latest?.update ?? 0;
  page['status-text'].textContent = {
    training: `Training: ${updates} of ${info.updates} updates`,
    finished: info.updates ? `Trained for ${updates} updates` : 'Flown without training',
    stopped: `Stopped after ${updates} of ${info.updates} updates`,
    failed: `Stopped by an error after ${updates} updates`,
  }[info.status];
}

function showWind() {
  const wind = Number(page.wind.value);
  page['wind-text'].textContent = wind < 0 ? 'as trained' : wind === 0 ? 'none' : `${wind} m/s`;
}

function showTable() {
  fillVersionsTable(page['versions-table'], state.data.versions, sides().map((s) => s.number), (version) => {
    choose({ [leading()]: version });
  });
}

/** A message over the picture. `null` takes it away. */
function say(words) {
  page.message.hidden = words === null;
  page.message.textContent = words ?? '';
}

// ------------------------------------------------------------------ Controls

const on = (id, event, action) => page[id].addEventListener(event, action);

on('run-choice', 'change', () => openRun(page['run-choice'].value).catch((problem) => say(problem.message)));
on('version', 'input', () => choose({ left: Number(page.version.value) }));
on('other', 'input', () => choose({ right: Number(page.other.value) }));
on('previous', 'click', () => stepVersion(-1));
on('next', 'click', () => stepVersion(1));
on('follow-training', 'click', () => {
  state.newest = !state.newest;
  setTimeLapse(false);
  if (state.newest && newerVersion()) show({ [leading()]: state.data.versions.at(-1).version });
});
on('play-all', 'click', () => {
  state.newest = false;
  setTimeLapse(!state.timeLapse);
  if (!state.timeLapse) return;
  setPlaying(true);
  // From the end there is nothing left to play, so start again from the untrained version.
  if (!newerVersion()) show({ [leading()]: state.right === null ? 0 : Math.min(state.left, state.right) });
});
on('compare', 'click', () => {
  if (state.right !== null) show({ left: state.right, right: null });
  // Before and after: the untrained version on the left, and what you were watching on the right.
  else show(state.left > 0 ? { left: 0, right: state.left } : { right: state.data.versions.at(-1).version });
  if (state.camera === 'overview') setCamera('overview'); // each picture is now wider or narrower
});
on('play', 'click', () => setPlaying(!state.playing));
on('time', 'input', () => {
  setPlaying(false);
  state.time = (Number(page.time.value) / 1000) * endOfFlights();
});
on('speed', 'change', () => { state.speed = Number(page.speed.value); });
on('camera', 'change', () => {
  setCamera(page.camera.value);
  if (state.camera === 'overview') pickRocket(null);
});
on('shown', 'input', () => {
  setShown(Number(page.shown.value));
  if (state.camera === 'overview') setCamera('overview');
});
on('wind', 'input', showWind);
on('wind', 'change', () => {
  const wind = Number(page.wind.value);
  show({ wind: wind < 0 ? null : wind });
});
on('card-close', 'click', () => pickRocket(null));
on('open-table', 'click', () => {
  showTable();
  page['table-dialog'].showModal();
});
on('open-about', 'click', () => {
  fillAbout(page.about, state.about);
  page['about-dialog'].showModal();
});
for (const button of document.querySelectorAll('dialog .close')) {
  button.addEventListener('click', () => button.closest('dialog').close());
}

function stepVersion(by) {
  const next = state[leading()] + by;
  if (next >= 0 && next <= state.data.versions.at(-1).version) choose({ [leading()]: next });
}

function setPlaying(on) {
  if (on && state.time >= endOfFlights()) state.time = 0;
  state.playing = on;
  showControls();
}

// A click chooses a rocket. A drag turns the camera, which OrbitControls takes care of.
let pressed = null;
on('scene', 'pointerdown', (event) => {
  pressed = event;
  page.hint.hidden = true;
});
on('scene', 'pointerup', (event) => {
  if (!pressed || Math.hypot(event.clientX - pressed.clientX, event.clientY - pressed.clientY) > 5) return;
  const both = sides();
  if (!both[0].replay) return;
  const width = view.width / both.length;
  const box = page.scene.getBoundingClientRect();
  const [x, y] = [event.clientX - box.left, event.clientY - box.top];
  const side = Math.min(Math.floor(x / width), both.length - 1);
  crew.aim(subject(both[side].fleet), width / view.height);
  const rocket = crew.rocketAt(both[side].fleet, x - side * width, y, width, view.height);
  crew.settle();
  if (rocket !== null) pickRocket(rocket);
});

document.addEventListener('keydown', (event) => {
  // Leave a key alone where it already means something. Space presses buttons, for example.
  const taken = event.key === ' ' ? 'input, select, dialog, button, a' : 'input, select, dialog';
  if (event.target.closest(taken) || event.ctrlKey || event.metaKey || event.altKey) return;
  const action = {
    ' ': () => setPlaying(!state.playing),
    ArrowLeft: () => stepVersion(-1),
    ArrowRight: () => stepVersion(1),
    Escape: () => pickRocket(null),
  }[event.key];
  if (!action || !state.data) return;
  event.preventDefault();
  action();
});

// ------------------------------------------------------------------ Keeping up with the server

/** Update the list of runs. Returns the name of the run that the server was started for. */
async function refreshRuns() {
  const { runs, current } = await askJson('runs');
  if (JSON.stringify(runs) !== JSON.stringify(state.runs)) {
    state.runs = runs;
    const options = runs.map((run) => el('option', { value: run.name }, run.name));
    page['run-choice'].replaceChildren(...options);
    page['run-choice'].value = state.run ?? '';
  }
  return current;
}

const wait = (ms) => new Promise((done) => { setTimeout(done, ms); });

async function start() {
  const wanted = new URLSearchParams(location.hash.slice(1));
  const number = (name) => (wanted.has(name) ? Number(wanted.get(name)) : undefined);
  let current; // the run this server was started for
  let trouble = false;
  for (;;) {
    try {
      const newest = await refreshRuns();
      const restarted = current !== undefined && newest !== current && state.run === current;
      const known = (name) => state.runs.some((run) => run.name === name);
      if (!state.run || restarted) {
        const name = !state.run && known(wanted.get('run')) ? wanted.get('run') : newest;
        if (known(name)) {
          await openRun(name, name === wanted.get('run') ? { left: number('version'), right: number('compare') } : {});
          current = newest;
        } else {
          say('Flying the first version. This takes a few seconds ...');
        }
      } else {
        const data = await askJson(`runs/${encodeURIComponent(state.run)}`);
        if (JSON.stringify(data) !== JSON.stringify(state.data) && data.info.name === state.run) {
          const more = data.versions.length !== state.data.versions.length;
          state.data = data;
          showControls();
          if (more && sides().every((side) => side.replay)) showResults();
        }
      }
      if (trouble) say(null);
      trouble = false;
    } catch (problem) {
      trouble = true;
      say(problem.message);
    }
    await wait(state.data?.info.status === 'training' || !state.run ? 1000 : 3000);
  }
}

requestAnimationFrame(frame);
start();
