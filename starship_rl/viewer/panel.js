// Everything on the page made of words and bars: results, the rocket card and the two dialogs.
import { el, percent, short } from './dom.js';

// ------------------------------------------------------------------ Results

/** Big landing rate for each version on screen. `sides` lists {version, score, color, wind, origin}. */
export function showHeadline(container, sides) {
  container.classList.toggle('two', sides.length > 1);
  container.replaceChildren(...sides.map(({ version, score, color, wind, origin }) => {
    const name = el('p', {}, `Version ${version.version}`);
    if (sides.length > 1) name.prepend(el('span', { className: 'key', style: { background: color } }));
    const when = version.decisions ? `after ${short(version.decisions)} decisions` : origin;
    return el(
      'div', {},
      el('p', { className: 'big' }, percent(score.landed)),
      el('p', {}, `of ${score.flights} flights landed`),
      name,
      el('p', { className: 'of' }, when),
      ...(wind === null ? [] : [el('p', { className: 'of' }, `flown again ${windWords(wind)}`)]),
    );
  }));
}

export function windWords(wind) {
  return wind === 0 ? 'with no wind' : `in a steady ${wind} m/s wind`;
}

/** One bar per way a flight can end, for each version on screen. */
export function showEndings(container, sides) {
  const most = Math.max(...sides.map((side) => side.score.flights));
  const rows = Object.keys(sides[0].score.outcomes).flatMap((name) => {
    const counts = sides.map((side) => side.score.outcomes[name]);
    const nothing = counts.every((count) => count === 0);
    return [
      el('span', { className: nothing ? 'zero' : '' }, name),
      el('span', { className: 'bars' }, ...sides.map((side, i) => el('i', {
        style: { width: `${(100 * counts[i]) / most}%`, background: side.color },
      }))),
      el('span', { className: `count${nothing ? ' zero' : ''}` }, counts.join(' | ')),
    ];
  });
  container.replaceChildren(...rows);
}

/** Where the rockets that still fly are now, on average. */
export function altitudeWords(replay, shown, time) {
  let [flying, height, falling] = [0, 0, 0];
  for (let i = 0; i < shown; i++) {
    if (time >= replay.endTime(i)) continue;
    flying += 1;
    height += replay.value('height', i, time);
    falling -= replay.value('speed_up', i, time);
  }
  if (!flying) return 'All flights are over';
  return `${Math.round(height / flying).toLocaleString('en')} m up, falling at ${Math.round(falling / flying)} m/s`;
}

// ------------------------------------------------------------------ The chosen rocket

const READINGS = [
  ['Height', (r) => `${r.height.toFixed(1)} m`],
  ['Falling', (r) => `${tidy(r.falling)} m/s`],
  ['Sideways', (r) => `${tidy(r.sideways)} m/s`],
  ['From pad centre', (r) => `${tidy(r.offset)} m`],
  ['Tilt', (r) => `${tidy(r.tilt)}\u00b0`],
  ['Engines', (r) => {
    const lit = r.engines.filter((thrust) => thrust > 0.02);
    if (!lit.length) return 'off';
    const mean = lit.reduce((sum, thrust) => sum + thrust, 0) / lit.length;
    return `${lit.length} at ${Math.round(100 * mean)}%`;
  }, (r) => Math.max(...r.engines)],
  ['Engine swivel', (r) => `${tidy(10 * Math.hypot(...r.steer))}\u00b0`],
  ['Flaps', (r) => {
    const open = r.flaps.map((share) => Math.round(100 * share));
    return open.every((share) => share === 0) ? 'folded' : `${open.join(', ')}% open`;
  }],
  ['Fuel', (r) => `${r.fuel.toFixed(1)} t`, (r, start) => r.fuel / start.fuel],
];

/** The readings of the rocket somebody clicked. */
export class Card {
  constructor(outcomes) {
    this.box = document.getElementById('card');
    this.head = document.getElementById('card-head');
    this.body = document.getElementById('card-body');
    this.outcomes = outcomes;
    this.columns = 0;
  }

  hide() {
    this.box.hidden = true;
  }

  /** `sides` lists {name, color, replay} for the one or two versions on screen. */
  show(rocket, sides, time) {
    this.box.hidden = false;
    document.getElementById('card-title').textContent = `Rocket ${rocket + 1}`;
    if (this.columns !== sides.length) this.build(sides.length);
    this.head.hidden = sides.length < 2;
    sides.forEach((side, column) => {
      this.names[column].textContent = side.name;
      const now = side.replay.readings(rocket, time);
      const start = side.replay.readings(rocket, 0);
      READINGS.forEach(([, words, share], row) => {
        const cell = this.cells[row][column];
        cell.words.textContent = words(now);
        if (cell.meter) cell.meter.style.width = `${100 * Math.min(share(now, start), 1)}%`;
      });
      this.results[column].textContent = this.outcomes[now.outcome];
    });
  }

  build(columns) {
    this.columns = columns;
    const perColumn = (make) => Array.from({ length: columns }, make);
    this.names = perColumn(() => el('td'));
    this.head.replaceChildren(el('tr', {}, el('th'), ...this.names));
    this.cells = READINGS.map(([, , share]) => perColumn(() => {
      const words = el('span');
      const meter = share && el('i');
      const cell = el('td', {}, words, ...(meter ? [el('span', { className: 'meter' }, meter)] : []));
      return { words, meter, cell };
    }));
    this.results = perColumn(() => el('td'));
    this.body.replaceChildren(
      ...READINGS.map(([name], row) => el('tr', {}, el('th', {}, name), ...this.cells[row].map((c) => c.cell))),
      el('tr', { className: 'result' }, el('th', {}, 'Result'), ...this.results),
    );
  }
}

/** One decimal, without "-0.0". */
function tidy(number) {
  return (Math.round(number * 10) / 10 || 0).toFixed(1);
}

// ------------------------------------------------------------------ Dialogs

export function fillVersionsTable(table, versions, chosen, onPick) {
  const number = (value, digits = 1) => (value === null ? 'none' : value.toFixed(digits));
  const columns = [
    ['Version', (v) => v.version],
    ['Decisions', (v) => v.decisions.toLocaleString('en')],
    ['Training time', (v) => `${v.seconds.toFixed(1)} s`],
    ['Landed', (v) => percent(v.score.landed)],
    ['Touchdown, m/s', (v) => number(v.score.touchdown_speed)],
    ['Fuel left, t', (v) => number(v.score.fuel_left)],
    ['Reward', (v) => number(v.score.reward)],
    // How the other flights ended. The landings already have their column.
    ...Object.keys(versions[0].score.outcomes).slice(1).map((name) => [name, (v) => v.score.outcomes[name]]),
  ];
  const head = el('thead', {}, el('tr', {}, ...columns.map(([name]) => el('th', { className: 'number' }, name))));
  const body = el('tbody', {}, ...versions.map((v) => el(
    'tr', { className: chosen.includes(v.version) ? 'chosen' : '', onclick: () => onPick(v.version) },
    ...columns.map(([, value]) => el('td', { className: 'number' }, `${value(v)}`)),
  )));
  table.replaceChildren(head, body);
}

const LABELS = {
  published: 'SpaceX states it',
  estimate: 'Someone outside SpaceX states it, or it follows from such a source',
  assumption: 'A guess, because we found nobody who states it',
};

export function fillAbout(container, { challenge, vehicle }) {
  const limits = challenge.landing_limits;
  const count = (label) => vehicle.filter((entry) => entry.label === label).length;
  container.replaceChildren(
    el('h3', {}, `Challenge ${challenge.number}: ${challenge.name}`),
    el('p', {}, challenge.goal),
    el('p', {}, `A touchdown counts as a landing at up to ${limits.falling_speed} m/s down, `
      + `${limits.sideways_speed} m/s sideways, ${limits.tilt}\u00b0 of tilt, ${limits.spin}\u00b0/s of spin and `
      + `${limits.distance} m from the pad centre. These limits are rules of the game, not SpaceX's.`),
    el('p', {}, `Simpler than the real ship: ${challenge.simplified}`),
    el('h3', {}, 'The rocket'),
    el('p', {}, 'This is a learning environment, not a validated model of Starship. '
      + `Of its ${vehicle.length} numbers, SpaceX published ${count('published')}, `
      + `${count('estimate')} are outside estimates and ${count('assumption')} are assumptions.`),
    el('table', {},
      el('thead', {}, el('tr', {}, ...['Number', 'Value', 'Where it comes from'].map((t) => el('th', {}, t)))),
      el('tbody', {}, ...vehicle.map((entry) => el('tr', {},
        el('td', {}, sentence(entry.name)),
        el('td', {}, `${entry.value.toLocaleString('en', { maximumSignificantDigits: 4 })} ${entry.unit === '-' ? '' : entry.unit}`),
        el('td', {},
          el('span', { title: LABELS[entry.label] }, sentence(entry.label)),
          ...(entry.source.startsWith('https://')
            ? [': ', el('a', { href: entry.source, target: '_blank', rel: 'noreferrer' }, new URL(entry.source).hostname)]
            : []),
          ...(entry.note ? [el('div', { className: 'note' }, entry.note)] : []),
        ),
      ))),
    ),
  );
}

function sentence(name) {
  const words = name.replaceAll('_', ' ');
  return words[0].toUpperCase() + words.slice(1);
}
