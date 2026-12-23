// Four small charts of how training went, with one point per saved version.
import { el, percent, short, svg } from './dom.js';

const WIDTH = 308;
const HEIGHT = 64;
const LEFT = 34; // room for the numbers beside the axis
const RIGHT = 8;
const TOP = 6;
const BOTTOM = 6;

const CHARTS = [
  { title: 'Landed', value: (s) => s.landed, format: percent, range: () => [0, 1], tick: percent },
  {
    title: 'Touchdown speed',
    value: (s) => s.touchdown_speed,
    format: (v) => `${v.toFixed(1)} m/s`,
    range: (values) => [0, Math.max(...values, 4)],
    limit: 'falling_speed',
  },
  {
    title: 'Reward per flight',
    value: (s) => s.reward,
    format: (v) => v.toFixed(1),
    range: (values) => [Math.min(...values, 0), Math.max(...values, 0)],
  },
  {
    title: 'Fuel left after landing',
    value: (s) => s.fuel_left,
    format: (v) => `${v.toFixed(1)} t`,
    range: (values) => [0, Math.max(...values, 1)],
  },
];

export class Charts {
  /** `onPick(version)` is called when somebody clicks a point in time. */
  constructor(container, onPick) {
    this.container = container;
    this.onPick = onPick;
    this.versions = [];
    this.tip = el('div', { id: 'tip', hidden: true });
    document.body.append(this.tip);
    container.addEventListener('pointermove', (event) => this.hover(event));
    container.addEventListener('pointerleave', () => this.hover(null));
    container.addEventListener('click', (event) => {
      const version = this.versionAt(event);
      if (version) onPick(version.version);
    });
  }

  /** Draw all versions. `chosen` lists [{version, color}] for the ones on screen. */
  draw(versions, chosen, limits) {
    this.versions = versions;
    const last = versions.at(-1).decisions; // 0 if nothing was trained
    this.x = (decisions) => LEFT + (decisions / Math.max(last, 1)) * (WIDTH - LEFT - RIGHT);
    this.lines = [];
    const figures = CHARTS.map((chart) => this.figure(chart, chosen, limits));
    this.container.replaceChildren(...figures, this.axis(last));
  }

  figure(chart, chosen, limits) {
    const points = this.versions.map((v) => ({ ...v, y: chart.value(v.score) }));
    const known = points.filter((p) => p.y !== null);
    const [low, high] = chart.range(known.map((p) => p.y));
    const y = (value) => TOP + (1 - (value - low) / (high - low)) * (HEIGHT - TOP - BOTTOM);

    const picture = svg('svg', { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, 'aria-hidden': 'true' });
    for (const tick of roundTicks(low, high)) {
      picture.append(
        svg('line', { x1: LEFT, x2: WIDTH - RIGHT, y1: y(tick), y2: y(tick), stroke: 'var(--line)' }),
        svg('text', { x: LEFT - 6, y: y(tick) + 4, 'text-anchor': 'end' }, chart.tick ? chart.tick(tick) : `${tick}`),
      );
    }
    if (chart.limit) {
      const limit = limits[chart.limit];
      picture.append(
        svg('line', {
          x1: LEFT, x2: WIDTH - RIGHT, y1: y(limit), y2: y(limit),
          stroke: 'var(--soft)', 'stroke-dasharray': '4 4',
        }),
        svg('text', { x: WIDTH - RIGHT, y: y(limit) - 5, 'text-anchor': 'end' }, `limit ${limit} m/s`),
      );
    }
    const cross = svg('line', { y1: 0, y2: HEIGHT, stroke: 'var(--soft)', visibility: 'hidden' });
    this.lines.push(cross);
    picture.append(cross);

    picture.append(svg('path', {
      d: path(points, (p) => this.x(p.decisions), y),
      fill: 'none', stroke: 'var(--text)', 'stroke-width': 2, 'stroke-linejoin': 'round',
    }));
    // A version with no neighbours would leave no line at all, so it gets a dot.
    points.forEach((p, i) => {
      const alone = p.y !== null && (points[i - 1]?.y ?? null) === null && (points[i + 1]?.y ?? null) === null;
      if (alone) picture.append(svg('circle', { cx: this.x(p.decisions), cy: y(p.y), r: 2.5, fill: 'var(--text)' }));
    });
    const now = el('span', { className: 'now' });
    for (const { version, color } of chosen) {
      const point = points.find((p) => p.version === version);
      if (!point) continue;
      if (point.y !== null) {
        picture.append(svg('circle', {
          cx: this.x(point.decisions), cy: y(point.y), r: 5,
          fill: color, stroke: 'var(--surface)', 'stroke-width': 2,
        }));
      }
      const words = point.y === null ? 'none' : chart.format(point.y);
      if (chosen.length === 1) now.append(words);
      else now.append(el('span', { className: 'key', style: { background: color } }), words);
    }
    const caption = el('figcaption', {}, el('h3', {}, chart.title), now);
    return el('figure', {}, caption, picture);
  }

  /** Decisions along the bottom, once for all four charts. */
  axis(last) {
    const y = 10;
    const start = svg('text', { x: LEFT, y }, last ? '0' : '0 decisions');
    const end = svg('text', { x: WIDTH - RIGHT, y, 'text-anchor': 'end' }, `${short(last)} decisions`);
    return svg(
      'svg', { viewBox: `0 0 ${WIDTH} 14`, class: 'axis', 'aria-hidden': 'true' },
      ...(last ? [start, end] : [start]),
    );
  }

  versionAt(event) {
    const box = event.target.closest('svg')?.getBoundingClientRect();
    if (!box || !this.versions.length) return null;
    const x = ((event.clientX - box.left) / box.width) * WIDTH;
    const away = (v) => Math.abs(this.x(v.decisions) - x);
    return this.versions.reduce((best, v) => (away(v) < away(best) ? v : best));
  }

  hover(event) {
    const version = event && this.versionAt(event);
    this.tip.hidden = !version;
    for (const line of this.lines ?? []) {
      line.setAttribute('visibility', version ? 'visible' : 'hidden');
      if (version) {
        line.setAttribute('x1', this.x(version.decisions));
        line.setAttribute('x2', this.x(version.decisions));
      }
    }
    if (!version) return;
    this.tip.replaceChildren(
      el('strong', {}, `Version ${version.version}`),
      el('span', {}, `after ${short(version.decisions)} decisions`),
      ...CHARTS.map((chart) => {
        const value = chart.value(version.score);
        return el('div', {}, el('span', {}, `${chart.title}: `), value === null ? 'none' : chart.format(value));
      }),
    );
    const { width, height } = this.tip.getBoundingClientRect();
    const left = event.clientX - width - 16;
    this.tip.style.left = `${left > 8 ? left : event.clientX + 16}px`;
    this.tip.style.top = `${Math.min(event.clientY + 12, window.innerHeight - height - 8)}px`;
  }
}

/** An SVG path with a gap wherever a value is missing. */
function path(points, x, y) {
  let line = '';
  let drawing = false;
  for (const point of points) {
    if (point.y === null) {
      drawing = false;
      continue;
    }
    line += `${drawing ? 'L' : 'M'}${x(point).toFixed(1)} ${y(point.y).toFixed(1)}`;
    drawing = true;
  }
  return line;
}

/** The round numbers between `low` and `high`: two to five of them. */
export function roundTicks(low, high) {
  const span = high - low || 1;
  const size = 10 ** Math.floor(Math.log10(span / 2));
  const step = [5, 2, 1].map((m) => m * size).find((s) => s <= span / 2);
  const first = Math.ceil(low / step - 1e-9);
  const last = Math.floor(high / step + 1e-9);
  // Multiplying whole numbers avoids ticks such as 0.30000000000000004.
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(6)));
}
