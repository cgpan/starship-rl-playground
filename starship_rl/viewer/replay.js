// Reads the recordings made by starship_rl/training/replay.py and works out poses between frames.
import { ask } from './api.js';
import { Quaternion, Vector3 } from './vendor/three.min.js';

export const OUTCOME = { flying: 0, landed: 1, hitHard: 2, tipped: 3, missed: 4, flewAway: 5, noFuel: 6 };

export async function loadReplay(run, version, wind) {
  const extra = wind === null ? '' : `?wind=${wind}`;
  const response = await ask(`runs/${encodeURIComponent(run)}/replay/${version}${extra}`);
  return new Replay(await response.arrayBuffer(), version);
}

export class Replay {
  constructor(buffer, version) {
    const length = new DataView(buffer).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
    this.version = version;
    this.numbers = new Int16Array(buffer, 4 + length);
    this.rockets = header.rockets;
    this.frames = header.frames;
    this.stepTime = header.step_time;
    this.endFrame = header.end_frame;
    this.outcome = header.outcome;
    this.touched = header.touched;
    this.score = header.score;
    this.channels = new Map(header.channels.map((c, i) => [c.name, { index: i, scale: c.scale }]));
  }

  /** Seconds until rocket i's flight is over. */
  endTime(i) {
    return this.endFrame[i] * this.stepTime;
  }

  /** Seconds until the first `count` rockets are all done. */
  duration(count) {
    let last = 0;
    for (let i = 0; i < Math.min(count, this.rockets); i++) last = Math.max(last, this.endFrame[i]);
    return last * this.stepTime;
  }

  /** One recorded number. */
  at(channel, rocket, frame) {
    const { index, scale } = this.channels.get(channel);
    return this.numbers[(index * this.rockets + rocket) * this.frames + frame] * scale;
  }

  /** A channel at any time, in a straight line between frames. */
  value(channel, rocket, time) {
    const exact = Math.min(Math.max(time / this.stepTime, 0), this.endFrame[rocket]);
    const before = Math.floor(exact);
    const after = Math.min(before + 1, this.endFrame[rocket]);
    const from = this.at(channel, rocket, before);
    return from + (this.at(channel, rocket, after) - from) * (exact - before);
  }

  /** Position of the bottom of the ship and its attitude, relative to its own pad. */
  pose(rocket, time, position, attitude) {
    const end = this.endFrame[rocket];
    const exact = Math.min(Math.max(time / this.stepTime, 0), end);
    const a = Math.floor(exact);
    const b = Math.min(a + 1, end);
    const t = exact - a;
    // A curve that also matches the recorded speeds, so motion looks smooth. The last step was cut
    // short at the moment of touchdown, so it gets a straight line.
    const smooth = b < end && b > a;
    const axis = (name, speed) => {
      const p = this.at(name, rocket, a);
      const q = this.at(name, rocket, b);
      if (!smooth) return p + (q - p) * t;
      const u = this.at(speed, rocket, a) * this.stepTime;
      const v = this.at(speed, rocket, b) * this.stepTime;
      const s = 1 - t;
      return p * (1 + 2 * t) * s * s + u * t * s * s + q * t * t * (3 - 2 * t) - v * t * t * s;
    };
    position.set(axis('x', 'speed_x'), axis('y', 'speed_y'), axis('height', 'speed_up'));
    this.attitudeAt(rocket, a, attitude);
    if (b > a) attitude.slerp(this.attitudeAt(rocket, b, spare), t);
  }

  attitudeAt(rocket, frame, into) {
    return into
      .set(
        this.at('qx', rocket, frame), this.at('qy', rocket, frame),
        this.at('qz', rocket, frame), this.at('qw', rocket, frame),
      )
      .normalize();
  }

  /** The readings shown on the card of a chosen rocket. */
  readings(rocket, time) {
    const v = (name) => this.value(name, rocket, time);
    this.attitudeAt(rocket, Math.min(Math.round(time / this.stepTime), this.endFrame[rocket]), spare);
    const nose = up.set(0, 0, 1).applyQuaternion(spare);
    return {
      height: v('height'),
      falling: -v('speed_up'),
      sideways: Math.hypot(v('speed_x'), v('speed_y')),
      offset: Math.hypot(v('x'), v('y')),
      tilt: (Math.atan2(Math.hypot(nose.x, nose.y), nose.z) * 180) / Math.PI,
      fuel: v('fuel'),
      engines: [v('engine_1'), v('engine_2'), v('engine_3')],
      steer: [v('steer_x'), v('steer_y')],
      flaps: [v('flap_1'), v('flap_2'), v('flap_3'), v('flap_4')],
      outcome: time >= this.endTime(rocket) ? this.outcome[rocket] : OUTCOME.flying,
    };
  }
}

const spare = new Quaternion();
const up = new Vector3();
