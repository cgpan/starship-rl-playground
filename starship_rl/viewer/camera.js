// Three ways to look at the flights, and finding which rocket was clicked.
import * as THREE from './vendor/three.min.js';

const ROCKET_HALF = 26; // m
const FIELD_OF_VIEW = 40; // degrees, top to bottom

export class CameraCrew {
  constructor(canvas) {
    this.camera = new THREE.PerspectiveCamera(FIELD_OF_VIEW, 1, 2, 60000);
    this.camera.up.set(0, 0, 1);
    this.controls = new THREE.OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.addEventListener('start', () => { this.gliding = false; }); // the person takes over
    this.anchor = new THREE.Vector3(); // what the camera is tied to
    this.offset = new THREE.Vector3(); // where it glides to, seen from the anchor
    this.home = new THREE.Vector3(); // where the controls have put it
    this.back = 1; // m from the anchor to where the overview starts out
    this.slope = 0; // rad, how far the overview looks down
    this.mode = 'overview';
  }

  /**
   * Choose a view. `subject` is what it keeps in the picture: a rocket, or the middle of all of them,
   * who are spread over `half` metres to each side. `glide` moves there smoothly instead of cutting.
   */
  use(mode, { subject, half, pad, aspect, glide }) {
    this.mode = mode;
    const { controls, camera, anchor, offset } = this;
    controls.enablePan = mode === 'overview';
    controls.minPolarAngle = 0.05;
    controls.maxPolarAngle = Math.PI / 2 + 0.12;
    controls.minDistance = 40;
    controls.maxDistance = 6000;
    if (mode === 'overview') {
      anchor.copy(subject);
      this.back = farEnough(half, aspect);
      this.slope = downwards(subject.z);
      raise(offset.set(-0.42, -1, 0).setLength(this.back), this.slope);
    } else if (mode === 'follow') {
      anchor.copy(subject);
      offset.set(-0.5, -1, 0.2).normalize().multiplyScalar(150);
    } else {
      // A tripod on the sand that always points at the rocket. Dragging walks it around the pad.
      anchor.copy(pad);
      offset.set(-0.5, -1, 0).normalize().multiplyScalar(105);
      controls.minPolarAngle = controls.maxPolarAngle = Math.PI / 2 - 0.03;
      offset.z = offset.length() * Math.tan(0.03);
    }
    this.gliding = glide;
    if (!glide) {
      controls.target.copy(anchor);
      camera.position.copy(anchor).add(offset);
    }
  }

  /** Call once per frame, with where the `subject` of this view is now. */
  update(dt, { subject, half, aspect }) {
    const { controls, camera, anchor } = this;
    if (this.mode !== 'ground') {
      step.subVectors(subject, anchor);
      anchor.copy(subject);
      controls.target.add(step);
      camera.position.add(step);
    }
    if (this.mode === 'overview') { // step back when the rockets spread out
      const back = farEnough(half, aspect);
      const grown = back / this.back;
      const slope = downwards(anchor.z);
      const more = slope - this.slope;
      Object.assign(this, { back, slope });
      raise(this.offset.multiplyScalar(grown), more);
      raise(camera.position.sub(controls.target).multiplyScalar(grown), more).add(controls.target);
    }
    if (this.gliding) {
      const share = 1 - Math.exp(-6 * dt);
      goal.copy(anchor).add(this.offset);
      controls.target.lerp(anchor, share);
      camera.position.lerp(goal, share);
      if (camera.position.distanceTo(goal) < 0.5) this.gliding = false;
    }
    controls.update();
    this.home.copy(camera.position);
  }

  /**
   * Point the camera for one picture. When comparing, each side follows its own rockets.
   * Call settle() afterwards, because the controls work from where they left the camera.
   */
  aim(subject, aspect) {
    const { controls, camera, anchor, home, mode } = this;
    goal.copy(mode === 'ground' ? subject : controls.target);
    camera.position.copy(home);
    if (mode !== 'ground') {
      step.subVectors(subject, anchor);
      camera.position.add(step);
      goal.add(step);
    }
    camera.position.z = Math.max(camera.position.z, 2.5); // stay above the sand
    camera.lookAt(goal);
    const far = Math.max(camera.position.distanceTo(goal), 1);
    // From the ground, zoom in on a rocket that is still high up, as a cameraman would.
    const zoomed = 2 * THREE.MathUtils.radToDeg(Math.atan((7 * ROCKET_HALF) / far));
    camera.fov = mode === 'ground' ? Math.min(FIELD_OF_VIEW, zoomed) : FIELD_OF_VIEW;
    camera.near = Math.max(0.015 * far, 1); // as far off as possible, which keeps distant shapes crisp
    camera.aspect = aspect;
    camera.updateProjectionMatrix();
  }

  settle() {
    this.camera.position.copy(this.home);
  }

  /** Where a point in the world appears, in pixels from the top left of a view of this size. */
  toScreen(point, width, height) {
    spot.copy(point).project(this.camera);
    return { x: ((spot.x + 1) / 2) * width, y: ((1 - spot.y) / 2) * height, visible: spot.z < 1 };
  }

  /** The rocket of `fleet` drawn nearest to a click, or null if none is close. */
  rocketAt(fleet, x, y, width, height) {
    let best = null;
    let least = Infinity;
    for (let i = 0; i < fleet.shown; i++) {
      const at = this.toScreen(fleet.where[i], width, height);
      if (!at.visible) continue;
      const far = this.camera.position.distanceTo(fleet.where[i]);
      const half = (ROCKET_HALF / far / Math.tan((this.camera.fov * Math.PI) / 360)) * (height / 2);
      const away = Math.hypot(at.x - x, at.y - y);
      if (away < Math.max(half, 24) && away < least) [best, least] = [i, away];
    }
    return best;
  }
}

/** How far back the overview has to be to show this much to each side. */
function farEnough(half, aspect) {
  return (190 + 2.45 * half) * Math.max(1, 1.3 / aspect) ** 0.7; // further away in a narrow view
}

/** The overview looks down on the pads, and nearly level at rockets that are still high up. */
function downwards(height) {
  return THREE.MathUtils.mapLinear(THREE.MathUtils.smoothstep(height, 100, 1500), 0, 1, 0.353, 0.12);
}

/** Swing an arm up by this many radians, without changing its length or its compass direction. */
function raise(arm, angle) {
  const length = arm.length();
  const flat = Math.max(Math.hypot(arm.x, arm.y), 1e-6);
  const now = THREE.MathUtils.clamp(Math.atan2(arm.z, flat) + angle, -0.12, 1.52);
  const across = (length * Math.cos(now)) / flat;
  return arm.set(arm.x * across, arm.y * across, length * Math.sin(now));
}

const step = new THREE.Vector3();
const goal = new THREE.Vector3();
const spot = new THREE.Vector3();
