// Three ways to look at the flights, and finding which rocket was clicked.
import * as THREE from './vendor/three.min.js';
import { fieldHalfWidth } from './scenery.js';

const ROCKET_HALF = 26; // m

export class CameraCrew {
  constructor(canvas) {
    this.camera = new THREE.PerspectiveCamera(40, 1, 2, 20000);
    this.camera.up.set(0, 0, 1);
    this.controls = new THREE.OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.addEventListener('start', () => { this.gliding = false; }); // the person takes over
    this.anchor = new THREE.Vector3(); // what the camera is tied to
    this.offset = new THREE.Vector3(); // where it glides to, seen from the anchor
    this.home = new THREE.Vector3(); // where the controls have put it
    this.mode = 'overview';
  }

  /** Choose a view. `glide` moves there smoothly instead of cutting. */
  use(mode, { shown, rocket, pad, aspect, glide }) {
    this.mode = mode;
    const { controls, camera, anchor, offset } = this;
    controls.enablePan = mode === 'overview';
    controls.minPolarAngle = 0.05;
    controls.maxPolarAngle = Math.PI / 2 + 0.12;
    controls.minDistance = 40;
    controls.maxDistance = 3000;
    if (mode === 'overview') {
      const half = fieldHalfWidth(shown);
      anchor.set(0, 0, 45);
      const back = (190 + 2.45 * half) * Math.max(1, 1.3 / aspect) ** 0.7; // further away in a narrow view
      offset.set(-0.42, -1, 0.4).normalize().multiplyScalar(back);
    } else if (mode === 'follow') {
      anchor.copy(rocket);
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

  /** Call once per frame. `rocket` is where the followed rocket is now. */
  update(dt, rocket) {
    const { controls, camera, anchor } = this;
    if (this.mode === 'follow') {
      step.subVectors(rocket, anchor);
      anchor.copy(rocket);
      controls.target.add(step);
      camera.position.add(step);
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
   * Point the camera for one picture. When comparing, each side follows its own rocket.
   * Call settle() afterwards, because the controls work from where they left the camera.
   */
  aim(rocket) {
    const { controls, camera, anchor, home, mode } = this;
    goal.copy(mode === 'ground' ? rocket : controls.target);
    camera.position.copy(home);
    if (mode === 'follow') {
      step.subVectors(rocket, anchor);
      camera.position.add(step);
      goal.add(step);
    }
    camera.position.z = Math.max(camera.position.z, 2.5); // stay above the sand
    camera.lookAt(goal);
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

const step = new THREE.Vector3();
const goal = new THREE.Vector3();
const spot = new THREE.Vector3();
