// Draws every rocket of one recording, with its flames, crashes and landing mark.
import * as THREE from './vendor/three.min.js';
import { OUTCOME } from './replay.js';
import { fieldHalfWidth, padPositions, seededRandom } from './scenery.js';

const HEIGHT = 52;
const RADIUS = 4.5;
const GIMBAL_LIMIT = THREE.MathUtils.degToRad(10);
const FALL_OVER_TIME = 2.6; // s for a tipped ship to hit the ground
const EYE_LEVEL = 45; // m, where the overview looks once the rockets are down
const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);
const UP = new THREE.Vector3(0, 0, 1);

// Colours that mean something. The marks also differ in shape: a ring with a tick, or a cross.
const GOOD = 0x3fd35a;
const BAD = 0xf0524f;

export class Fleet {
  constructor(count, engineLayout) {
    this.group = new THREE.Group();
    this.count = count;
    this.shown = count;
    this.pads = padPositions(count);
    this.engines = engineLayout;
    this.replay = null;
    this.focus = null; // index of the rocket to keep in clear view, or null
    this.eye = new THREE.Vector3(); // where it is seen from
    this.build();
  }

  build() {
    const add = (geometry, material, copies = 1, shadow = true) => {
      const mesh = new THREE.InstancedMesh(geometry, material, this.count * copies);
      mesh.frustumCulled = false;
      mesh.castShadow = shadow;
      mesh.receiveShadow = shadow;
      this.group.add(mesh);
      return mesh;
    };
    const parts = rocketParts();
    this.body = add(parts.steel, new THREE.MeshStandardMaterial({
      color: 0xc9ced4, metalness: 0.92, roughness: 0.34, side: THREE.DoubleSide,
    }));
    this.tiles = add(parts.tiles, new THREE.MeshStandardMaterial({ color: 0x1f2125, roughness: 0.62 }));
    this.tiles.instanceMatrix = this.body.instanceMatrix; // these move together
    this.bells = add(parts.bells, new THREE.MeshStandardMaterial({
      color: 0x5b4f48, metalness: 0.8, roughness: 0.45, side: THREE.DoubleSide,
    }));
    this.bells.instanceMatrix = this.body.instanceMatrix;
    const flapMaterial = new THREE.MeshStandardMaterial({
      color: 0x24262a, roughness: 0.7, metalness: 0.2, side: THREE.DoubleSide,
    });
    this.frontFlaps = add(parts.frontFlap, flapMaterial, 2);
    this.backFlaps = add(parts.backFlap, flapMaterial, 2);

    this.padMesh = add(padGeometry(), new THREE.MeshStandardMaterial({ color: 0xb9b4aa, roughness: 0.95 }));
    this.padMesh.castShadow = false;
    this.rings = add(new THREE.RingGeometry(9.4, 10.2, 48), new THREE.MeshBasicMaterial({ color: 0xffffff }), 1, false);
    this.ticks = add(tickGeometry(), new THREE.MeshBasicMaterial({ color: GOOD }), 1, false);
    this.crosses = add(crossGeometry(), new THREE.MeshBasicMaterial({ color: BAD }), 1, false);

    this.flames = add(flameGeometry(), flameMaterial(), this.engines.length, false);
    this.flamePower = instanceNumbers(this.flames, 'power');
    instanceNumbers(this.flames, 'seed', true);
    this.dust = add(new THREE.PlaneGeometry(2, 2), dustMaterial(), 1, false);
    this.dustPower = instanceNumbers(this.dust, 'power');
    instanceNumbers(this.dust, 'seed', true);
    this.blasts = add(new THREE.PlaneGeometry(2, 2), blastMaterial(), 1, false);
    this.blastAge = instanceNumbers(this.blasts, 'age');
    instanceNumbers(this.blasts, 'seed', true);
    this.flames.renderOrder = 2;
    this.dust.renderOrder = 1;
    this.blasts.renderOrder = 3;

    this.pads.forEach((pad, i) => {
      matrix.makeTranslation(pad.x, pad.y, 0);
      this.padMesh.setMatrixAt(i, matrix);
      matrix.makeTranslation(pad.x, pad.y, 0.62);
      this.rings.setMatrixAt(i, matrix);
    });
    this.where = this.pads.map((pad) => pad.clone().setZ(HEIGHT / 2)); // middle of each rocket now
    this.middle = new THREE.Vector3(0, 0, EYE_LEVEL); // of all rockets shown, for the camera
    this.half = fieldHalfWidth(this.count); // how far they are spread out from there, in metres
  }

  /** Show the first `count` rockets. */
  setShown(count) {
    this.shown = Math.min(count, this.count);
    for (const mesh of [this.body, this.tiles, this.bells, this.padMesh, this.rings, this.ticks, this.crosses, this.dust, this.blasts]) {
      mesh.count = this.shown;
    }
    this.frontFlaps.count = this.backFlaps.count = 2 * this.shown;
    this.flames.count = this.engines.length * this.shown;
  }

  /** Move everything to where it is `time` seconds into the recording. */
  update(time) {
    const { replay, focus } = this;
    if (!replay) return;
    const clear = focus === null ? 0 : this.where[focus].distanceTo(this.eye) - RADIUS;
    for (let i = 0; i < this.shown; i++) this.updateRocket(replay, i, time, i === focus ? 0 : clear);
    const moved = [this.body, this.frontFlaps, this.backFlaps, this.ticks, this.crosses, this.flames, this.dust, this.blasts];
    for (const mesh of moved) mesh.instanceMatrix.needsUpdate = true;
    this.flamePower.needsUpdate = this.dustPower.needsUpdate = this.blastAge.needsUpdate = true;
    this.flames.material.uniforms.time.value = time;
    this.dust.material.uniforms.time.value = time;
    this.findMiddle();
  }

  /** Where the camera should look to have everybody in the picture. Down low that is the pads. */
  findMiddle() {
    const { where, shown, middle } = this;
    const mean = offset.set(0, 0, 0);
    for (let i = 0; i < shown; i++) mean.addScaledVector(where[i], 1 / shown);
    let sideways = 0;
    let upwards = 0;
    for (let i = 0; i < shown; i++) {
      sideways += ((where[i].x - mean.x) ** 2 + (where[i].y - mean.y) ** 2) / shown;
      upwards += (where[i].z - mean.z) ** 2 / shown;
    }
    const high = Math.max(mean.z - HEIGHT / 2 - 160, 0);
    const share = Math.min(high / 300, 1);
    middle.set(mean.x * share, mean.y * share, EYE_LEVEL + high + 140 * share);
    // For rockets spread evenly, these factors turn the typical distance into the largest one.
    // The picture is wider than it is high, and its height covers about 0.9 of ``half`` plus 70 m.
    const needed = Math.max(1.22 * Math.sqrt(sideways), (1.73 * Math.sqrt(upwards) - 70) / 0.9);
    this.half = Math.max(fieldHalfWidth(shown), needed * share);
  }

  /** `clear` hides the rocket if it is closer to the eye than this many metres. */
  updateRocket(replay, i, time, clear) {
    const pad = this.pads[i];
    replay.pose(i, time, position, attitude);
    const since = time - replay.endTime(i); // s after the flight ended, negative before
    const outcome = since >= 0 ? replay.outcome[i] : OUTCOME.flying;
    const touched = replay.touched[i];
    let visible = true;
    let blastAge = -1;

    if (outcome === OUTCOME.tipped && touched) {
      topple(replay, i, since);
      blastAge = since - FALL_OVER_TIME;
      visible = blastAge < 0.15;
    } else if (![OUTCOME.flying, OUTCOME.landed, OUTCOME.missed].includes(outcome)) {
      blastAge = since;
      visible = since < 0.12;
    }

    position.add(pad);
    whole.compose(position, attitude, one);
    this.where[i].set(0, 0, HEIGHT / 2).applyMatrix4(whole);
    if (this.where[i].distanceTo(this.eye) < clear) visible = false;
    this.body.setMatrixAt(i, visible ? whole : HIDDEN);
    this.placeFlaps(replay, i, time, visible);
    this.placeFlames(replay, i, time, visible ? Math.max(0, 1 - Math.max(since, 0) / 0.3) : 0);

    const landed = outcome === OUTCOME.landed;
    this.ticks.setMatrixAt(i, landed ? matrix.makeTranslation(pad.x, pad.y, 0.66) : HIDDEN);
    const failed = outcome !== OUTCOME.flying && !landed;
    this.crosses.setMatrixAt(i, failed ? matrix.makeTranslation(pad.x, pad.y, 0.66) : HIDDEN);

    if (blastAge >= 0 && blastAge < 4) {
      const size = touched ? 34 : 24;
      const middle = outcome === OUTCOME.tipped || !touched ? this.where[i] : position;
      matrix.makeScale(size, size, size).setPosition(middle.x, middle.y, touched ? 14 : middle.z);
      this.blasts.setMatrixAt(i, matrix);
      this.blastAge.setX(i, blastAge);
    } else {
      this.blasts.setMatrixAt(i, HIDDEN);
    }
  }

  placeFlaps(replay, i, time, visible) {
    const names = ['flap_1', 'flap_2', 'flap_3', 'flap_4'];
    for (let k = 0; k < 4; k++) {
      const mesh = k < 2 ? this.frontFlaps : this.backFlaps;
      const slot = 2 * i + (k % 2);
      if (!visible) {
        mesh.setMatrixAt(slot, HIDDEN);
        continue;
      }
      const side = k % 2 === 0 ? 1 : -1; // north or south side of the ship
      const swing = (1 - replay.value(names[k], i, time)) * THREE.MathUtils.degToRad(72);
      const hinge = k < 2 ? 3.1 : 4.2;
      part.makeRotationZ(side * swing);
      part.setPosition(-0.8, side * hinge, 0);
      if (side < 0) part.multiply(mirror);
      mesh.setMatrixAt(slot, part.premultiply(whole));
    }
  }

  placeFlames(replay, i, time, strength) {
    const steerX = -replay.value('steer_x', i, time) * GIMBAL_LIMIT;
    const steerY = -replay.value('steer_y', i, time) * GIMBAL_LIMIT;
    direction.set(Math.tan(steerX), Math.tan(steerY), 1).normalize();
    turn.setFromUnitVectors(UP, direction);
    let total = 0;
    this.engines.forEach((engine, k) => {
      const slot = this.engines.length * i + k;
      const thrust = replay.value(engine.channel, i, time) * strength;
      total += thrust;
      this.flamePower.setX(slot, thrust);
      if (thrust < 0.02) {
        this.flames.setMatrixAt(slot, HIDDEN);
        return;
      }
      const length = 9 + 27 * thrust;
      part.compose(offset.set(engine.x, engine.y, 0.6), turn, size.set(1.5, 1.5, length));
      this.flames.setMatrixAt(slot, part.premultiply(whole));
    });
    // Dust kicks up where the flame reaches the ground.
    const near = Math.max(0, 1 - position.z / 45) * Math.min(1, total * 1.4);
    this.dustPower.setX(i, near);
    if (near > 0.01) {
      const spread = 16 + 22 * near;
      this.dust.setMatrixAt(i, matrix.makeScale(spread, spread, 1).setPosition(position.x, position.y, 0.9));
    } else {
      this.dust.setMatrixAt(i, HIDDEN);
    }
  }

  dispose() {
    this.group.traverse((thing) => {
      thing.geometry?.dispose();
      thing.material?.dispose();
      thing.dispose?.();
    });
  }
}

/** Tip a badly landed ship over its edge. Changes `position` and `attitude`. */
function topple(replay, i, since) {
  lean.set(0, 0, 1).applyQuaternion(attitude);
  const start = Math.atan2(Math.hypot(lean.x, lean.y), lean.z);
  lean.z = 0;
  if (lean.length() < 0.03) { // nearly upright, so it trips over the way it was sliding
    const end = replay.endFrame[i];
    lean.set(replay.at('speed_x', i, end), replay.at('speed_y', i, end), 0);
  }
  if (lean.length() < 1e-4) lean.set(1, 0, 0);
  lean.normalize();
  const share = Math.min(since / FALL_OVER_TIME, 1);
  const angle = (Math.PI / 2 - start) * (Math.cosh(3.2 * share) - 1) / (Math.cosh(3.2) - 1);
  axis.crossVectors(UP, lean);
  turn.setFromAxisAngle(axis, angle);
  attitude.premultiply(turn);
  offset.copy(lean).multiplyScalar(RADIUS); // from the middle of the bottom to the edge it tips over
  position.add(offset).sub(offset.applyQuaternion(turn));
}

// ------------------------------------------------------------------ Shapes

function rocketParts() {
  const straight = 37;
  const nose = HEIGHT - straight;
  const curve = (RADIUS ** 2 + nose ** 2) / (2 * RADIUS); // radius of the arc that shapes the nose
  const outline = [new THREE.Vector2(RADIUS, 0), new THREE.Vector2(RADIUS, 12), new THREE.Vector2(RADIUS, straight)];
  for (let k = 1; k <= 12; k++) {
    const h = (nose * k) / 12;
    outline.push(new THREE.Vector2(Math.max(Math.sqrt(curve ** 2 - h ** 2) + RADIUS - curve, 0.02), straight + h));
  }
  const upright = (geometry) => geometry.rotateX(Math.PI / 2); // three.js spins shapes around y
  const steel = upright(new THREE.LatheGeometry(outline, 36));
  const shell = outline.map((p) => new THREE.Vector2(p.x * 1.004 + 0.03, p.y));
  // Black heat-shield tiles cover the belly, which is the +x half.
  const tiles = upright(new THREE.LatheGeometry(shell, 20, 0, Math.PI));

  const bell = (radius, x, y) => {
    const shape = [[0.35, 2.9], [0.3, 2.2], [0.62, 1.2], [0.86, 0.5], [1, 0]].map(
      ([r, h]) => new THREE.Vector2(r * radius, h - 0.1),
    );
    return upright(new THREE.LatheGeometry(shape, 14)).translate(x, y, 0);
  };
  const around = (angle, radius) => [radius * Math.cos(angle), radius * Math.sin(angle)];
  const turns = [90, 210, 330].map(THREE.MathUtils.degToRad);
  const bells = THREE.mergeGeometries([
    ...turns.map((a) => bell(0.65, ...around(a, 1.0))),
    ...turns.map((a) => bell(1.15, ...around(a + Math.PI / 3, 2.9))),
    new THREE.CircleGeometry(RADIUS - 0.05, 32).translate(0, 0, 2.6).toNonIndexed(),
  ].map((g) => (g.index ? g.toNonIndexed() : g)));

  return { steel, tiles, bells, frontFlap: plate(FRONT_FLAP), backFlap: plate(BACK_FLAP) };
}

// Flap outlines as (distance out from the hinge, height above the bottom), in metres.
const FRONT_FLAP = [[-1.5, 38.5], [3.9, 39], [4.1, 42.5], [1.2, 47.5], [-1.5, 48]];
const BACK_FLAP = [[-0.5, 1.5], [6.6, 2], [6.8, 8], [2.4, 15.5], [-0.5, 16]];

function plate(outline) {
  const shape = new THREE.Shape(outline.map(([out, up]) => new THREE.Vector2(out, up)));
  return new THREE.ExtrudeGeometry(shape, { depth: 0.5, bevelEnabled: false })
    .translate(0, 0, -0.25)
    .applyMatrix4(new THREE.Matrix4().set(0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1));
}

function padGeometry() {
  return new THREE.CylinderGeometry(15, 15.6, 0.6, 40).rotateX(Math.PI / 2).translate(0, 0, 0.3);
}

function tickGeometry() {
  const tick = new THREE.Shape(
    [[-6.2, 0.4], [-4.4, 2.2], [-1.6, -0.6], [4.6, 5.6], [6.4, 3.8], [-1.6, -4.2]].map(([x, y]) => new THREE.Vector2(x, y)),
  );
  return THREE.mergeGeometries([
    new THREE.RingGeometry(10.2, 14, 48).toNonIndexed(),
    new THREE.ShapeGeometry(tick).toNonIndexed(),
  ]);
}

function crossGeometry() {
  const bar = () => new THREE.PlaneGeometry(29, 4.4);
  return THREE.mergeGeometries([bar().rotateZ(Math.PI / 4), bar().rotateZ(-Math.PI / 4)]);
}

/** A tube hanging down from the engine: z from 0 (nozzle) to -1 (tip). */
function flameGeometry() {
  return new THREE.CylinderGeometry(1, 1, 1, 16, 14, true).rotateX(Math.PI / 2).translate(0, 0, -0.5);
}

function instanceNumbers(mesh, name, random = false) {
  const numbers = new Float32Array(mesh.count);
  if (random) {
    const next = seededRandom(mesh.count);
    numbers.forEach((_, i) => { numbers[i] = next(); });
  }
  const attribute = new THREE.InstancedBufferAttribute(numbers, 1);
  mesh.geometry.setAttribute(name, attribute);
  return attribute;
}

// ------------------------------------------------------------------ Fire, dust and smoke

const NOISE = /* glsl */ `
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  float clouds(vec2 p) { return 0.55 * noise(p) + 0.3 * noise(p * 2.1 + 5.0) + 0.15 * noise(p * 4.3 + 9.0); }`;

function flameMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: { time: { value: 0 } },
    vertexShader: /* glsl */ `
      attribute float power;
      attribute float seed;
      uniform float time;
      varying float along;
      varying float strength;
      varying float facing;
      varying float worldHeight;
      void main() {
        along = -position.z;
        strength = power;
        float width = mix(0.55, 1.0, smoothstep(0.0, 0.3, along)) * (1.0 - 0.8 * smoothstep(0.35, 1.0, along));
        width *= 1.0 + 0.07 * sin(time * 47.0 + seed * 40.0 + along * 21.0);
        vec3 p = vec3(position.xy * width, position.z * (1.0 + 0.05 * sin(time * 31.0 + seed * 60.0)));
        vec4 world = modelMatrix * instanceMatrix * vec4(p, 1.0);
        worldHeight = world.z;
        vec4 view = viewMatrix * world;
        vec3 side = normalize(mat3(viewMatrix) * mat3(modelMatrix) * mat3(instanceMatrix) * vec3(position.xy, 0.0));
        facing = abs(dot(side, normalize(-view.xyz)));
        gl_Position = projectionMatrix * view;
      }`,
    fragmentShader: /* glsl */ `
      varying float along;
      varying float strength;
      varying float facing;
      varying float worldHeight;
      void main() {
        if (worldHeight < 0.7) discard;
        vec3 hot = vec3(0.86, 0.90, 1.0);
        vec3 middle = vec3(1.0, 0.62, 0.40);
        vec3 cool = vec3(0.95, 0.30, 0.16);
        vec3 color = mix(hot, middle, smoothstep(0.02, 0.35, along));
        color = mix(color, cool, smoothstep(0.35, 0.95, along));
        float diamonds = 1.0 + 0.45 * exp(-3.0 * along) * sin(along * 52.0);
        float fade = pow(1.0 - along, 1.35) * pow(facing, 2.4) * smoothstep(0.0, 0.3, strength);
        gl_FragColor = vec4(color * diamonds * 1.1, fade);
      }`,
  });
}

function dustMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { time: { value: 0 } },
    vertexShader: /* glsl */ `
      attribute float power;
      attribute float seed;
      varying vec2 spot;
      varying float strength;
      varying float offset;
      void main() {
        spot = position.xy;
        strength = power;
        offset = seed * 50.0;
        gl_Position = projectionMatrix * viewMatrix * modelMatrix * instanceMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      uniform float time;
      varying vec2 spot;
      varying float strength;
      varying float offset;
      ${NOISE}
      void main() {
        float r = length(spot);
        float puff = clouds(vec2(atan(spot.y, spot.x) * 2.0 + offset, r * 4.0 - time * 3.0));
        float ring = smoothstep(0.12, 0.4, r) * (1.0 - smoothstep(0.55, 1.0, r));
        float glow = exp(-r * 9.0);
        vec3 color = mix(vec3(0.84, 0.75, 0.63), vec3(1.0, 0.72, 0.45), glow);
        gl_FragColor = vec4(color, strength * max(0.85 * ring * (0.35 + 0.9 * puff), glow));
      }`,
  });
}

function blastMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: /* glsl */ `
      attribute float age;
      attribute float seed;
      varying vec2 spot;
      varying float years;
      varying float offset;
      varying float height;
      void main() {
        spot = position.xy;
        years = age;
        offset = seed * 80.0;
        // Always face the camera. The matrix holds only a place and a size.
        vec4 middle = viewMatrix * modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        float size = instanceMatrix[0][0] * (0.35 + 0.65 * (1.0 - exp(-age * 5.0)) + 0.12 * age);
        middle.xyz += vec3(position.xy * size, size * 0.4);
        middle.y += age * 3.0;
        height = (transpose(mat3(viewMatrix)) * (middle.xyz - viewMatrix[3].xyz)).z;
        gl_Position = projectionMatrix * middle;
      }`,
    fragmentShader: /* glsl */ `
      varying vec2 spot;
      varying float years;
      varying float offset;
      varying float height;
      ${NOISE}
      void main() {
        float r = length(spot);
        float n = clouds(spot * 2.6 + offset + vec2(0.0, -years * 0.5));
        float shape = 1.0 - smoothstep(0.35 + 0.5 * n, 0.55 + 0.5 * n, r);
        float heat = clamp(1.5 - years * 1.5 - r * 0.9 + (n - 0.5) * 1.4, 0.0, 1.0);
        vec3 fire = mix(vec3(0.85, 0.20, 0.04), vec3(1.0, 0.88, 0.60), heat);
        vec3 smoke = mix(vec3(0.10, 0.09, 0.09), vec3(0.42, 0.38, 0.35), n);
        vec3 color = mix(smoke, fire, smoothstep(0.02, 0.3, heat));
        // Thin out towards the ground, where the flat picture would otherwise end in a straight edge.
        shape *= smoothstep(0.0, 9.0, height);
        gl_FragColor = vec4(color, shape * 0.95 * (1.0 - smoothstep(1.0, 3.6, years)));
      }`,
  });
}

// Reused every frame, so that drawing creates no garbage.
const position = new THREE.Vector3();
const attitude = new THREE.Quaternion();
const whole = new THREE.Matrix4();
const matrix = new THREE.Matrix4();
const part = new THREE.Matrix4();
const mirror = new THREE.Matrix4().makeScale(1, -1, 1);
const one = new THREE.Vector3(1, 1, 1);
const size = new THREE.Vector3();
const offset = new THREE.Vector3();
const direction = new THREE.Vector3();
const lean = new THREE.Vector3();
const axis = new THREE.Vector3();
const turn = new THREE.Quaternion();
