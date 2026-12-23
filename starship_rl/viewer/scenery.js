// The landing site: sky, ground, sea, pads and towers. Nothing here changes during a flight.
// World axes match the simulator: x east, y north, z up, in metres.
import * as THREE from './vendor/three.min.js';

export const PAD_SPACING = 64;
const SUN = new THREE.Vector3(-0.62, -0.62, 0.42).normalize();
const SHORE = 700; // m east of the middle
const LAND = 14000; // m across, in fine detail
const EDGE = 42000; // m from the middle to where the ground stops, far beyond what anyone can see
const HAZE = [0.835, 0.83, 0.82]; // sRGB colour of the air where the ground meets the sky

export function buildScenery(scene, renderer) {
  const dome = sky();
  scene.add(dome);
  scene.fog = new THREE.Fog(new THREE.Color().setRGB(...HAZE, THREE.SRGBColorSpace), 1400, 5000);
  scene.environment = reflections(renderer);
  scene.environmentIntensity = 0.75;

  scene.add(new THREE.HemisphereLight(0xbfd6f2, 0xb59a78, 0.9));
  const sun = new THREE.DirectionalLight(0xffdfb8, 3.1);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.6;
  scene.add(sun, sun.target);

  scene.add(ground(), sea());
  scene.add(launchSite());

  return {
    /** From high up you see further. `height` is how high the camera is, in metres. */
    clearAir(height) {
      const above = THREE.MathUtils.clamp(height - 400, 0, 4500); // it changes nothing near the ground
      scene.fog.near = 1400 + 2 * above;
      scene.fog.far = 5000 + 7 * above;
      dome.material.uniforms.lift.value = above / 40000;
    },

    /** Aim the shadow-casting light at a square of this half-width around a point. */
    lightUp(center, halfWidth) {
      const reach = halfWidth + 60;
      sun.target.position.copy(center);
      sun.position.copy(center).addScaledVector(SUN, 1400);
      Object.assign(sun.shadow.camera, {
        left: -reach, right: reach, top: reach, bottom: -reach, near: 200, far: 2600,
      });
      sun.shadow.camera.updateProjectionMatrix();
    },
  };
}

function sky() {
  const material = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    // From high up the horizon is lower, by `lift`.
    uniforms: { sun: { value: SUN }, haze: { value: HAZE }, lift: { value: 0 } },
    vertexShader: /* glsl */ `
      varying vec3 direction;
      void main() {
        direction = normalize(position);
        gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0); // always around the eye
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 sun;
      uniform vec3 haze;
      uniform float lift;
      varying vec3 direction;
      void main() {
        vec3 d = normalize(direction);
        float up = max(d.z + lift, 0.0);
        vec3 high = vec3(0.07, 0.19, 0.42);
        vec3 middle = vec3(0.30, 0.50, 0.74);
        vec3 low = vec3(0.80, 0.78, 0.76);
        vec3 color = mix(low, middle, smoothstep(0.0, 0.22, up));
        color = mix(color, high, smoothstep(0.18, 0.85, up));
        float near = max(dot(d, sun), 0.0);
        color += vec3(1.0, 0.66, 0.36) * (0.35 * pow(near, 6.0) + 0.9 * pow(near, 700.0));
        gl_FragColor = vec4(color, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        // Three.js mixes fog into the ground at this same point, so the two meet without a line.
        gl_FragColor.rgb = mix(haze, gl_FragColor.rgb, smoothstep(0.0, 0.09, d.z + lift));
      }`,
  });
  const dome = new THREE.Mesh(new THREE.SphereGeometry(9000, 48, 24).rotateX(Math.PI / 2), material);
  dome.renderOrder = -1;
  dome.frustumCulled = false;
  return dome;
}

/** What the steel reflects: a sky above and sand below. */
function reflections(renderer) {
  const room = new THREE.Scene();
  room.add(sky());
  const sand = new THREE.Mesh(
    new THREE.CircleGeometry(8000, 32),
    new THREE.MeshBasicMaterial({ color: 0x8d765b }),
  );
  sand.position.z = -20;
  room.add(sand);
  const generator = new THREE.PMREMGenerator(renderer);
  const map = generator.fromScene(room, 0.02, 1, 20000).texture;
  generator.dispose();
  return map;
}

function ground() {
  const geometry = new THREE.PlaneGeometry(LAND, LAND, 280, 280);
  const place = geometry.attributes.position;
  const { uv } = geometry.attributes;
  // Pull the outer parts of the grid outwards, so that it stays fine in the middle.
  const stretch = (at) => at * (1 + (2 * EDGE / LAND - 1) * (2 * at / LAND) ** 4);
  const colors = new Float32Array(place.count * 3);
  const dry = new THREE.Color(0xd6c3a0);
  const damp = new THREE.Color(0x9c8d72);
  const green = new THREE.Color(0x86905f);
  const color = new THREE.Color();
  for (let i = 0; i < place.count; i++) {
    const y = stretch(place.getY(i));
    const shore = SHORE + 90 * Math.sin(y / 420) + 50 * Math.sin(y / 170 + 1);
    // Bend the grid along the shore, or the waterline would look like a saw.
    const near = 1 - THREE.MathUtils.smoothstep(Math.abs(place.getX(i) - SHORE), 100, 600);
    const x = stretch(place.getX(i)) + near * (shore - SHORE);
    uv.setXY(i, x / 90, y / 90); // the sand repeats every 90 m
    const wet = THREE.MathUtils.smoothstep(x, shore - 60, shore + 60);
    place.setXYZ(i, x, y, -14 * wet);
    const patch = 0.5 + 0.5 * Math.sin(x / 310 + 2 * Math.sin(y / 270)) * Math.cos(y / 350);
    const far = THREE.MathUtils.smoothstep(Math.hypot(x, y), 700, 1700);
    color.copy(dry).lerp(green, 0.75 * patch * far).lerp(damp, Math.max(wet, 0.25 * patch));
    colors.set([color.r, color.g, color.b], i * 3);
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  const sand = new THREE.MeshStandardMaterial({
    vertexColors: true, map: sandTexture(), roughness: 1, envMapIntensity: 0.4,
  });
  // From high up the tiles would show as a pattern, so fade them to their average.
  sand.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', /* glsl */ `
      vec2 perPixel = fwidth(vMapUv);
      float closeUp = 1.0 - smoothstep(0.015, 0.05, max(perPixel.x, perPixel.y));
      diffuseColor.rgb *= mix(textureLod(map, vMapUv, 12.0).rgb, texture2D(map, vMapUv).rgb, closeUp);
    `);
  };
  const mesh = new THREE.Mesh(geometry, sand);
  mesh.receiveShadow = true;
  return mesh;
}

/** Soft blotches and grains, drawn once. */
function sandTexture() {
  const size = 512;
  const canvas = Object.assign(document.createElement('canvas'), { width: size, height: size });
  const pen = canvas.getContext('2d');
  const random = seededRandom(7);
  pen.fillStyle = '#ededed';
  pen.fillRect(0, 0, size, size);
  for (let i = 0; i < 260; i++) {
    const r = 12 + 60 * random();
    const [x, y] = [size * random(), size * random()];
    const shade = random() < 0.5 ? '0,0,0' : '255,255,255';
    // Repeat across the edges so the tiles join without a seam.
    for (const dx of [-size, 0, size]) {
      for (const dy of [-size, 0, size]) {
        const blob = pen.createRadialGradient(x + dx, y + dy, 0, x + dx, y + dy, r);
        blob.addColorStop(0, `rgba(${shade},0.032)`);
        blob.addColorStop(1, `rgba(${shade},0)`);
        pen.fillStyle = blob;
        pen.fillRect(x + dx - r, y + dy - r, 2 * r, 2 * r);
      }
    }
  }
  for (let i = 0; i < 9000; i++) {
    pen.fillStyle = `rgba(60,45,30,${0.12 * random()})`;
    pen.fillRect(size * random(), size * random(), 1.5, 1.5);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function sea() {
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(EDGE, 2 * EDGE),
    new THREE.MeshStandardMaterial({ color: 0x2f5a6b, roughness: 0.28, metalness: 0.1 }),
  );
  mesh.position.set(SHORE - 60 + EDGE / 2, 0, -4);
  return mesh;
}

/** Two launch towers, their pads, a tank farm and some sheds, north-west of the landing pads. */
function launchSite() {
  const site = new THREE.Group();
  const steel = new THREE.MeshStandardMaterial({ color: 0x6d7278, roughness: 0.6, metalness: 0.5 });
  const white = new THREE.MeshStandardMaterial({ color: 0xdedad2, roughness: 0.7 });
  const concrete = new THREE.MeshStandardMaterial({ color: 0xaaa49a, roughness: 0.95 });

  const bars = [];
  const bar = (from, to, width) => {
    const start = new THREE.Vector3(...from);
    const end = new THREE.Vector3(...to);
    const length = start.distanceTo(end);
    const middle = start.clone().add(end).multiplyScalar(0.5);
    const turn = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 0, 1), end.clone().sub(start).normalize(),
    );
    bars.push(new THREE.Matrix4().compose(middle, turn, new THREE.Vector3(width, width, length)));
  };
  for (const [cx, cy] of [[-420, 720], [-120, 800]]) {
    const w = 6;
    const corners = [[-w, -w], [w, -w], [w, w], [-w, w]];
    for (let k = 0; k < 4; k++) {
      const [ax, ay] = corners[k];
      const [bx, by] = corners[(k + 1) % 4];
      bar([cx + ax, cy + ay, 0], [cx + ax, cy + ay, 146], 1.5);
      for (let z = 0; z < 144; z += 12) {
        bar([cx + ax, cy + ay, z + 12], [cx + bx, cy + by, z + 12], 0.8);
        bar([cx + ax, cy + ay, z], [cx + bx, cy + by, z + 12], 0.6);
      }
    }
    for (const side of [-7, 7]) { // the arms that catch a ship
      bar([cx + side, cy - w, 92], [cx + side * 1.1, cy - 36, 92], 2.4);
      bar([cx + side, cy - w, 99], [cx + side * 1.1, cy - 34, 93], 0.9);
    }
    const mount = new THREE.Mesh(new THREE.CylinderGeometry(9, 11, 18, 6, 1, true).rotateX(Math.PI / 2), steel);
    mount.position.set(cx, cy - 26, 9);
    const apron = new THREE.Mesh(new THREE.CircleGeometry(60, 48), concrete);
    apron.position.set(cx, cy - 20, 0.15);
    apron.receiveShadow = true;
    site.add(mount, apron);
  }
  const lattice = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), steel, bars.length);
  bars.forEach((matrix, i) => lattice.setMatrixAt(i, matrix));
  site.add(lattice);

  const tank = new THREE.CylinderGeometry(6, 6, 34, 20).rotateX(Math.PI / 2);
  for (let i = 0; i < 9; i++) {
    const mesh = new THREE.Mesh(tank, white);
    mesh.position.set(-330 + 17 * (i % 5), 800 + 18 * Math.floor(i / 5), 17);
    site.add(mesh);
  }
  for (const [x, y, w, d, h] of [[-640, 640, 120, 50, 26], [-700, 780, 60, 90, 80], [-560, 860, 70, 40, 18]]) {
    const shed = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), white);
    shed.position.set(x, y, h / 2);
    site.add(shed);
  }
  return site;
}

/** Where each rocket's pad is: squares growing outwards from the middle, so any count looks tidy. */
export function padPositions(count) {
  const half = Math.ceil(Math.sqrt(count) / 2);
  const cells = [];
  for (let i = -half; i < half; i++) {
    for (let j = -half; j < half; j++) {
      const [x, y] = [i + 0.5, j + 0.5];
      cells.push({ x, y, ring: Math.max(Math.abs(x), Math.abs(y)), angle: Math.atan2(y, x) });
    }
  }
  cells.sort((a, b) => a.ring - b.ring || a.angle - b.angle);
  return cells.slice(0, count).map((c) => new THREE.Vector3(c.x * PAD_SPACING, c.y * PAD_SPACING, 0));
}

/** Half the width of the square that holds this many pads. */
export function fieldHalfWidth(count) {
  return Math.ceil(Math.sqrt(count) / 2) * PAD_SPACING;
}

export function seededRandom(seed) {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}
