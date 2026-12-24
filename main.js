// Hero scene: an astronomical clock showing Prague time, with messages riding a glass rail around it.
// Scrolling takes the clock apart into its layers. The model is built by models/source/clock.py.
const yearEl = document.getElementById('year');
if (yearEl) yearEl.textContent = new Date().getFullYear();

const canvas = document.getElementById('scene');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

function fallback(reason) {
  document.documentElement.classList.add('no-webgl');
  document.documentElement.classList.remove('clock-live');
  if (reason) console.info('[hero] Using static fallback:', reason);
}

function hasWebGL() {
  try { return !!document.createElement('canvas').getContext('webgl2'); } catch { return false; }
}

if (!canvas || !hasWebGL()) {
  fallback('WebGL not available');
} else {
  document.documentElement.classList.add('clock-live'); // gives the hero its scroll distance
  load().catch((err) => fallback(err && err.message));
}

async function load() {
  const [THREE, { GLTFLoader }, { MeshoptDecoder }, { EffectComposer }, { RenderPass }, { UnrealBloomPass }, { OutputPass }] =
    await Promise.all([
      import('three'),
      import('three/addons/loaders/GLTFLoader.js'),
      import('three/addons/libs/meshopt_decoder.module.js'),
      import('three/addons/postprocessing/EffectComposer.js'),
      import('three/addons/postprocessing/RenderPass.js'),
      import('three/addons/postprocessing/UnrealBloomPass.js'),
      import('three/addons/postprocessing/OutputPass.js'),
    ]);
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('models/clock.glb');
  init(THREE, gltf.scene, { EffectComposer, RenderPass, UnrealBloomPass, OutputPass });
}

// --- Clock maths ---------------------------------------------------------------
const TAU = Math.PI * 2;
const NOON = Math.PI / 2; // the dial has 24 hours, with noon at the top
const RAIL_R = 3.02;      // keep in step with RAIL_R in clock.py
const pragueTime = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Europe/Prague', hour: 'numeric', minute: 'numeric', second: 'numeric', hourCycle: 'h23',
});

function pragueHours(date) {
  const p = Object.fromEntries(pragueTime.formatToParts(date).map(({ type, value }) => [type, Number(value)]));
  return p.hour + p.minute / 60 + p.second / 3600;
}

// 0 = new moon, PI = full moon. Uses the mean lunar month, so it can be off by some hours.
function moonPhase(date) {
  const days = (date.getTime() - Date.UTC(2000, 0, 6, 18, 14)) / 864e5;
  return ((days / 29.530588853) % 1) * TAU;
}

// Angle that makes gear B mesh with gear A, given the direction from A's centre to B's.
// 0.56 is where a tooth's centre sits within its pitch in clock.py.
function mesh(angleA, teethA, teethB, direction) {
  return direction + Math.PI - ((0.5 + 2 * 0.56) * TAU - (direction - angleA) * teethA) / teethB;
}

const clamp01 = (x) => Math.min(1, Math.max(0, x));
const smooth = (x) => { const t = clamp01(x); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

function init(THREE, model, { EffectComposer, RenderPass, UnrealBloomPass, OutputPass }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color().setRGB(0.0078, 0.0125, 0.027); // comes out as --bg after tone mapping
  const camera = new THREE.PerspectiveCamera(28, 1, 1, 80);
  const CAM_Z = 22;

  // --- Light: metal looks like what it reflects, so build a small photo studio to reflect ---
  function studio() {
    const room = new THREE.Scene();
    room.background = new THREE.Color(0x02050d);
    const panel = (color, power, w, h, x, y, z) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
        new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(power), side: THREE.DoubleSide }));
      m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
    };
    panel(0x9cc8ff, 6, 4, 7, -10, 5, 2.5);
    panel(0xffa860, 9, 3, 6, 9, 1, 4);
    panel(0x2f7dff, 7, 14, 2, 0, 9, -3);
    panel(0x1f5fff, 4, 3, 9, -9, -3, -3);
    panel(0xfff0dc, 4, 0.5, 9, 5.5, 3, 8);
    panel(0xffe2c0, 3, 8, 1.2, 0, -8, 6);
    // Soft dome on the viewer's side. Flat brass always has some of it to reflect, whichever way it
    // turns, and the gradient makes it shade and shimmer on the way.
    const dome = new THREE.SphereGeometry(30, 48, 24);
    const shade = [], at = dome.attributes.position;
    for (let i = 0; i < at.count; i++) {
      const x = at.getX(i) / 30, y = at.getY(i) / 30, z = at.getZ(i) / 30;
      const k = 0.02 + smooth((z + 0.1) / 0.6) * (0.38 + 0.26 * y - 0.08 * x + 0.24 * Math.sin(x * 5 + y * 4 + 0.6));
      shade.push(k, k * 0.84, k * 0.64);
    }
    dome.setAttribute('color', new THREE.Float32BufferAttribute(shade, 3));
    room.add(new THREE.Mesh(dome, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })));
    const pmrem = new THREE.PMREMGenerator(renderer);
    const map = pmrem.fromScene(room, 0.03).texture;
    pmrem.dispose();
    return map;
  }
  scene.environment = studio();
  scene.environmentIntensity = 0.9;

  const key = new THREE.DirectionalLight(0xcfe2ff, 1.9);
  key.position.set(-5, 7, 10);
  key.castShadow = true;
  Object.assign(key.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 1, far: 25 });
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = 0.02;
  key.shadow.radius = 4;
  const warm = new THREE.DirectionalLight(0xffa55c, 1.6);
  warm.position.set(8, -1, 5);
  scene.add(key, key.target, warm);

  // --- Clock -------------------------------------------------------------------
  const rig = new THREE.Group(); // placed on screen by layout()
  rig.add(model);
  scene.add(rig);
  const part = Object.fromEntries(model.children.map((o) => [o.name, o]));
  const home = Object.fromEntries(model.children.map((o) => [o.name, o.position.clone()]));
  const moon = model.getObjectByName('Moon');

  // Turned-metal grain: fine rings round each part's centre, drawn in the shader so they stay sharp at any
  // size. They fade out where they would be finer than a pixel.
  function engrave(mesh) {
    const m = mesh.material = mesh.material.clone();
    const place = { value: new THREE.Vector3(mesh.position.x, mesh.position.y, mesh.scale.x) };
    m.onBeforeCompile = (shader) => {
      shader.uniforms.uPlace = place; // undoes the scale and offset that compression gave the mesh
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nuniform vec3 uPlace; varying vec2 vTurn; varying vec3 vRadial;')
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          vTurn = position.xy * uPlace.z + uPlace.xy;
          vRadial = normalize(normalMatrix * vec3(vTurn + 1e-5, 0.0));`);
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>
          varying vec2 vTurn; varying vec3 vRadial;
          float grainHash(float n) { return fract(sin(n * 12.9898) * 43758.5453) - 0.5; }
          float grain(float x) {
            float i = floor(x), f = fract(x);
            return mix(grainHash(i), grainHash(i + 1.0), f * f * (3.0 - 2.0 * f)) * (1.0 - smoothstep(0.3, 0.9, fwidth(x)));
          }`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
          float turnR = length(vTurn);
          float turned = grain(turnR * 46.0) + grain(turnR * 130.0 + 7.0) + grain(turnR * 310.0 + 3.0);
          normal = normalize(normal + vRadial * turned * 0.2);`);
    };
    m.customProgramCacheKey = () => 'turned-metal';
  }

  // envMapIntensity only counts for a material's own map, not for scene.environment.
  const reflect = (m, amount) => { m.envMap = scene.environment; m.envMapIntensity = amount; };

  model.traverse((o) => {
    if (!o.isMesh) return;
    if (['brass', 'copper', 'steel'].includes(o.material.name) && !o.parent.name.startsWith('Rail')) engrave(o);
    o.castShadow = o.receiveShadow = true;
    const m = o.material;
    if (m.name === 'glass') {
      // Plain transparency with strong reflections: far cheaper than real refraction.
      o.material = new THREE.MeshPhysicalMaterial({
        color: 0x9fd0ff, roughness: 0.04, transparent: true, opacity: 0.16, envMap: scene.environment, envMapIntensity: 0.8, depthWrite: false,
      });
      o.castShadow = o.receiveShadow = false;
      o.renderOrder = 2;
    } else if (m.name === 'enamel') reflect(m, 0.14);
    else if (m.name === 'sky') reflect(m, 0.3);
    else if (m.name === 'sun') m.emissiveIntensity = 0.7;
    else if (m.name === 'jewel') m.emissiveIntensity = 2.5;
  });

  // --- Messages: comets running round the rail -------------------------------------
  const TAIL = 26;
  const COLORS = [0x18a8ff, 0xff8420, 0x2f62ff];
  const comets = Array.from({ length: 11 }, (_, i) => ({
    angle: (i / 11) * TAU + Math.sin(i * 7.3) * 0.18, speed: 0.16 + 0.05 * Math.sin(i * 3.1), color: new THREE.Color(COLORS[i % 3]),
  }));
  const beads = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.062, 12, 8), new THREE.MeshBasicMaterial({ toneMapped: true }), comets.length * TAIL);
  beads.frustumCulled = false;
  const beadColor = new THREE.Color();
  comets.forEach((c, i) => {
    for (let k = 0; k < TAIL; k++) {
      const fade = 1 - k / TAIL;
      beads.setColorAt(i * TAIL + k, beadColor.copy(c.color).multiplyScalar(0.25 + 3.2 * fade * fade));
    }
  });
  const rail = new THREE.Group();
  rail.add(part.RailGlass, part.RailBrackets, beads);
  for (const o of rail.children) o.position.set(0, 0, 0);
  rail.position.copy(home.RailGlass);
  model.add(rail);

  // --- Gold dust ---------------------------------------------------------------------
  const DUST = 420;
  const dustPos = new Float32Array(DUST * 3);
  for (let i = 0; i < DUST; i++) {
    dustPos[i * 3] = (Math.random() - 0.5) * 34;
    dustPos[i * 3 + 1] = (Math.random() - 0.5) * 20;
    dustPos[i * 3 + 2] = -Math.random() * 18 + 3;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({
    color: 0x7fa8e0, size: 0.035, transparent: true, opacity: 0.55, depthWrite: false,
  }));
  scene.add(dust);

  // --- Exploded view: how far each layer slides along the axle ------------------------
  const SPREAD = {
    BackGear72: -2.5, BackGear56: -2.5, BackGear40: -2.5, Dial: -1.5,
    Gear48: -0.1, Gear26: -0.1, Gear20: -0.1, Gear34: -0.1, Axle: 0.6,
    Zodiac: 1.0, HandSun: 1.9, HandMoon: 2.15, HandTime: 2.4,
  };
  const RAIL_SPREAD = 3.3;
  const labels = [...document.querySelectorAll('.clock-label')].map((el) => ({ el, layer: el.dataset.layer }));
  const ANCHORS = { // points on the model that the labels hang from
    gearsBack: () => [part.BackGear56, 0, 1.15], dial: () => [part.Dial, 0, 2.7], gears: () => [part.Gear34, 0, -0.45],
    zodiac: () => [part.Zodiac, 0, 1.37], hands: () => [part.HandTime, 0, 0], rail: () => [rail, 0, -RAIL_R],
  };

  // --- Rendering ---------------------------------------------------------------------
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
  const composer = new EffectComposer(renderer, target);
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.2, 0.5, 1);
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const MAX_PIXELS = 5e6;
  let width = 1, height = 1, narrow = false;
  const track = document.querySelector('.hero-track');
  const hero = track.querySelector('.hero');
  let overflow = 0; // how much taller than the window the hero is, as on phones
  const copy = document.querySelector('.hero-content');

  function resize() {
    width = canvas.clientWidth || window.innerWidth;
    height = canvas.clientHeight || window.innerHeight;
    narrow = width < 900;
    // A tall hero scrolls to its end first, so the buttons can be reached, and only then sticks.
    overflow = Math.max(0, height - window.innerHeight);
    hero.style.top = `${-overflow}px`;
    // Fine engraving needs the screen's real resolution, so only very large canvases are held back.
    const ratio = Math.min(window.devicePixelRatio || 1, 3, Math.max(1, Math.sqrt(MAX_PIXELS / (width * height))));
    renderer.setPixelRatio(ratio);
    renderer.setSize(width, height, false);
    composer.setPixelRatio(ratio);
    composer.setSize(width, height);
    bloom.setSize(width, height); // glow is blurry anyway, so it never needs more than one pixel per CSS pixel
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  // Scroll progress through the hero: 0 at rest, 1 when fully taken apart.
  function scrollProgress() {
    const room = track.offsetHeight - height;
    return room > 10 ? clamp01((-track.getBoundingClientRect().top - overflow) / room) : 0;
  }

  function layout(open) {
    const unit = (2 * CAM_Z * Math.tan((camera.fov * Math.PI) / 360)) / height; // world size of one CSS pixel
    const phoneR = Math.min(width * 0.42, (Math.min(height, window.innerHeight) * 0.48 - 90) / 2);
    const rest = narrow
      ? { x: width * 0.5, y: 80 + phoneR, r: phoneR }
      : { x: width * 0.765, y: height * 0.52, r: Math.min(height * 0.36, width * 0.205) };
    const apart = narrow
      ? { x: width * 0.5, y: overflow + window.innerHeight * 0.5, r: width * 0.27 }
      : { x: width * 0.5, y: height * 0.52, r: Math.min(height * 0.27, width * 0.18) };
    const x = lerp(rest.x, apart.x, open), y = lerp(rest.y, apart.y, open), r = lerp(rest.r, apart.r, open);
    rig.position.set((x - width / 2) * unit, (height / 2 - y) * unit, 0);
    rig.scale.setScalar((r * unit) / 3.1);
  }

  // --- Animation ---------------------------------------------------------------------
  const pointer = { x: 0, y: 0 }, eased = { x: 0, y: 0 };
  window.addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse') return; // a finger is scrolling, not pointing
    pointer.x = (e.clientX / window.innerWidth - 0.5) * 2;
    pointer.y = (e.clientY / window.innerHeight - 0.5) * 2;
  }, { passive: true });

  const dir = (a, b) => Math.atan2(home[b].y - home[a].y, home[b].x - home[a].x);
  const matrix = new THREE.Matrix4(), v = new THREE.Vector3();
  let time = 0, open = 0, moving = false;

  function update(dt, settled) {
    time += dt;
    const goal = scrollProgress();
    open = settled ? goal : lerp(open, goal, 1 - Math.exp(-dt * 7));
    moving = Math.abs(open - goal) > 0.001;
    const spread = smooth((open - 0.08) / 0.62);

    // Hands sweep into place on load, then keep Prague time.
    const now = new Date();
    const intro = settled ? 1 : 1 - Math.pow(1 - clamp01(time / 2.6), 4);
    const hour = NOON - ((pragueHours(now) - 12) / 24) * TAU + (1 - intro) * 5;
    const phase = moonPhase(now);
    part.HandTime.rotation.z = hour;
    part.HandSun.rotation.z = hour + 0.42 + (1 - intro) * 2;
    part.HandMoon.rotation.z = hour + 0.42 + phase - (1 - intro) * 3;
    moon.rotation.set(0, 0, 0);
    moon.rotateZ(-part.HandMoon.rotation.z);
    moon.rotateY(Math.PI / 2 - phase);

    // Gear train
    const a = time * 0.16 + (1 - intro) * 4;
    const b = mesh(a, 48, 26, dir('Gear48', 'Gear26'));
    part.Gear48.rotation.z = a;
    part.Gear26.rotation.z = b;
    part.Gear20.rotation.z = mesh(b, 26, 20, dir('Gear26', 'Gear20'));
    part.Gear34.rotation.z = mesh(a, 48, 34, dir('Gear48', 'Gear34'));
    part.BackGear72.rotation.z = time * 0.05;
    part.BackGear56.rotation.z = -time * 0.064;
    part.BackGear40.rotation.z = time * 0.09;

    // The zodiac ring rides off-centre around the axle, as on the real clock.
    const z = 0.5 - time * 0.03;
    part.Zodiac.rotation.z = z;
    part.Zodiac.position.set(0.5 * Math.cos(z + 0.4), 0.5 * Math.sin(z + 0.4), 0);

    for (const name in SPREAD) part[name].position.z = home[name].z + SPREAD[name] * spread;
    rail.position.z = home.RailGlass.z + RAIL_SPREAD * spread;

    comets.forEach((c, i) => {
      const head = c.angle - time * c.speed;
      for (let k = 0; k < TAIL; k++) {
        const t = head + k * 0.0125, s = Math.pow(1 - k / TAIL, 0.7);
        matrix.makeScale(s, s, s).setPosition(RAIL_R * Math.cos(t), RAIL_R * Math.sin(t), 0);
        beads.setMatrixAt(i * TAIL + k, matrix);
      }
    });
    beads.instanceMatrix.needsUpdate = true;

    const ease = 1 - Math.exp(-dt * 3);
    eased.x += (pointer.x - eased.x) * ease;
    eased.y += (pointer.y - eased.y) * ease;
    const sway = 1 - spread * 0.7;
    model.rotation.set(
      0.06 + spread * 0.24 + (eased.y * 0.08 + Math.sin(time * 0.35) * 0.02) * sway,
      lerp(-0.42, -1.02, spread) + (eased.x * 0.14 + Math.sin(time * 0.27) * 0.05) * sway, 0);
    dust.rotation.y = time * 0.006 + eased.x * 0.02;

    layout(spread);
    camera.position.set(0, 0, CAM_Z);
    track.style.setProperty('--shade', 1 - spread);
    copy.style.opacity = 1 - smooth(open / 0.22);
    copy.classList.toggle('is-away', open > 0.2);
    placeLabels(smooth((open - 0.6) / 0.2));
  }

  function placeLabels(alpha) {
    if (alpha) scene.updateMatrixWorld();
    for (const { el, layer } of labels) {
      el.style.opacity = alpha;
      if (!alpha) continue;
      const [obj, x, y] = ANCHORS[layer]();
      // Offset from the part's centre, ignoring the part's own spin.
      v.copy(obj.position).add({ x, y, z: 0 });
      model.localToWorld(v).project(camera);
      el.style.transform = `translate(${((v.x + 1) / 2) * width}px, ${((1 - v.y) / 2) * height}px)`;
    }
  }

  // --- Loop ----------------------------------------------------------------------------
  let running = false, rafId = 0, last = 0, heroVisible = true;
  let warmup = 0, slow = 0, level = 0, ticks = 0;

  // Drops effects when a device can't keep up, but never sharpness. Battery savers cap pages at
  // 30 frames a second (33 ms), which is fine, so only slower than that counts.
  function watchSpeed(ms) {
    if (warmup < 60) { warmup++; return; } // shaders are still compiling
    slow = ms > 42 ? slow + 1 : Math.max(0, slow - 1);
    if (slow < 40 || level > 1) return;
    slow = 0; warmup = 0; level++;
    if (level === 1) key.castShadow = false;
    else bloom.enabled = false;
  }

  function frame(now) {
    rafId = requestAnimationFrame(frame);
    const ms = now - last;
    last = now;
    watchSpeed(ms);
    update(Math.min(ms / 1000, 0.05), false);
    // Shadows move slowly, so refresh them every third frame, or every frame while the clock is moving a lot.
    renderer.shadowMap.needsUpdate = ticks++ % 3 === 0 || time < 3 || moving;
    composer.render();
  }

  function renderStatic() { update(0, true); renderer.shadowMap.needsUpdate = true; composer.render(); }

  function start() {
    if (running || reducedMotion.matches || document.hidden || !heroVisible) return;
    running = true; warmup = 0; last = performance.now(); rafId = requestAnimationFrame(frame);
  }
  function stop() { running = false; cancelAnimationFrame(rafId); }

  document.addEventListener('visibilitychange', () => (document.hidden ? stop() : start()));
  reducedMotion.addEventListener?.('change', () => { if (reducedMotion.matches) { stop(); renderStatic(); } else start(); });
  new IntersectionObserver(([entry]) => {
    heroVisible = entry.isIntersecting;
    heroVisible ? start() : stop();
  }).observe(canvas);
  window.addEventListener('resize', () => { resize(); if (!running) renderStatic(); });
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); stop(); fallback('WebGL context lost'); });

  resize();
  if (reducedMotion.matches) renderStatic();
  canvas.classList.add('is-ready');
  start();
}
