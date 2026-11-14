// Hero scene: Azure integration services as glowing nodes with messages flowing between them.
const yearEl = document.getElementById('year');
if (yearEl) yearEl.textContent = new Date().getFullYear();

const canvas = document.getElementById('scene');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

function fallback(reason) {
  document.documentElement.classList.add('no-webgl');
  if (reason) console.info('[hero] Using static fallback:', reason);
}

function hasWebGL() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl')));
  } catch { return false; }
}

if (!canvas || !hasWebGL()) {
  fallback('WebGL not available');
} else {
  import('three').then(init).catch((err) => fallback(err && err.message));
}

function init(THREE) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'low-power' });
  } catch (e) { fallback(e.message); return; }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setClearColor(0x060b16, 1);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x060b16, 0.035);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(0, 0, 16);

  const root = new THREE.Group();
  scene.add(root);

  // --- Textures -----------------------------------------------------------
  function glowTexture() {
    const s = 128, c = document.createElement('canvas');
    c.width = c.height = s;
    const g = c.getContext('2d');
    const grd = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    grd.addColorStop(0, 'rgba(255,255,255,1)');
    grd.addColorStop(0.2, 'rgba(160,215,255,0.85)');
    grd.addColorStop(0.5, 'rgba(0,120,212,0.25)');
    grd.addColorStop(1, 'rgba(0,120,212,0)');
    g.fillStyle = grd; g.fillRect(0, 0, s, s);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }

  function labelTexture(text) {
    const c = document.createElement('canvas');
    const g = c.getContext('2d');
    const font = '600 44px Inter, system-ui, Segoe UI, sans-serif';
    g.font = font;
    const w = Math.ceil(g.measureText(text).width) + 56, h = 76;
    c.width = w; c.height = h;
    g.font = font;
    g.fillStyle = 'rgba(11,19,36,0.78)';
    g.strokeStyle = 'rgba(58,160,255,0.65)';
    g.lineWidth = 3;
    const r = 36;
    g.beginPath();
    g.moveTo(r, 2); g.lineTo(w - r, 2); g.arc(w - r, h / 2, h / 2 - 2, -Math.PI / 2, Math.PI / 2);
    g.lineTo(r, h - 2); g.arc(r, h / 2, h / 2 - 2, Math.PI / 2, -Math.PI / 2); g.closePath();
    g.fill(); g.stroke();
    g.fillStyle = '#e6edf7'; g.textBaseline = 'middle'; g.textAlign = 'center';
    g.fillText(text, w / 2, h / 2 + 2);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return { tex: t, aspect: w / h };
  }

  const glow = glowTexture();

  // --- Nodes --------------------------------------------------------------
  const NODES = [
    { name: 'Functions',    pos: [ 2.0,  2.6,  0.5], color: 0xffb900 },
    { name: 'Service Bus',  pos: [ 5.6,  0.6, -0.8], color: 0x3aa0ff },
    { name: 'Logic Apps',   pos: [ 2.6, -2.4,  1.0], color: 0x50e6ff },
    { name: 'Blob Storage', pos: [ 7.4, -2.8,  0.2], color: 0x7fba00 },
    { name: 'Key Vault',    pos: [ 8.4,  3.2, -1.5], color: 0xc084fc },
    { name: 'Managed Identity', pos: [ 1.4, -0.1, -2.2], color: 0x00b7c3 },
  ];
  const EDGES = [[0,1],[1,2],[1,3],[2,3],[0,4],[1,4],[5,4],[5,0],[5,2],[0,2]];

  const nodeObjs = NODES.map((n, i) => {
    const group = new THREE.Group();
    group.position.set(...n.pos);
    const color = new THREE.Color(n.color);

    const core = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.32, 1),
      new THREE.MeshBasicMaterial({ color, wireframe: false })
    );
    const shell = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.55, 1),
      new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.35 })
    );
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glow, color, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    halo.scale.setScalar(2.6);

    const { tex, aspect } = labelTexture(n.name);
    const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
    const lh = 0.42;
    label.scale.set(lh * aspect, lh, 1);
    label.position.set(0, -0.95, 0);

    group.add(halo, core, shell, label);
    root.add(group);
    return { group, core, shell, halo, phase: i * 1.3, base: new THREE.Vector3(...n.pos) };
  });

  // --- Edges (slightly curved) ---------------------------------------------
  const curves = EDGES.map(([a, b]) => {
    const pa = nodeObjs[a].base, pb = nodeObjs[b].base;
    const mid = pa.clone().add(pb).multiplyScalar(0.5);
    mid.z += 0.8; mid.y += 0.3;
    const curve = new THREE.QuadraticBezierCurve3(pa.clone(), mid, pb.clone());
    const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(40));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({
      color: 0x3aa0ff, transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    root.add(line);
    return curve;
  });

  // --- Messages flowing along edges ----------------------------------------
  const PER_EDGE = 3;
  const msgCount = curves.length * PER_EDGE;
  const msgs = [];
  const msgPositions = new Float32Array(msgCount * 3);
  for (let e = 0; e < curves.length; e++) {
    for (let k = 0; k < PER_EDGE; k++) {
      msgs.push({ curve: curves[e], t: Math.random(), speed: 0.08 + Math.random() * 0.1, dir: Math.random() < 0.5 ? 1 : -1 });
    }
  }
  const msgGeo = new THREE.BufferGeometry();
  msgGeo.setAttribute('position', new THREE.BufferAttribute(msgPositions, 3));
  const msgPoints = new THREE.Points(msgGeo, new THREE.PointsMaterial({
    map: glow, color: 0xbfe6ff, size: 0.38, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  }));
  root.add(msgPoints);

  // --- Background dust -------------------------------------------------------
  const DUST = 600;
  const dustPos = new Float32Array(DUST * 3);
  for (let i = 0; i < DUST; i++) {
    dustPos[i * 3] = (Math.random() - 0.5) * 50;
    dustPos[i * 3 + 1] = (Math.random() - 0.5) * 30;
    dustPos[i * 3 + 2] = -Math.random() * 25 - 2;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ color: 0x3a6aa8, size: 0.06, transparent: true, opacity: 0.7 }));
  scene.add(dust);

  // --- Layout ----------------------------------------------------------------
  function resize() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    // On narrow screens centre the graph behind the text; on wide ones push it right.
    const narrow = w < 760;
    root.position.set(narrow ? -3.3 : 1.6, narrow ? 1.5 : 0, 0);
    root.scale.setScalar(narrow ? 0.75 : 0.95);
  }
  window.addEventListener('resize', resize);
  resize();

  // --- Mouse parallax -------------------------------------------------------
  const target = { x: 0, y: 0 }, cur = { x: 0, y: 0 };
  window.addEventListener('pointermove', (e) => {
    target.x = (e.clientX / window.innerWidth - 0.5) * 2;
    target.y = (e.clientY / window.innerHeight - 0.5) * 2;
  }, { passive: true });

  // --- Loop ----------------------------------------------------------------
  const clock = new THREE.Clock();
  let running = false, rafId = 0, heroVisible = true;
  const tmp = new THREE.Vector3();

  function update(dt, time) {
    for (let i = 0; i < msgs.length; i++) {
      const m = msgs[i];
      m.t += m.speed * dt * m.dir;
      if (m.t > 1) m.t -= 1; else if (m.t < 0) m.t += 1;
      m.curve.getPoint(m.t, tmp);
      msgPositions[i * 3] = tmp.x; msgPositions[i * 3 + 1] = tmp.y; msgPositions[i * 3 + 2] = tmp.z;
    }
    msgGeo.attributes.position.needsUpdate = true;

    for (const n of nodeObjs) {
      const pulse = 1 + Math.sin(time * 1.6 + n.phase) * 0.06;
      n.halo.scale.setScalar(2.6 * pulse);
      n.shell.rotation.y = time * 0.25 + n.phase;
      n.shell.rotation.x = time * 0.15;
      n.group.position.y = n.base.y + Math.sin(time * 0.6 + n.phase) * 0.08;
    }

    cur.x += (target.x - cur.x) * 0.05;
    cur.y += (target.y - cur.y) * 0.05;
    camera.position.x = cur.x * 0.9;
    camera.position.y = -cur.y * 0.6;
    camera.lookAt(0, 0, 0);
    dust.rotation.y = time * 0.01;
  }

  function frame() {
    rafId = requestAnimationFrame(frame);
    const dt = Math.min(clock.getDelta(), 0.05);
    update(dt, clock.elapsedTime);
    renderer.render(scene, camera);
  }

  function renderStatic() { update(0, 0); renderer.render(scene, camera); }

  function start() {
    if (running || reducedMotion.matches || document.hidden || !heroVisible) return;
    running = true; clock.getDelta(); frame();
  }
  function stop() { running = false; cancelAnimationFrame(rafId); }

  document.addEventListener('visibilitychange', () => (document.hidden ? stop() : start()));
  reducedMotion.addEventListener?.('change', () => { if (reducedMotion.matches) { stop(); renderStatic(); } else start(); });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      heroVisible = entry.isIntersecting;
      heroVisible ? start() : stop();
    }).observe(canvas);
  }
  window.addEventListener('resize', () => { if (!running) renderStatic(); });

  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); stop(); fallback('WebGL context lost'); });

  renderStatic();
  start();
}
