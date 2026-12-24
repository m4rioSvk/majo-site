# Box truck

A low-poly 1990s-style box truck for Three.js, modelled from scratch in Python with Blender.

![Box truck](preview.jpg)

| File | Use it for |
| --- | --- |
| `models/truck.glb` | Websites. Small: WebP textures and Meshopt geometry. |
| `models/truck-uncompressed.glb` | Blender and any tool that cannot read Meshopt. |
| `index.html` | Viewer with lighting, cab colours and rolling wheels. |
| `source/` | The scripts that build the model. |

## Use it in Three.js

```js
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const { scene: truck } = await loader.loadAsync('models/truck.glb');
scene.add(truck);

// Roll the wheels
for (const n of ['Wheel_FL', 'Wheel_FR', 'Wheel_RL', 'Wheel_RR'])
  truck.getObjectByName(n).rotation.x += distance / 0.403;

// Repaint the cab
truck.traverse((o) => { if (o.material?.name === 'paint') o.material.color.set('#1d4f91'); });
```

The scene needs an environment map (`scene.environment`), or the metal and glass look black.
`index.html` shows a small studio setup that needs no image files.

- Units are metres. The truck stands on y = 0 and faces +Z.
- About 57,000 triangles as drawn, 21 materials.
- To steer, set `rotation.order = 'YXZ'` on `Wheel_FL` and `Wheel_FR`, then change `rotation.y`.
- Materials you may want to change: `paint` (cab), `box_panel` (cargo box), `trim`, `glass`, `orange`, `red`.

## Run the viewer

```sh
npx serve .
```

## Rebuild the model

Needs Python 3.13 and Node.

```sh
cd source
pip install bpy pillow numpy
npm install
python truck.py --out build
node optimize.mjs build/truck_raw.glb build/textures/ao.png ../models
```

## Credit

The look was guided by [LCT 3000 '95](https://sketchfab.com/3d-models/lct-3000-95-low-poly-model-663a0953c038434a918cb85725c88ffa)
by Daniel Zhabotinsky (CC BY 4.0). No geometry or textures from that model are used here.
