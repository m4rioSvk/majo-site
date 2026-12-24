# Little dragon

A small cream-coloured dragon for Three.js, sculpted in Python to match a picture. The whole body is there: legs and claws, wings, back spikes and a curled tail. It has bones for the neck, head, ears, wings and tail, eyes that turn, and eyelids that close.

![Little dragon](preview.jpg)

| File | Use it for |
| --- | --- |
| `models/dragon.glb` | Websites. Small: WebP textures and Meshopt geometry. |
| `models/dragon-uncompressed.glb` | Blender and any tool that cannot read Meshopt. |
| `index.html` | Viewer: a forest scene where the dragon looks at the pointer, blinks, and flutters its wings when tapped. |
| `source/` | The scripts that build the model. |

## Use it in Three.js

```js
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const { scene: dragon } = await loader.loadAsync('models/dragon.glb');
scene.add(dragon);

const part = (name) => dragon.getObjectByName(name);
part('Head').rotation.y = 0.3;                  // turn the head (also Neck, Ear_L, Ear_R)
part('Wing_L').rotation.z = 0.3;                // raise a wing; use -0.3 for Wing_R. Hand_L and Hand_R fold the wing at the wrist
part('Tail_6').rotation.y += 0.1;               // bend the tail, Tail_1 (base) to Tail_10 (tip)
part('Eye_L').rotation.y = 0.2;                 // move an eye, best kept within 0.35
part('Lid_L').rotation.x = 0;                   // closed; -2.0 is open
```

The scene needs an environment map (`scene.environment`). `index.html` builds one without image files.

- The head is about 2 units wide. The dragon sits facing +Z with its feet at y = -3.95.
- The legs have no bones, so it can't stand up or walk.
- About 360,000 triangles, 3 materials, one 4096 px texture set shared by both halves.

## Run the viewer

```sh
npx serve .
```

## Rebuild the model

Needs Python 3.13 and Node. Takes about three minutes.

```sh
cd source
pip install -r requirements.txt
npm install
python build.py --out build
node optimize.mjs build/dragon_raw.glb ../models
```

`shape.py` holds the form, `skin.py` the scales and paint. `python build.py --draft` skips the textures for a quick look. The tail is modelled straight and curls through its bones (`CURL` in `build.py`).
