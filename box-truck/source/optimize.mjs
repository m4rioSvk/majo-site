// Adds the baked ambient occlusion to every material and writes two files:
//   truck.glb               small, WebP textures and Meshopt geometry, for the web
//   truck-uncompressed.glb  plain glTF, opens in Blender and every other tool
// Usage: node optimize.mjs <truck_raw.glb> <ao.png> <output folder>
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { dedup, prune, weld, meshopt, textureCompress } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder } from 'meshoptimizer';
import sharp from 'sharp';
import path from 'node:path';

const [raw, ao, out] = process.argv.slice(2);
await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(raw);
const root = doc.getRoot();

const grey = await sharp(ao).median(3).removeAlpha().jpeg({ quality: 88 }).toBuffer();
const tex = doc.createTexture('ambient_occlusion').setImage(new Uint8Array(grey)).setMimeType('image/jpeg');
for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) {
  const m = prim.getMaterial();
  if (!prim.getAttribute('TEXCOORD_1')) continue;
  m.setOcclusionTexture(tex);
  m.getOcclusionTextureInfo().setTexCoord(1);
}
for (const m of root.listMaterials()) if (m.getName() !== 'glass') m.setAlphaMode('OPAQUE');

await doc.transform(dedup(), weld(), prune());
await io.write(path.join(out, 'truck-uncompressed.glb'), doc);
await doc.transform(
  textureCompress({ encoder: sharp, targetFormat: 'webp', quality: 86 }),
  meshopt({ encoder: MeshoptEncoder, level: 'medium' }),
);
await io.write(path.join(out, 'truck.glb'), doc);

let tris = 0;
const seen = root.listNodes().filter((n) => n.getMesh());
for (const n of seen) for (const p of n.getMesh().listPrimitives()) tris += p.getIndices().getCount() / 3;
console.log({ tris, materials: root.listMaterials().length, nodes: root.listNodes().map((n) => n.getName()) });
