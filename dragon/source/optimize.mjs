// Writes two files from the raw build:
//   dragon.glb               small, WebP textures and Meshopt geometry, for the web
//   dragon-uncompressed.glb  plain glTF with PNG/JPEG textures, opens in Blender and other tools
// Usage: node optimize.mjs <dragon_raw.glb> <output folder>
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTTextureWebP } from '@gltf-transform/extensions';
import { weld, prune, reorder, meshopt } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder } from 'meshoptimizer';
import sharp from 'sharp';
import path from 'node:path';

const [raw, out] = process.argv.slice(2);
await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(raw);
await doc.transform(weld(), prune({ keepLeaves: true }));
const textures = doc.getRoot().listTextures();
const source = new Map(textures.map((t) => [t, t.getImage()]));
const each = (f) => Promise.all(textures.map(async (t) => {
  const [type, buf] = await f(sharp(source.get(t)), t.getName());
  t.setImage(new Uint8Array(buf)).setMimeType(type);
}));

await each(async (s, name) => ['image/jpeg', await s.jpeg({ quality: name === 'normal' ? 93 : 91, chromaSubsampling: '4:4:4' }).toBuffer()]);
await io.write(path.join(out, 'dragon-uncompressed.glb'), doc);

doc.createExtension(EXTTextureWebP).setRequired(true);
await each(async (s, name) => ['image/webp', await s.webp({ quality: { color: 84, normal: 86, orm: 78 }[name] ?? 90, smartSubsample: true }).toBuffer()]);
await doc.transform(reorder({ encoder: MeshoptEncoder }), meshopt({ encoder: MeshoptEncoder, level: 'medium', quantizeNormal: 10, quantizePosition: 16, quantizeTexcoord: 14 }));
await io.write(path.join(out, 'dragon.glb'), doc);

let tris = 0;
for (const n of doc.getRoot().listNodes()) if (n.getMesh()) for (const p of n.getMesh().listPrimitives()) tris += p.getIndices().getCount() / 3;
console.log({ tris, textures: textures.map((t) => [t.getName(), t.getSize(), t.getImage().length]) });
