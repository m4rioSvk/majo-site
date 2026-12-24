"""Small procedural textures for the truck: tyre, headlight, indicator, number plate."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BOLD = '/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf'
if not os.path.exists(BOLD):
    BOLD = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'


def normal_map(height, strength, path):
    h = np.asarray(height, dtype=np.float32) / 255
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * strength
    n = np.dstack([-dx, -dy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray(((n * .5 + .5) * 255).astype(np.uint8)).save(path)


def make(out):
    os.makedirs(out, exist_ok=True)
    p = lambda n: os.path.join(out, n)

    # Tread: one repeat of a road pattern. u runs around the tyre, v across it.
    im = Image.new('L', (256, 512), 255)
    d = ImageDraw.Draw(im)
    for y in (120, 210, 302, 392):
        d.rectangle([0, y - 9, 256, y + 9], fill=0)
    for ox in (-256, 0, 256):
        for x0 in (0, 128):
            x = x0 + ox
            d.line([(x + 20, 0), (x + 60, 112)], fill=0, width=15)
            d.line([(x + 60, 400), (x + 20, 512)], fill=0, width=15)
            d.line([(x + 84, 219), (x + 50, 256), (x + 84, 293)], fill=20, width=9)
            d.line([(x + 100, 128), (x + 76, 202)], fill=40, width=7)
            d.line([(x + 76, 310), (x + 100, 384)], fill=40, width=7)
    im = im.filter(ImageFilter.GaussianBlur(1.6))
    normal_map(im, 5, p('tread_normal.png'))
    a = np.asarray(im, dtype=np.float32) / 255
    c = (26 + 34 * a)[..., None] * np.array([1, .99, .97])
    Image.fromarray(c.astype(np.uint8)).save(p('tread_color.png'))

    # Sidewall lettering and ribs, repeated twice around the tyre.
    im = Image.new('L', (2048, 256), 110)
    d = ImageDraw.Draw(im)
    for y in (14, 24, 222, 236):
        d.line([(0, y), (2048, y)], fill=190, width=4)
    for x in range(0, 2048, 16):
        d.line([(x, 30), (x, 52)], fill=170, width=5)
    f, g = ImageFont.truetype(BOLD, 104), ImageFont.truetype(BOLD, 58)
    d.text((180, 78), 'ROADHAUL', font=f, fill=235)
    d.text((1150, 104), '7.00 R16 LT   116/114N', font=g, fill=220)
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    normal_map(im, 3.2, p('sidewall_normal.png'))

    # Headlight: fluted lens over a reflector with two lamps.
    W, H = 512, 320
    x, y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    v = .56 + .16 * np.cos((x - .5) * 5) + .08 * (1 - y)
    for cx, s in ((.30, .15), (.72, .15)):
        r = np.hypot((x - cx) * W / H, y - .5)
        v += .24 * np.exp(-(r / (s * 1.3)) ** 2) - .09 * np.exp(-((r - .36) / .05) ** 2)
    edge = np.minimum.reduce([x * W / H, (1 - x) * W / H, y, 1 - y])
    v *= .35 + .65 * np.clip(edge / .09, 0, 1)
    v *= .93 + .07 * np.sin(x * 2 * np.pi * 26)
    c = np.clip(v, 0, 1)[..., None] * np.array([232, 236, 238])
    Image.fromarray(c.astype(np.uint8)).save(p('headlight_color.png'))
    h = 127 + 90 * np.abs(np.sin(x * np.pi * 26)) + 26 * (np.sin(y * np.pi * 8) > .93)
    normal_map(h, 2.2, p('headlight_normal.png'))

    # Lens ribs for the coloured lamps.
    x, y = np.meshgrid(np.arange(256) / 256, np.arange(256) / 256)
    h = 200 * np.abs(np.sin(y * np.pi * 5)) ** .5 + 40 * np.abs(np.sin(x * np.pi * 28))
    normal_map(h, 3, p('lens_normal.png'))

    # Number plate.
    im = Image.new('RGB', (512, 256), (226, 226, 218))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([7, 7, 504, 248], 22, outline=(40, 48, 74), width=5)
    d.text((256, 146), 'TRK 3095', font=ImageFont.truetype(BOLD, 100), fill=(28, 36, 62), anchor='mm')
    d.text((256, 36), 'LIGHT CARGO', font=ImageFont.truetype(BOLD, 34), fill=(60, 66, 88), anchor='mm')
    d.rectangle([32, 20, 92, 50], fill=(178, 36, 30))
    d.rectangle([420, 20, 480, 50], fill=(222, 172, 34))
    for q in (22, 490):
        d.ellipse([q - 6, 122, q + 6, 134], fill=(90, 90, 90))
    im.save(p('plate_color.png'))
