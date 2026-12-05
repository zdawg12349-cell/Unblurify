# Unblurify

An AI image upscaler / "unblur" app that runs completely in your browser. Nothing gets uploaded anywhere.

**Download:** [`dist/Unblurify.zip`](dist/Unblurify.zip). Unzip it and double-click `index.html`. Full how-to: [`app/README.txt`](app/README.txt).

## What it does

1. **Upload** a picture (drag & drop, file picker, or paste).
2. **Text helper (optional):** it asks if the picture has text. Draw a box around each bit of text and type what it says. Unblurify then works out the font, thickness, slant, angle, size, line spacing, colour and blur level. It erases the blurry letters and redraws them razor-sharp.
3. **Deep scan:** works out the resolution class (480p, 720p…), the *real* detail level (from measured edge widths), the **blur radius** (point-spread function fitted to thousands of sub-pixel edge profiles), noise level, JPEG quality (read from the file's quantisation tables), blockiness, colour cast and likely text areas. It **finds every face** (RetinaFace, 5 landmarks) and **parses it into regions** (BiSeNet: skin, eyes, brows, nose, lips, ears, hair), shown on the "Faces" scan map. It also benchmarks your device so it can estimate how long each upgrade will take.
4. **Upgrade** to 720p / 1080p / 1440p / 4K / 5K / exact 2× or 4×. The pipeline:
   - pixel mapping → deep pixel inspection (flat / texture / edge classes)
   - noise profile & AI tuning (blends two networks to match the photo's noise and blur)
   - **neural reconstruction** with one of two networks (Advanced settings → AI model; Auto picks Ultra when your GPU can run it in a few minutes):
     - **Ultra**: Real-ESRGAN `RealESRGAN_x4plus` (RRDBNet, 23 residual-in-residual dense blocks, 16.7M weights, int8, 17 MB). Much cleaner, smoother edges and logos and no wobbly JPEG blocks; best for small or heavily compressed photos. About 20× the work of the standard network. Tiled on the GPU with a 12 px overlap; output checked against PyTorch (44.7 dB PSNR).
     - **Standard**: Real-ESRGAN `realesr-general-x4v3` (34 conv layers, 1.2M weights), run with WebGL2 shaders written for this project. It's tiled with a 40 px overlap, so the tiles join without seams. If there's no usable GPU it falls back to Web Workers on the CPU.
   - resolution mapping (anti-ringing Lanczos-3 to the exact target size)
   - **face restoration**: each face is aligned to a 512 × 512 template from its landmarks and rebuilt by GFPGAN v1.4 (U-Net encoder → StyleGAN2 decoder with spatial feature transforms, 17 modulated layers, ~70 M weights, int8). A **geometry lock** (2-pass dense optical flow) then moves the rebuilt eyelids, brows, hairline and mouth back to where they are on *your* face; face networks tend to open eyes wider and restyle hair. An **identity lock** keeps the shape, colour and shading from your face and only takes finer detail from the network (slider: "Face AI detail"). The rebuilt face is super-resolved to the output scale, parsed into regions for a precise soft mask, and blended back in.
   - **deep deblur**: the blur still left after the network is *measured* on the new picture (edge-spread analysis). Only the part above what a sharp photo shows is removed, with Richardson-Lucy deconvolution, so already-sharp results are never over-sharpened. Overshoot is clamped to the local min/max (no halos), and a structure gate only deconvolves edges and texture, so grain in flat areas isn't amplified.
   - **fidelity lock (guided back-projection)**: the result is shrunk back down and compared with the original. A guided filter keeps only the part of the difference that follows real image structure, so lost detail and colour come back but the original's grain does not. The previous lock fed everything back, which is what made results look fuzzy.
   - faces are only rebuilt when the detector is confident and the landmarks have human proportions, so animals are left alone
   - optional extra edge refinement (off by default)
   - text reconstruction
   - **natural texture**: fine, photographic grain (luminance plus a little colour, about 2.5/255 in mid-tones, half strength on faces), so up-scaled fabric, walls and skin look like a real high-resolution photo instead of a smooth painting (slider: "Natural texture")
   - final verification (consistency PSNR, detail gain; measured before the grain)
5. **✨ Unblur (optional):** switch it on above the Upgrade button (it then runs automatically after the upgrade), or on the results screen. The finished picture is shrunk to the size where every pixel is crisp and the grain averages out (about scale × 0.4 with Ultra, kept within ~12 minutes of GPU time). The Ultra network then rebuilds every pixel a second time (the compact network at full noise cleanup if Ultra isn't used), a guided fidelity lock checks the result against your original, and natural texture is added. It takes extra time and gives a much cleaner, crisper picture. Switch it off and on to compare instantly.
6. **Compare** before/after with a slider and zoom, then download as PNG or JPEG.

## Measured quality

**Tiny, compressed 320 × 240 webcam photo upscaled 6× to 1440p (1920 × 1440).** Edge blur radius measured on the result (smaller = sharper); "matches original" = the result shrunk back down vs the original (PSNR):

| | Edge blur | Sharper than a normal resize | Matches original |
|---|---|---|---|
| Normal resize (Lanczos) | 2.77 px | 1× | – |
| Ultra | 1.02 px | 2.71× | 38.1 dB |
| Ultra + ✨ Unblur | **0.57 px** | **4.89×** | 36.3 dB |

The old compact-network results on this photo looked painted, with a lumpy logo and the original's purple JPEG smudge fed back in; Ultra keeps the logo smooth and the light fidelity lock leaves the smudges out.


**Soft, noisy 640 × 480 webcam photo upscaled to 4K (2880 × 2160).** This is the kind of picture v2 is tuned for. Edge blur radius is measured on the result (edge-spread analysis; smaller = sharper):

| | edge blur | grain | face |
|---|---|---|---|
| Lanczos resize | 1.98 px | enlarged | blurry |
| Unblurify v1 | 0.99 px | fed back by the old fidelity lock (the "fuzzy" look) | blurry |
| **Unblurify v2** | **0.81 px** (2.4× sharper than Lanczos) | filtered out | rebuilt, then geometry + identity locked |

**Mildly damaged photos.** Test photos were shrunk 2× with JPEG q85 damage, upscaled back 2×, and compared with the original full-size photo (PSNR / SSIM / detail):

| image | Lanczos | Unblurify v1 | Unblurify v2 |
|---|---|---|---|
| astronaut | 30.28 / 0.915 / 79 % | 30.10 / 0.915 / 93 % | 28.93 / 0.900 / 93 % |
| chelsea (cat) | 32.89 / 0.881 / 67 % | 32.57 / 0.879 / 79 % | 30.83 / 0.854 / 84 % |
| coffee | 29.14 / 0.847 / 60 % | 29.86 / 0.863 / 70 % | 29.44 / 0.857 / 65 % |
| rocket | 30.76 / 0.890 / 52 % | 31.04 / 0.914 / 80 % | 30.72 / 0.914 / 73 % |

"Detail" means how much of the original's edge detail is restored. These photos were already fairly sharp, and on them a plain resize is hard to beat on PSNR. v2 loses 0.3 to 1.7 dB against v1 here. It cleans noise harder, and on soft subjects like the cat's fur it deconvolves a little natural softness. In exchange, it no longer feeds grain back into noisy photos (the main complaint about v1) and it rebuilds faces. If you want v1-like behaviour on a clean photo, lower "AI noise cleanup" and "Deep deblur" in Advanced settings.

Text reconstruction test (text blurred and shrunk 3×, rebuilt at 3×; PSNR of the text area against the true sharp text):

| text / font | Lanczos | Unblurify text helper | font found |
|---|---|---|---|
| GAME OVER (Anton) | 16.5 dB | 27.2 dB | Anton ✔ |
| LEVEL 12 UNLOCKED! (Barlow Condensed Black) | 15.7 dB | 26.8 dB | Barlow Condensed 900 ✔ |
| The quick brown fox (Lora) | 16.8 dB | 26.5 dB | Lora ✔ |
| Score: 48,250 (Roboto, rotated 4°) | 18.5 dB | 18.6 dB | Roboto ✔, angle −3.9° |

## Development

- `app/`: the app itself (plain HTML/CSS/JS, no build step, works from `file://`)
- `tools/pack_weights.py`: converts the official `.pth` weights into `app/js/weights.js` (fp16, base64), no PyTorch needed
- `tools/pack_nets.py`: converts the face networks (`.pth`) into `app/js/nets/*.js` (int8 / int4 / fp16, batch-norm folded, base64 chunks loaded on demand)
- `app/js/netgl.js` / `netcpu.js`: a generic op-graph executor for WebGL2 (fp16 textures, MRT) and the CPU. `netdefs.js` holds the RetinaFace, BiSeNet, GFPGAN and RRDBNet (Ultra) graphs; `ultra.js` tiles the Ultra network over the picture. `tests/net_ref.js` and `tests/netgl_ref.js` check them against PyTorch (CPU: ~1e-6; GPU fp16: GFPGAN output within 0.4/255)
- `tools/pack_fonts.py`: embeds the open-licence fonts into `app/js/fonts.js`
- `tools/ref_infer.py`: NumPy reference implementation of the network, used to check the GPU/CPU engines (max difference: 1/255 on a single tile, 4/255 across a full tiled image)
- `tools/metrics.py`: PSNR / SSIM / detail metrics
- `tests/`: Playwright end-to-end tests (upload → text → scan → upgrade → download), plus an engine comparison and benchmarks
- `./build_zip.sh`: rebuilds `dist/Unblurify.zip`

Licences: Real-ESRGAN weights are BSD-3-Clause; GFPGAN is Apache 2.0; RetinaFace and BiSeNet (facexlib) are MIT; the fonts are SIL OFL 1.1 / Apache 2.0. See `app/LICENSES.txt`.
