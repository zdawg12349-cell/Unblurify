# Unblurify

An AI image upscaler / "unblur" app that runs completely in your browser. Nothing gets uploaded anywhere.

**Download:** [`dist/Unblurify.zip`](dist/Unblurify.zip). Unzip it and double-click `index.html`. Full how-to: [`app/README.txt`](app/README.txt).

## What it does

1. **Upload** a picture (drag & drop, file picker, or paste).
2. **Text helper (optional):** it asks if the picture has text. Draw a box around each bit of text and type what it says. Unblurify then works out the font, thickness, slant, angle, size, line spacing, colour and blur level. It erases the blurry letters and redraws them razor-sharp.
3. **Deep scan:** works out the resolution class (480p, 720p…), the *real* detail level (from measured edge widths), noise level, JPEG quality (read from the file's quantisation tables), blockiness, colour cast and likely text areas. It also benchmarks your device so it can estimate how long each upgrade will take.
4. **Upgrade** to 720p / 1080p / 1440p / 4K / 5K / exact 2× or 4×. The pipeline:
   - pixel mapping → deep pixel inspection (flat / texture / edge classes)
   - noise profile & AI tuning (blends two networks to match the photo's noise)
   - **neural reconstruction**: Real-ESRGAN `realesr-general-x4v3` (34 conv layers, 1.2M weights), run with WebGL2 shaders written for this project. It's tiled with a 40 px overlap, so the tiles join without seams. If there's no usable GPU it falls back to Web Workers on the CPU.
   - resolution mapping (anti-ringing Lanczos-3 to the exact target size)
   - **fidelity lock**: 3 back-projection passes. They hold the result to the original when it's shrunk back down.
   - halo-free edge refinement
   - text reconstruction
   - final verification (consistency PSNR, detail gain)
5. **Compare** before/after with a slider and zoom, then download as PNG or JPEG.

## Measured quality

Test photos were shrunk 2× with JPEG q85 damage, then upscaled back 2× and compared with the original full-size photo:

| image | Lanczos PSNR / SSIM / detail | Unblurify PSNR / SSIM / detail |
|---|---|---|
| astronaut | 30.28 / 0.915 / 79 % | 30.10 / 0.915 / 93 % |
| chelsea | 32.89 / 0.881 / 67 % | 32.57 / 0.879 / 79 % |
| coffee | 29.14 / 0.847 / 60 % | 29.86 / 0.863 / 70 % |
| rocket | 30.76 / 0.890 / 52 % | 31.04 / 0.914 / 80 % |

"Detail" means how much of the original's edge detail is restored. On SSIM, Unblurify matches or beats a normal resize on every image (within 0.002 on two of them), and it restores much more real detail. That's without edge refinement; the default 15 % sharpening adds a bit more detail in exchange for a slightly lower PSNR.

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
- `tools/pack_fonts.py`: embeds the open-licence fonts into `app/js/fonts.js`
- `tools/ref_infer.py`: NumPy reference implementation of the network, used to check the GPU/CPU engines (max difference: 1/255 on a single tile, 4/255 across a full tiled image)
- `tools/metrics.py`: PSNR / SSIM / detail metrics
- `tests/`: Playwright end-to-end tests (upload → text → scan → upgrade → download), plus an engine comparison and benchmarks
- `./build_zip.sh`: rebuilds `dist/Unblurify.zip`

Licences: Real-ESRGAN weights are BSD-3-Clause; the fonts are SIL OFL 1.1 / Apache 2.0. See `app/LICENSES.txt`.
