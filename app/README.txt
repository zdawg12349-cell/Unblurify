UNBLURIFY - AI image upscaler / unblur tool
===========================================

HOW TO START
  1. Unzip this folder (right-click the zip -> "Extract All").
  2. Double-click  index.html  -- it opens in your web browser (Chrome or Edge work best).
  No install, no internet needed. Your pictures never leave your computer.

HOW TO USE
  1. Drop a picture in (or click "choose a file", or paste with Ctrl+V).
  2. It asks "Is there any text in this picture?"
       - Yes: click "+ Add text", drag a box around the text, and type exactly what it says
         (press Enter for a new line). Unblurify finds the font, size, colour and angle by itself
         and shows a preview on the picture. If it looks a bit off, click one of the
         "close match" fonts, or pick the font / thickness / colour yourself.
         Add as many boxes as you like.
       - No: skip it.
  3. Press SCAN IMAGE. The deep scan measures the resolution, real sharpness, noise, JPEG
     quality, colours and possible text, and benchmarks your computer.
  4. Pick what to upgrade to (720p, 1080p, 1440p, 4K ...). Each option shows the new size and
     roughly how long it will take on YOUR computer.
  5. Press UPGRADE. You can watch every stage and the picture getting sharper tile by tile.
  6. Drag the white line to compare before / after, scroll to zoom, then press Download.

WHAT THE UPGRADE DOES (all real, nothing is faked)
  1. Pixel mapping           - every pixel split into brightness + colour planes
  2. Deep pixel inspection   - each pixel classed as flat / texture / edge, edge directions found
  3. Noise profile & AI tune - two neural networks are blended to suit this photo's noise
  4. Neural reconstruction   - a 34-layer neural network (Real-ESRGAN, 1.2 million learned weights)
                               creates 16 new pixels for every original pixel, on your GPU
  5. Resolution mapping      - the result is fitted to the exact size you picked (anti-ringing Lanczos)
  6. Fidelity lock           - the result is shrunk back down, compared to your original, and any
                               colour / tone / detail drift is corrected (3 passes)
  7. Edge refinement         - gentle sharpening of real edges only, with halo protection
  8. Text reconstruction     - your typed text is drawn razor-sharp in the matched font, after the
                               blurry letters underneath are erased
  9. Final verification      - quality numbers are measured and the image is built

HOW LONG IT TAKES
  It is as fast as your computer allows. With a normal graphics chip a 480p photo takes
  seconds to a minute. Without a working GPU it switches to the CPU engine, which is slower
  (minutes). Bigger pictures take longer.

HONEST LIMITS
  AI upscaling makes pictures much sharper and cleaner, but it cannot invent information the
  camera never captured. If text in a photo is too blurry to read, the AI cannot read it either.
  That is what the text helper is for: you type what it says and Unblurify rebuilds it perfectly.

ADVANCED SETTINGS (on the "Upgrade to" screen)
  AI noise cleanup   - higher = smoother/cleaner, lower = keeps more fine grain (auto-set by the scan)
  Edge refinement    - extra sharpening (0 = off)
  Fidelity lock      - how strictly the result is held to the original's colours and details
  Blur rescue        - for very blurry photos: shrinks the input to its real detail level first
  Engine             - force the CPU engine if your GPU misbehaves
  Save as            - PNG (best quality) or JPEG (smaller file)

Credits: AI model Real-ESRGAN by Xintao Wang et al. (BSD-3-Clause). Fonts under the SIL Open
Font License / Apache 2.0. See LICENSES.txt.
