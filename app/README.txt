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
  3. Press SCAN IMAGE. The deep scan measures the resolution, real sharpness, the blur radius,
     noise, JPEG quality, colours and possible text, finds every face and maps its parts
     (click "Faces" above the picture to see it), and benchmarks your computer.
  4. Pick what to upgrade to (720p, 1080p, 1440p, 4K ...). Each option shows the new size and
     roughly how long it will take on YOUR computer.
  5. Press UPGRADE. You can watch every stage and the picture getting sharper tile by tile.
  6. Optional: switch on "Unblur" (above the Upgrade button, or on the results screen). Every pixel is rebuilt a second time by the network
     (from a shrunk, pixel-sharp copy of the result) for a much cleaner, crisper picture.
     It takes extra time; once done you can switch it off/on to compare instantly.
  7. Drag the white line to compare before / after, scroll to zoom, then press Download.

WHAT THE UPGRADE DOES (all real, nothing is faked)
  1. Pixel mapping           - every pixel split into brightness + colour planes
  2. Deep pixel inspection   - each pixel classed as flat / texture / edge, edge directions found
  3. Noise profile & AI tune - two neural networks are blended to suit this photo's noise and blur
  4. Neural reconstruction   - a neural network creates 16 new pixels for every original pixel, on
                               your GPU. "Ultra" (Real-ESRGAN x4plus, 16.7 million weights) gives the
                               cleanest, smoothest edges and logos; "Standard" (34 layers, 1.2 million
                               weights) is much faster. Auto picks Ultra when your GPU can manage it.
  5. Resolution mapping      - the result is fitted to the exact size you picked (anti-ringing Lanczos)
  6. Face restoration        - every face is lined up using its eyes, nose and mouth, rebuilt by a
                               face network (GFPGAN, ~70 million weights), warped back so eyelids,
                               brows, hairline and mouth sit exactly where they are on YOUR face
                               (optical flow), then "identity locked" so shape, colours and shading
                               stay yours and only real detail is added. It is super-resolved and
                               blended back with a mask that follows skin, eyes, brows, lips and hair.
                               (Only clear human faces are rebuilt - pets are left alone.)
  7. Deep deblur             - the blur left after the network is measured and only the excess is
                               removed (Richardson-Lucy deconvolution, halo-clamped, flat areas left
                               clean); already-sharp results are left as they are
  8. Fidelity lock           - lost detail and colour are fed back from your original through a
                               structure-guided filter, so its grain and noise are NOT copied back
  9. Edge refinement         - optional extra sharpening (off by default)
 10. Text reconstruction     - your typed text is drawn razor-sharp in the matched font, after the
                               blurry letters underneath are erased
 11. Natural texture         - fine real-photo grain, so fabric, walls and skin look like a real
                               high-resolution photo instead of a smooth painting (slider)
 12. Final verification      - quality numbers are measured and the image is built

HOW LONG IT TAKES
  It is as fast as your computer allows. With a normal graphics chip a 480p photo takes
  well under a minute or a few minutes with faces. Bigger outputs take longer, because every
  extra pixel is really computed. Without a working GPU it switches to the CPU engine, which
  is much slower (the face network alone can take several minutes per face there).

HONEST LIMITS
  AI upscaling makes pictures much sharper and cleaner, but it cannot invent information the
  camera never captured. If text in a photo is too blurry to read, the AI cannot read it either.
  That is what the text helper is for: you type what it says and Unblurify rebuilds it perfectly.

ADVANCED SETTINGS (on the "Upgrade to" screen)
  AI noise cleanup   - higher = smoother/cleaner, lower = keeps more fine grain (auto-set by the scan)
  Face restoration   - On rebuilds every face the scan found, Off skips it
  Face AI detail     - low = closest to the real face, high = more detail invented by the face network
  Deep deblur        - how many deconvolution passes are run when blur is left (0 = off)
  Edge refinement    - extra sharpening on top (0 = off)
  Fidelity lock      - how strictly the result is held to the original's colours and details
  Blur rescue        - for very blurry photos: shrinks the input to its real detail level first
  Engine             - force the CPU engine if your GPU misbehaves
  Save as            - PNG (best quality) or JPEG (smaller file)

Credits: AI model Real-ESRGAN by Xintao Wang et al. (BSD-3-Clause). Face restoration GFPGAN by
TencentARC (Apache 2.0). Face detector RetinaFace and face parser BiSeNet via facexlib (MIT).
Fonts under the SIL Open Font License / Apache 2.0. See LICENSES.txt.
