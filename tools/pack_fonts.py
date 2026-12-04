"""Embed open-licence fonts (SIL OFL / Apache) as base64 @font-face rules in a JS file,
so they work even when index.html is opened from a local folder. Usage: pack_fonts.py fontdir out.js"""
import sys, base64, json, os
D = sys.argv[1]
FACES = [  # family, file, weight (or range), category
    ('Anton', 'Anton-Regular.ttf', '400', 'impact'),
    ('Bebas Neue', 'BebasNeue-Regular.ttf', '400', 'condensed'),
    ('Oswald', 'Oswald[wght].ttf', '200 700', 'condensed'),
    ('Barlow Condensed', 'BarlowCondensed-Regular.ttf', '400', 'condensed'),
    ('Barlow Condensed', 'BarlowCondensed-Bold.ttf', '700', 'condensed'),
    ('Barlow Condensed', 'BarlowCondensed-ExtraBold.ttf', '800', 'condensed'),
    ('Barlow Condensed', 'BarlowCondensed-Black.ttf', '900', 'condensed'),
    ('Roboto', 'Roboto[wdth,wght].ttf', '100 900', 'sans'),
    ('Roboto Condensed', 'RobotoCondensed[wght].ttf', '100 900', 'condensed'),
    ('Montserrat', 'Montserrat[wght].ttf', '100 900', 'sans'),
    ('Passion One', 'PassionOne-Regular.ttf', '400', 'display'),
    ('Passion One', 'PassionOne-Bold.ttf', '700', 'display'),
    ('Passion One', 'PassionOne-Black.ttf', '900', 'display'),
    ('Luckiest Guy', 'LuckiestGuy-Regular.ttf', '400', 'display'),
    ('Bangers', 'Bangers-Regular.ttf', '400', 'display'),
    ('Russo One', 'RussoOne-Regular.ttf', '400', 'display'),
    ('Black Ops One', 'BlackOpsOne-Regular.ttf', '400', 'display'),
    ('Lora', 'Lora[wght].ttf', '400 700', 'serif'),
    ('Source Code Pro', 'SourceCodePro[wght].ttf', '200 900', 'mono'),
]
css = []
fams = {}
for fam, f, wt, cat in FACES:
    b = base64.b64encode(open(os.path.join(D, f), 'rb').read()).decode()
    css.append("@font-face{font-family:'%s';src:url(data:font/ttf;base64,%s) format('truetype');font-weight:%s;font-style:normal;font-display:block;}" % (fam, b, wt))
    e = fams.setdefault(fam, {'family': fam, 'weights': [], 'category': cat, 'bundled': True})
    if ' ' in wt:
        lo, hi = map(int, wt.split()); e['weights'] += [w for w in (400, 700, 900) if lo <= w <= hi]
    else:
        e['weights'].append(int(wt))
with open(sys.argv[2], 'w') as o:
    o.write('// Bundled fonts: SIL Open Font License 1.1 / Apache 2.0 (see LICENSES.txt).\n')
    o.write('window.UNBLURIFY_FONTS = %s;\n' % json.dumps(list(fams.values())))
    o.write('(function(){var s=document.createElement("style");s.textContent=%s;document.head.appendChild(s);})();\n' % json.dumps('\n'.join(css)))
print('fonts:', len(fams), 'faces:', len(FACES), 'bytes:', os.path.getsize(sys.argv[2]))
