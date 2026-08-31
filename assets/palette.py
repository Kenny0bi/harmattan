"""Harmattan light: the palette and the SVG plumbing every figure shares.

The harmattan is the dry-season wind off the Sahara. It carries dust, the sky
goes the colour of weak tea, and the respiratory season climbs behind it. So:
an indigo night ground, dust ochre and amber for anything predicted, bone for
structure, a cold cyan for what actually happened, and rose for the penalty
paid when a forecast missed.

One rule runs through all of these figures, taken from how badly fan charts get
read: a reader's eye locks onto the centre line and treats it as the forecast,
which is exactly the wrong reading for a project whose entire score is about
uncertainty. So the intervals are drawn as the subject and the median is a
thin, quiet mark, never the boldest thing on the page.
"""

import html

# ground and structure
NIGHT = "#141B2E"
NIGHT_2 = "#1C2540"
GRID = "#2A3454"
BONE = "#E8E2D4"
BONE_DIM = "#9AA0B4"

# what was predicted
DUST_1 = "#F2C14E"   # the bright core of the fan
DUST_2 = "#D99A3C"
DUST_3 = "#A66F2E"
DUST_4 = "#6E4A22"   # the outermost, faintest interval

# what happened, and what it cost
CYAN = "#5BD1D7"
ROSE = "#E9556E"
VIOLET = "#9B8CE0"
GREEN = "#7FD17F"

FAN = [DUST_4, DUST_3, DUST_2, DUST_1]

FONT = ("ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, "
        "'Liberation Mono', monospace")
SERIF = ("'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, "
         "'Times New Roman', serif")


def esc(s):
    return html.escape(str(s), quote=True)


def header(width, height, title, subtitle=None, kicker=None):
    """Open an SVG with the shared chrome: ground, title, kicker."""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="{FONT}">',
        f'<rect width="{width}" height="{height}" fill="{NIGHT}"/>',
    ]
    if kicker:
        out.append(text(38, 40, esc(kicker), 11, BONE_DIM, letter_spacing=2.2))
    out.append(text(38, 74, esc(title), 27, BONE, family=SERIF))
    if subtitle:
        out.append(text(38, 100, esc(subtitle), 13, BONE_DIM))
    return out


def text(x, y, s, size=12, fill=BONE, anchor="start", weight="normal",
         family=None, opacity=1.0, letter_spacing=None, style=None):
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-size="{size}"',
             f'fill="{fill}"', f'text-anchor="{anchor}"']
    if weight != "normal":
        attrs.append(f'font-weight="{weight}"')
    if family:
        attrs.append(f'font-family="{family}"')
    if opacity != 1.0:
        attrs.append(f'opacity="{opacity:.2f}"')
    if letter_spacing:
        attrs.append(f'letter-spacing="{letter_spacing}"')
    if style:
        attrs.append(f'font-style="{style}"')
    return f'<text {" ".join(attrs)}>{s}</text>'


def line(x1, y1, x2, y2, stroke=GRID, width=1.0, opacity=1.0, dash=None,
         cap="butt"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linecap="{cap}" opacity="{opacity:.2f}"{d}/>')


def rect(x, y, w, h, fill, opacity=1.0, rx=0, stroke=None, stroke_width=1.0):
    s = f' stroke="{stroke}" stroke-width="{stroke_width}"' if stroke else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w,0):.1f}" '
            f'height="{max(h,0):.1f}" fill="{fill}" rx="{rx}" '
            f'opacity="{opacity:.2f}"{s}/>')


def circle(cx, cy, r, fill, opacity=1.0, stroke=None, stroke_width=1.0):
    s = f' stroke="{stroke}" stroke-width="{stroke_width}"' if stroke else ""
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.2f}" fill="{fill}" '
            f'opacity="{opacity:.2f}"{s}/>')


def path(d, stroke=BONE, width=1.5, fill="none", opacity=1.0, dash=None,
         cap="round", join="round"):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linecap="{cap}" '
            f'stroke-linejoin="{join}" opacity="{opacity:.2f}"{da}/>')


def polyline(points, stroke=BONE, width=1.5, opacity=1.0, dash=None):
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return path(d, stroke=stroke, width=width, opacity=opacity, dash=dash)


def band(points_top, points_bottom, fill, opacity=0.5):
    d = ("M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points_top)
         + " L " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in reversed(points_bottom))
         + " Z")
    return path(d, stroke="none", fill=fill, opacity=opacity)


def key(x, y, entries, size=11, gap=17):
    """A small decoded key, one line per entry: (swatch colour, label).

    Each figure carries its own key rather than relying on a shared convention,
    which is the one habit worth stealing from Dear Data: the reader is handed
    the code for this drawing, not a house style.
    """
    out = []
    for i, (colour, label) in enumerate(entries):
        yy = y + i * gap
        if colour:
            out.append(rect(x, yy - 7, 10, 8, colour, rx=1))
        out.append(text(x + (16 if colour else 0), yy, esc(label), size, BONE_DIM))
    return out


def close(parts):
    parts.append("</svg>")
    return "\n".join(parts)
