"""Approximate renderer for QA (no LibreOffice here): shapes, pictures, tables and wrapped text
in Liberation Sans (metric-compatible with Arial). Prints text that overflows its box."""

import io
import sys

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu

DPI = 110
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
SCHEME = {"tx1": "1A1A1A", "dk1": "1A1A1A", "bg1": "FFFFFF", "lt1": "FFFFFF", "tx2": "7F7F7F",
          "dk2": "7F7F7F", "bg2": "D9D9D9", "lt2": "D9D9D9", "accent1": "0000FF",
          "accent2": "FF0000", "accent3": "2A78D6", "accent4": "EB6834", "accent5": "7C4DBD",
          "accent6": "1BAF7A"}
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-{}.ttf"
PH = {("CONTENT", "title"): (34, True, "7F7F7F"), ("CONTENT", "body"): (20, True, "4D4D4D"),
      ("TITLE", "title"): (38, True, "005493"), ("TITLE", "body"): (18, False, "222222"),
      ("CONTENT", "sldNum"): (11, False, "8C8C8C")}
warnings = []
DEFAULT_ALIGN = ["l"]


def px(emu):
    return int(round(Emu(emu).inches * DPI))


def color(el):
    if el is None:
        return None
    s = el.find("a:srgbClr", NS)
    if s is not None:
        return "#" + s.get("val")
    s = el.find("a:schemeClr", NS)
    if s is not None:
        return "#" + SCHEME.get(s.get("val"), "FF00FF")
    return None


def font(bold, italic, size):
    style = {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic",
             (True, True): "BoldItalic"}[(bold, italic)]
    return ImageFont.truetype(FONT.format(style), max(1, int(round(size / 72 * DPI))))


def runs_of(p, default):
    """[(text, size, bold, italic, color)] of a paragraph; '\n' for line breaks."""
    out = []
    for el in p:
        tag = el.tag.split("}")[1]
        if tag in ("r", "fld"):
            rpr = el.find("a:rPr", NS)
            size, bold, col = default
            italic = False
            if rpr is not None:
                size = int(rpr.get("sz", size * 100)) / 100 if rpr.get("sz") else size
                bold = rpr.get("b", "1" if bold else "0") == "1"
                italic = rpr.get("i", "0") == "1"
                c = color(rpr.find("a:solidFill", NS))
                col = c[1:] if c else col
                if rpr.get("baseline"):
                    size *= 0.7
            t = el.find("a:t", NS)
            out.append((t.text or "" if t is not None else "", size, bold, italic, col))
        elif tag == "br":
            out.append(("\n", default[0], False, False, default[2]))
    return out


def layout_text(draw, txbody, box, default, name, slide_no):
    x0, y0, x1, y1 = box
    bp = txbody.find("a:bodyPr", NS)
    ins = [int(bp.get(k, d)) for k, d in (("lIns", 91440), ("tIns", 45720), ("rIns", 91440),
                                          ("bIns", 45720))] if bp is not None else [91440, 45720] * 2
    anchor = bp.get("anchor", "t") if bp is not None else "t"
    left, top, right, bottom = x0 + px(ins[0]), y0 + px(ins[1]), x1 - px(ins[2]), y1 - px(ins[3])
    width = right - left
    lines = []  # (segments, height, align, x_indent, space_after)
    for p in txbody.findall("a:p", NS):
        ppr = p.find("a:pPr", NS)
        algn = ppr.get("algn", DEFAULT_ALIGN[0]) if ppr is not None else DEFAULT_ALIGN[0]
        bullet = ppr is not None and (ppr.find("a:buChar", NS) is not None
                                      or ppr.find("a:buAutoNum", NS) is not None)
        indent = px(int(ppr.get("marL", 0))) if ppr is not None and bullet else 0
        after = 0
        if ppr is not None and ppr.find("a:spcAft/a:spcPts", NS) is not None:
            after = int(ppr.find("a:spcAft/a:spcPts", NS).get("val")) / 100 / 72 * DPI
        runs = runs_of(p, default)
        if not runs:
            lines.append(([], default[0] / 72 * DPI * 1.2, algn, indent, after))
            continue
        cur, cur_w, height = [], 0, 0
        first = True

        def flush(last=False):
            nonlocal cur, cur_w, height, first
            h = height or default[0] / 72 * DPI * 1.2
            lines.append((cur, h, algn, indent, after if last else 0, bullet and first))
            cur, cur_w, height, first = [], 0, 0, False

        for text, size, bold, italic, col in runs:
            if text == "\n":
                flush()
                continue
            f = font(bold, italic, size)
            for word in text.replace("\n", " ").split(" "):
                token = word + " "
                w = draw.textlength(token, font=f)
                if cur and cur_w + draw.textlength(word, font=f) > width - indent:
                    flush()
                if draw.textlength(word, font=f) > width - indent:
                    warnings.append(f"slide {slide_no} [{name}]: word too long: {word!r}")
                cur.append((token, f, col))
                cur_w += w
                height = max(height, size / 72 * DPI * 1.2)
        flush(last=True)
    total = sum(line[1] + line[4] for line in lines)
    if total > (bottom - top) + 2:
        warnings.append(f"slide {slide_no} [{name}]: text overflows by "
                        f"{(total - (bottom - top)) / DPI:.2f} in")
    y = top + {"t": 0, "ctr": max(0, (bottom - top - total) / 2),
               "b": max(0, bottom - top - total)}[anchor]
    for line in lines:
        segs, h, algn, indent, after = line[:5]
        has_bullet = len(line) > 5 and line[5]
        lw = sum(draw.textlength(t, font=f) for t, f, _ in segs)
        x = {"l": left + indent, "ctr": left + (width - lw) / 2, "r": right - lw}.get(algn, left)
        if has_bullet and segs:
            draw.ellipse([left + 2, y + h * 0.4, left + 8, y + h * 0.4 + 6], fill="#222222")
        for t, f, col in segs:
            draw.text((x, y + h * 0.1), t, font=f, fill="#" + col)
            x += draw.textlength(t, font=f)
        y += h + after


def draw_sp(img, draw, sp, slide_no, rels, default):
    name = sp.find(".//p:cNvPr", NS).get("name", "?")
    xfrm = sp.find(".//a:xfrm", NS)
    if xfrm is None:
        xfrm = sp.find("p:xfrm", NS)
    if xfrm is None:
        return
    off, ext = xfrm.find("a:off", NS), xfrm.find("a:ext", NS)
    x0, y0 = px(int(off.get("x"))), px(int(off.get("y")))
    x1, y1 = x0 + px(int(ext.get("cx"))), y0 + px(int(ext.get("cy")))
    tag = sp.tag.split("}")[1]
    if tag == "pic":
        rid = sp.find(".//a:blip", NS).get(f"{{{NS['r']}}}embed")
        im = Image.open(io.BytesIO(rels[rid].target_part.blob)).convert("RGBA")
        im = im.resize((max(1, x1 - x0), max(1, y1 - y0)))
        img.paste(im, (x0, y0), im)
        return
    if tag == "graphicFrame":
        tbl = sp.find(".//a:tbl", NS)
        if tbl is None:
            draw.rectangle([x0, y0, x1, y1], outline="#00AA00", width=2)
            draw.text((x0 + 8, y0 + 8), f"[native chart: {name}]", fill="#00AA00",
                      font=font(False, False, 12))
            return
        cols = [px(int(g.get("w"))) for g in tbl.findall("a:tblGrid/a:gridCol", NS)]
        y = y0
        for tr in tbl.findall("a:tr", NS):
            h = px(int(tr.get("h")))
            x = x0
            for tc, w in zip(tr.findall("a:tc", NS), cols):
                fill = color(tc.find("a:tcPr/a:solidFill", NS))
                draw.rectangle([x, y, x + w, y + h], fill=fill, outline="#BFBFBF")
                body = tc.find("a:txBody", NS)
                tcpr = tc.find("a:tcPr", NS)
                bp = body.find("a:bodyPr", NS)
                if tcpr is not None and bp is not None:  # cell margins live on tcPr
                    for a, b in (("marL", "lIns"), ("marR", "rIns"), ("marT", "tIns"), ("marB", "bIns")):
                        if tcpr.get(a) is not None:
                            bp.set(b, tcpr.get(a))
                    if tcpr.get("anchor"):
                        bp.set("anchor", tcpr.get("anchor"))
                layout_text(draw, body, (x, y, x + w, y + h), (14, False, "222222"),
                            f"{name} cell", slide_no)
                x += w
            y += h
        return
    sppr = sp.find("p:spPr", NS)
    geom = sppr.find("a:prstGeom", NS) if sppr is not None else None
    prst = geom.get("prst") if geom is not None else "rect"
    fill = color(sppr.find("a:solidFill", NS)) if sppr is not None else None
    ln = sppr.find("a:ln", NS) if sppr is not None else None
    line = color(ln.find("a:solidFill", NS)) if ln is not None else None
    lw = max(1, px(int(ln.get("w", 12700)))) if ln is not None else 1
    if prst == "line":
        draw.line([x0, y0, x1, y1], fill=line or "#000000", width=lw)
        draw.polygon([(x1 - 6, y1 - 10), (x1 + 6, y1 - 10), (x1, y1)], fill=line or "#000")
    elif prst == "ellipse":
        draw.ellipse([x0, y0, x1, y1], fill=fill, outline=line)
    elif prst == "roundRect":
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=fill, outline=line, width=lw)
    elif fill or line:
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=line, width=lw)
    tx = sp.find("p:txBody", NS)
    if tx is not None:
        layout_text(draw, tx, (x0, y0, x1, y1), default, name, slide_no)


def main(path, prefix):
    prs = Presentation(path)
    W, H = px(prs.slide_width), px(prs.slide_height)
    for i, slide in enumerate(prs.slides, 1):
        img = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(img)
        layout = slide.slide_layout
        lname = "TITLE" if "TITLE" in layout.name else "CONTENT"
        for sp in layout.shapes:
            if not sp.is_placeholder:
                draw_sp(img, draw, sp._element, i, layout.part.rels, (14, False, "222222"))
        for sp in slide.shapes:
            el = sp._element
            default = (14, False, "222222")
            if sp.is_placeholder:
                ph = sp.placeholder_format
                kind = "title" if "TITLE" in str(ph.type) else "body"
                default = PH[(lname, kind)]
                if el.find(".//a:xfrm", NS) is None:  # inherit the layout's position
                    lay = next(s for s in layout.placeholders if s.placeholder_format.idx == ph.idx
                               or (kind == "title" and "TITLE" in str(s.placeholder_format.type)))
                    el = lay._element.__copy__()
                    el.remove(el.find("p:txBody", NS))
                    el.append(sp._element.find("p:txBody", NS).__copy__())
            DEFAULT_ALIGN[0] = "ctr" if sp.is_placeholder else "l"
            draw_sp(img, draw, el, i, slide.part.rels, default)
            DEFAULT_ALIGN[0] = "l"
        img.save(f"{prefix}-{i:02d}.png")
    print("\n".join(warnings) or "no overflow found")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
