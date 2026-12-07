"""Post-process a Quarto-rendered docx for Marketing Science / INFORMS submission:

1. Bake explicit top/bottom/header cell borders into APATable tables, instead
   of relying on Word table-style conditional formatting (w:tblStylePr
   type="firstRow"), which LibreOffice and the journal's docx-to-PDF pipeline
   render inconsistently.
2. Left-justify the first (stub) column of every APATable, per APA/INFORMS style.
3. Set table and figure captions in INFORMS style: "Table 1. Caption",
   the label bold with a trailing period, text roman, flush left, kept with float.
4. Take tables out of Quarto's one-cell float wrapper, so a table taller than a page breaks
   between rows (with repeated header rows) instead of being clipped by the journal's converter;
   a table estimated to fit on a page is kept on one page with its caption.
5. Ensure a centered page-number footer and strip author metadata from core.xml
   for double-anonymous review.

The input is left untouched; the result is written alongside it with a "_"
appended to the stem, e.g. manuscript.docx -> manuscript_.docx.

Usage: python3 fix-docx.py [manuscript.docx]
"""
import copy
import re
import sys
import pathlib
import zipfile
from lxml import etree

W_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = "{%s}" % W_URI
WP_URI = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
WP = "{%s}" % WP_URI
A_URI = "http://schemas.openxmlformats.org/drawingml/2006/main"
A = "{%s}" % A_URI
NSMAP = {"w": W_URI}

BORDER_ATTRS = {
    f"{W}val": "single",
    f"{W}sz": "12",
    f"{W}space": "0",
    f"{W}color": "000000",
}
SPANNER_BORDER_ATTRS = {
    f"{W}val": "single",
    f"{W}sz": "6",
    f"{W}space": "0",
    f"{W}color": "000000",
}
NIL_BORDER_ATTRS = {
    f"{W}val": "nil",
}
WHITE_GAP_BORDER_ATTRS = {
    f"{W}val": "single",
    f"{W}sz": "36",
    f"{W}space": "0",
    f"{W}color": "FFFFFF",
}

TC_PR_PRE = {f"{W}cnfStyle", f"{W}tcW", f"{W}gridSpan", f"{W}hMerge", f"{W}vMerge"}
TC_PR_POST_VALIGN = {"hideMark", "headers", "cellIns", "cellDel", "cellMerge", "tcPrChange"}
BORDER_SIDE_ORDER = ["top", "start", "left", "bottom", "end", "right", "insideH", "insideV"]


def ensure_tc_pr(tc):
    tcPr = tc.find(f"{W}tcPr")
    if tcPr is None:
        tcPr = etree.Element(f"{W}tcPr")
        tc.insert(0, tcPr)
    return tcPr


def ensure_tc_borders(tcPr):
    tcBorders = tcPr.find(f"{W}tcBorders")
    if tcBorders is None:
        tcBorders = etree.Element(f"{W}tcBorders")
        idx = 0
        for i, child in enumerate(tcPr):
            if child.tag in TC_PR_PRE:
                idx = i + 1
            else:
                break
        tcPr.insert(idx, tcBorders)
    return tcBorders


def set_border_side(tcBorders, side, attrs=BORDER_ATTRS):
    tag = f"{W}{side}"
    el = tcBorders.find(tag)
    if el is None:
        el = etree.Element(tag)
        idx = BORDER_SIDE_ORDER.index(side)
        insert_at = len(tcBorders)
        for i, child in enumerate(tcBorders):
            child_side = child.tag[len(W):]
            if BORDER_SIDE_ORDER.index(child_side) > idx:
                insert_at = i
                break
        tcBorders.insert(insert_at, el)
    else:
        el.attrib.clear()
    for k, v in attrs.items():
        el.set(k, v)


def cell_grid_span(tc):
    gs = tc.find(f"{W}tcPr/{W}gridSpan")
    if gs is None:
        return 1
    span = int(gs.attrib[f"{W}val"])
    if span < 1:
        raise ValueError(f"Invalid w:gridSpan value: {span}")
    return span


def is_vmerge_continue(tc):
    vm = tc.find(f"{W}tcPr/{W}vMerge")
    if vm is None:
        return False
    val_attr = f"{W}val"
    if val_attr not in vm.attrib:
        return True
    return vm.attrib[val_attr] == "continue"


def set_cell_valign(tc, value):
    tcPr = ensure_tc_pr(tc)
    for existing in tcPr.findall(f"{W}vAlign"):
        tcPr.remove(existing)
    el = etree.Element(f"{W}vAlign")
    el.set(f"{W}val", value)
    insert_at = len(tcPr)
    for i, child in enumerate(tcPr):
        if child.tag[len(W):] in TC_PR_POST_VALIGN:
            insert_at = i
            break
    tcPr.insert(insert_at, el)


def add_row_border(row, side):
    for tc in row.findall(f"{W}tc"):
        tcPr = ensure_tc_pr(tc)
        tcBorders = ensure_tc_borders(tcPr)
        set_border_side(tcBorders, side)


# Elements that, per CT_PPr's sequence, must follow w:jc.
P_PR_POST_JC = [
    "textDirection", "textAlignment", "textboxTightWrap", "outlineLvl",
    "divId", "cnfStyle", "rPr", "sectPr", "pPrChange",
]


def set_paragraph_jc(p, value):
    """Force a paragraph's alignment.

    Pandoc plus the apa-table filter can leave several w:jc children in one
    w:pPr; the schema allows only one and renderers honour the last, so drop
    every existing one and write a single replacement.
    """
    for pPr in p.findall(f"{W}pPr")[1:]:
        p.remove(pPr)
    pPr = p.find(f"{W}pPr")
    if pPr is None:
        pPr = etree.Element(f"{W}pPr")
        p.insert(0, pPr)
    for jc in pPr.findall(f"{W}jc"):
        pPr.remove(jc)
    jc = etree.Element(f"{W}jc")
    jc.set(f"{W}val", value)
    insert_at = len(pPr)
    for i, child in enumerate(pPr):
        if child.tag[len(W):] in P_PR_POST_JC:
            insert_at = i
            break
    pPr.insert(insert_at, jc)


def preserve_pandoc_cell_jc(tbl):
    """Drop duplicate w:jc added by Quarto's float wrapper, keeping Pandoc's."""
    val_attr = f"{W}val"
    for row in tbl.findall(f"{W}tr"):
        for tc in row.findall(f"{W}tc"):
            for p in tc.findall(f"{W}p"):
                jcs = p.findall(f"{W}pPr/{W}jc")
                if len(jcs) > 1:
                    set_paragraph_jc(p, jcs[0].attrib[val_attr])


def left_justify_first_column(tbl):
    """Left-align the stub column. Cells spanning several grid columns are
    spanner headings, not stub entries, so they keep their own alignment."""
    val_attr = f"{W}val"
    for row in tbl.findall(f"{W}tr"):
        cells = row.findall(f"{W}tc")
        if not cells:
            continue
        tc = cells[0]
        gridSpan = tc.find(f"{W}tcPr/{W}gridSpan")
        if gridSpan is not None and val_attr in gridSpan.attrib and gridSpan.attrib[val_attr] != "1":
            continue
        for p in tc.findall(f"{W}p"):
            set_paragraph_jc(p, "left")


# --------------------------------------------------------------------------
# Float captions, INFORMS / Marketing Science style:
#
#     Table 1. Summary of the respondent-level training corpus
#
# with "Table 1." bold as a unit and the caption text roman, flush left with no
# indent.
# --------------------------------------------------------------------------

# Gap between the bold label (with period) and the caption text.
CAPTION_SEP = " "
CAPTION_SPACE_BEFORE = "240"  # 12pt above, separating it from the body text
CAPTION_SPACE_AFTER = "120"   # 6pt below, holding it against its float
CAPTION_STYLE = "ImageCaption"
CAPTION_STYLES = {"ImageCaption", "TableCaption", "Caption"}

# Longer labels first: "Table W" and "Figure W" must win over "Table" and "Figure".
CAPTION_PREFIX_RE = re.compile(
    r"^[\s ]*(Table W|Figure W|Online Resource|Table|Figure|Fig\.)"
    r"([\s ]*)(\d+(?:\.\d+)?)[\s .:]*",
    re.S,
)


def run_text(r):
    return "".join(t.text or "" for t in r.findall(f"{W}t"))


def set_run_text(r, text):
    ts = r.findall(f"{W}t")
    for extra in ts[1:]:
        r.remove(extra)
    if ts:
        t = ts[0]
    else:
        t = etree.SubElement(r, f"{W}t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text


def is_bold(r):
    return r.find(f"{W}rPr/{W}b") is not None


# Run properties are emitted in CT_RPr order; these follow w:i / w:iCs.
R_PR_POST_I = ["caps", "smallCaps", "strike", "dstrike", "outline", "shadow",
               "emboss", "imprint", "noProof", "snapToGrid", "vanish",
               "webHidden", "color", "spacing", "w", "kern", "position", "sz",
               "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText",
               "vertAlign", "rtl", "cs", "em", "lang", "eastAsianLayout",
               "specVanish", "oMath"]


def set_run_roman(r):
    """Turn italics off explicitly; ImageCaption is an italic style, but
    Springer sets caption text roman."""
    rPr = r.find(f"{W}rPr")
    if rPr is None:
        rPr = etree.Element(f"{W}rPr")
        r.insert(0, rPr)
    for tag in (f"{W}i", f"{W}iCs"):
        el = rPr.find(tag)
        if el is None:
            el = etree.Element(tag)
            insert_at = len(rPr)
            for i, child in enumerate(rPr):
                if child.tag[len(W):] in R_PR_POST_I:
                    insert_at = i
                    break
            rPr.insert(insert_at, el)
        el.set(f"{W}val", "false")


def reset_caption_pPr(p):
    """Replace the caption's paragraph properties with a single, valid w:pPr."""
    style = CAPTION_STYLE
    val_attr = f"{W}val"
    for pPr in p.findall(f"{W}pPr"):
        pStyle = pPr.find(f"{W}pStyle")
        if pStyle is not None and val_attr in pStyle.attrib and pStyle.attrib[val_attr]:
            style = pStyle.attrib[val_attr]
        p.remove(pPr)

    pPr = etree.Element(f"{W}pPr")
    etree.SubElement(pPr, f"{W}pStyle").set(f"{W}val", style)
    etree.SubElement(pPr, f"{W}keepNext")  # never strand a caption from its float
    spacing = etree.SubElement(pPr, f"{W}spacing")
    spacing.set(f"{W}before", CAPTION_SPACE_BEFORE)
    spacing.set(f"{W}after", CAPTION_SPACE_AFTER)
    ind = etree.SubElement(pPr, f"{W}ind")  # flush left, no first-line indent
    ind.set(f"{W}left", "0")
    ind.set(f"{W}firstLine", "0")
    etree.SubElement(pPr, f"{W}jc").set(f"{W}val", "left")
    p.insert(0, pPr)


def is_caption(p):
    val_attr = f"{W}val"
    for pPr in p.findall(f"{W}pPr"):
        pStyle = pPr.find(f"{W}pStyle")
        if pStyle is not None and val_attr in pStyle.attrib and pStyle.attrib[val_attr] in CAPTION_STYLES:
            return True
    return False


def make_label_run(text):
    r = etree.Element(f"{W}r")
    rPr = etree.SubElement(r, f"{W}rPr")
    etree.SubElement(rPr, f"{W}b")
    etree.SubElement(rPr, f"{W}bCs")
    set_run_text(r, text)
    set_run_roman(r)
    return r


def drop_leading_chars(p, runs, count):
    """Consume `count` characters from the head of the run sequence, deleting
    runs that empty out, and return the runs that survive."""
    kept = []
    for r in runs:
        text = run_text(r)
        if count >= len(text):
            count -= len(text)
            p.remove(r)
        else:
            if count:
                set_run_text(r, text[count:])
                count = 0
            kept.append(r)
    return kept


def fix_captions(tree):
    fixed = 0
    for p in tree.iter(f"{W}p"):
        if not is_caption(p):
            continue
        runs = p.findall(f"{W}r")
        if not runs:
            continue
        m = CAPTION_PREFIX_RE.match("".join(run_text(r) for r in runs))
        if m is None:
            continue
        label, gap, number = m.group(1), m.group(2), m.group(3)
        # "Table 1" is spaced, the appendix floats' "Table W13" is not; keep
        # whichever the source used, but make the space non-breaking.
        sep = " " if gap else ""

        anchor = list(p).index(runs[0])
        kept = drop_leading_chars(p, runs, m.end())
        p.insert(anchor, make_label_run(f"{label}{sep}{number}."))
        if kept:
            set_run_text(kept[0], CAPTION_SEP + run_text(kept[0]))
        for r in kept:
            if r.find(f"{W}rPr/{W}i") is None:  # keep deliberate emphasis
                set_run_roman(r)
        reset_caption_pPr(p)
        fixed += 1
    return fixed


# --------------------------------------------------------------------------
# Equation numbers, Marketing Science style: "numbers should be given in
# parentheses, flush with the right margin of the page."
#
# Quarto writes "(1)" inside the display equation after a \quad\quad gap, so
# Word centres equation and number together. Each numbered equation paragraph
# becomes a borderless one-row, two-cell table: the display equation centred in
# the wide left cell and "(n)" flush right in a narrow right cell. The equation
# keeps display size (a tab-stop layout would make it inline). There is no
# matching empty cell on the left: the longest equations (4, 5) are ~6" wide,
# so symmetric side cells would clip them; the equation sits ~0.2" left of
# true centre instead.
# The paragraph's cross-reference bookmark moves onto the number.
# --------------------------------------------------------------------------

M_URI = "http://schemas.openxmlformats.org/officeDocument/2006/math"
M = "{%s}" % M_URI
EQ_BOOKMARK_PREFIX = "eq-"
EQ_NUMBER_CELL = 576  # twips (0.4") for the number cell


def m_run_text(r):
    return "".join(t.text or "" for t in r.findall(f"{M}t"))


EMU_PER_TWIP = 635
FIGURE_CAPTION_RESERVE = 1728  # twips (1.2") reserved for caption and spacing


def section_dimensions(sectPr):
    """Usable (text_width, text_height) in twips for one w:sectPr."""
    pgSz = sectPr.find(f"{W}pgSz")
    pgMar = sectPr.find(f"{W}pgMar")
    if pgSz is None or pgMar is None:
        raise ValueError("Section without w:pgSz/w:pgMar; cannot compute usable dimensions.")
    text_width = (
        int(pgSz.attrib[f"{W}w"])
        - int(pgMar.attrib[f"{W}left"])
        - int(pgMar.attrib[f"{W}right"])
    )
    text_height = (
        int(pgSz.attrib[f"{W}h"])
        - int(pgMar.attrib[f"{W}top"])
        - int(pgMar.attrib[f"{W}bottom"])
    )
    return text_width, text_height


def normalize_sections(tree):
    """Align Quarto's landscape/preceding w:sectPr blocks with the template page size and margins."""
    body = tree.find(f"{W}body")
    if body is None:
        raise ValueError("Document has no w:body element.")
    base_sect = body.find(f"{W}sectPr")
    if base_sect is None:
        raise ValueError("Document body has no trailing w:sectPr.")
    base_pgSz = base_sect.find(f"{W}pgSz")
    base_pgMar = base_sect.find(f"{W}pgMar")
    if base_pgSz is None or base_pgMar is None:
        raise ValueError("Body w:sectPr lacks w:pgSz or w:pgMar.")

    w_attr = f"{W}w"
    h_attr = f"{W}h"
    orient_attr = f"{W}orient"
    short_side = min(int(base_pgSz.attrib[w_attr]), int(base_pgSz.attrib[h_attr]))
    long_side = max(int(base_pgSz.attrib[w_attr]), int(base_pgSz.attrib[h_attr]))

    normalized = 0
    for sectPr in tree.iter(f"{W}sectPr"):
        if sectPr is base_sect:
            continue
        pgSz = sectPr.find(f"{W}pgSz")
        pgMar = sectPr.find(f"{W}pgMar")
        changed = False
        if pgSz is None:
            pgSz = copy.deepcopy(base_pgSz)
            insert_at = 0
            for i, child in enumerate(sectPr):
                if child.tag in SECT_PR_REF_TAGS:
                    insert_at = i + 1
                else:
                    break
            sectPr.insert(insert_at, pgSz)
            changed = True
        elif orient_attr in pgSz.attrib and pgSz.attrib[orient_attr] == "landscape":
            if int(pgSz.attrib[w_attr]) != long_side or int(pgSz.attrib[h_attr]) != short_side:
                pgSz.set(w_attr, str(long_side))
                pgSz.set(h_attr, str(short_side))
                changed = True
        if pgMar is None:
            pgSz_idx = list(sectPr).index(pgSz)
            sectPr.insert(pgSz_idx + 1, copy.deepcopy(base_pgMar))
            changed = True
        if changed:
            normalized += 1
    return normalized


def build_section_dims(tree):
    """Map each direct child of w:body to its enclosing section's (width, height) in twips."""
    body = tree.find(f"{W}body")
    if body is None:
        raise ValueError("Document has no w:body element.")
    final_sect = body.find(f"{W}sectPr")
    if final_sect is None:
        raise ValueError("Document body has no trailing w:sectPr.")

    dims_by_child = {}
    pending = []
    for child in body:
        if child.tag == f"{W}sectPr":
            continue
        pending.append(child)
        sectPr = child.find(f"{W}pPr/{W}sectPr")
        if sectPr is not None:
            dims = section_dimensions(sectPr)
            for el in pending:
                dims_by_child[el] = dims
            pending = []
    final_dims = section_dimensions(final_sect)
    for el in pending:
        dims_by_child[el] = final_dims
    return dims_by_child


def element_section_dims(el, dims_by_child):
    """Return (text_width, text_height) in twips for any element inside w:body."""
    cur = el
    while cur is not None:
        if cur in dims_by_child:
            return dims_by_child[cur]
        cur = cur.getparent()
    raise ValueError(f"Element {el.tag} is not inside w:body.")


def set_row_cant_split(row):
    """Mark a w:tr as "do not break across pages" (w:trPr/w:cantSplit), creating w:trPr if needed."""
    trPr = row.find(f"{W}trPr")
    if trPr is None:
        trPr = etree.Element(f"{W}trPr")
        # Schema order inside w:tr: optional w:tblPrEx, then w:trPr, then the cells.
        insert_at = 1 if row.find(f"{W}tblPrEx") is not None else 0
        row.insert(insert_at, trPr)
    if trPr.find(f"{W}cantSplit") is not None:
        return
    # Schema order inside w:trPr puts these after w:cantSplit; insert before the first one present.
    after_cant_split = {f"{W}{name}" for name in (
        "trHeight", "tblHeader", "tblCellSpacing", "jc", "hidden", "ins", "del", "trPrChange")}
    cant_split = etree.Element(f"{W}cantSplit")
    for index, setting in enumerate(trPr):
        if setting.tag in after_cant_split:
            trPr.insert(index, cant_split)
            return
    trPr.append(cant_split)


def set_paragraph_keep_next(paragraph):
    """Mark a w:p "keep with next" (w:pPr/w:keepNext), creating w:pPr if needed."""
    pPr = paragraph.find(f"{W}pPr")
    if pPr is None:
        pPr = etree.Element(f"{W}pPr")
        paragraph.insert(0, pPr)
    if pPr.find(f"{W}keepNext") is not None:
        return
    # Schema order inside w:pPr: w:pStyle first, then w:keepNext.
    insert_at = 1 if pPr.find(f"{W}pStyle") is not None else 0
    pPr.insert(insert_at, etree.Element(f"{W}keepNext"))


def unwrap_table_wrapper(wrapper, dims_by_child):
    """Replace Quarto's 1-cell float wrapper around a table with its contents (caption, table, note).

    The wrapper's single row cannot break across pages, so the journal's Aspose docx-to-PDF converter
    clips a table taller than a page (Word splits it anyway). Word also ignores repeated header rows
    in a nested table. As top-level body elements, a table taller than a page breaks between rows
    and repeats its header rows; keep_table_on_page() keeps a shorter one on a single page.

    Side effects: moves the cell's children into w:body in place of the wrapper, marks every row of
    the table "do not break across pages", and registers the moved elements in dims_by_child.
    """
    cells = wrapper.findall(f"{W}tr/{W}tc")
    if len(cells) != 1:
        raise ValueError(f"Expected a 1-cell table wrapper, found {len(cells)} cells.")
    cell = cells[0]
    inner_tables = cell.findall(f"{W}tbl")
    if len(inner_tables) != 1:
        raise ValueError(f"Expected exactly one table inside the wrapper, found {len(inner_tables)}.")
    if cell.find(f".//{WP}inline") is not None:
        raise ValueError("Table wrapper also holds a figure; unwrapping would change the figure's layout.")

    # Keep each row whole; keep_table_on_page() later decides which rows stay with the next one.
    for row in inner_tables[0].findall(f"{W}tr"):
        set_row_cant_split(row)

    # Move every cell child except the cell's own properties into the body, in place of the wrapper.
    section_dims = dims_by_child[wrapper]
    contents = [child for child in cell if child.tag != f"{W}tcPr"]
    body = wrapper.getparent()
    position = body.index(wrapper)
    for offset, element in enumerate(contents):
        body.insert(position + offset, element)
        dims_by_child[element] = section_dims
    body.remove(wrapper)
    del dims_by_child[wrapper]


def fix_float_containers_and_figures(tree, dims_by_child):
    """Unwrap Quarto's 1-cell float wrappers around tables; widen the figure wrappers to section width
    and fit figures to their container."""
    body = tree.find(f"{W}body")
    val_attr = f"{W}val"
    w_attr = f"{W}w"
    type_attr = f"{W}type"
    unwrapped_tables = 0
    widened_wrappers = 0
    resized_figures = 0

    # Iterate over a copy: unwrapping a table replaces body children.
    for child in list(body):
        if child.tag != f"{W}tbl":
            continue
        tblPr = child.find(f"{W}tblPr")
        tblStyle = tblPr.find(f"{W}tblStyle") if tblPr is not None else None
        if tblStyle is None or val_attr not in tblStyle.attrib or tblStyle.attrib[val_attr] != "Table":
            continue
        grid = child.find(f"{W}tblGrid")
        cols = grid.findall(f"{W}gridCol") if grid is not None else []
        if len(cols) != 1:
            continue
        tblW = tblPr.find(f"{W}tblW")
        if tblW is None or type_attr not in tblW.attrib or tblW.attrib[type_attr] != "pct" or tblW.attrib[w_attr] != "5000":
            continue

        # Tables leave their wrapper; only figures keep it (and its unbreakable row).
        if child.find(f"{W}tr/{W}tc/{W}tbl") is not None:
            unwrap_table_wrapper(child, dims_by_child)
            unwrapped_tables += 1
            continue

        text_width, text_height = dims_by_child[child]
        tblW.set(w_attr, str(text_width))
        tblW.set(type_attr, "dxa")
        cols[0].set(w_attr, str(text_width))
        for tc in child.findall(f"{W}tr/{W}tc"):
            tcPr = ensure_tc_pr(tc)
            tcW = tcPr.find(f"{W}tcW")
            if tcW is None:
                tcW = etree.Element(f"{W}tcW")
                insert_at = 1 if tcPr.find(f"{W}cnfStyle") is not None else 0
                tcPr.insert(insert_at, tcW)
            tcW.set(w_attr, str(text_width))
            tcW.set(type_attr, "dxa")
        # Keep the caption and its figure on one page: Word may otherwise break the wrapper's single row
        # at a page boundary. Figures are scaled below to fit a page, so the row never exceeds one.
        for row in child.findall(f"{W}tr"):
            set_row_cant_split(row)
        widened_wrappers += 1

        inner_width_emu = (text_width - 2 * WRAPPER_CELL_MARGIN) * EMU_PER_TWIP
        max_height_emu = (text_height - FIGURE_CAPTION_RESERVE) * EMU_PER_TWIP
        for inline in child.findall(f".//{WP}inline"):
            extent = inline.find(f"{WP}extent")
            a_ext = inline.find(f".//{A}xfrm/{A}ext")
            if extent is None or a_ext is None:
                raise ValueError("Figure wp:inline is missing wp:extent or a:xfrm/a:ext.")
            cx = int(extent.attrib["cx"])
            cy = int(extent.attrib["cy"])
            if cx <= 0 or cy <= 0:
                raise ValueError(f"Invalid image extent ({cx}, {cy}).")
            scale = min(inner_width_emu / cx, max_height_emu / cy)
            new_cx = int(round(cx * scale))
            new_cy = int(round(cy * scale))
            extent.set("cx", str(new_cx))
            extent.set("cy", str(new_cy))
            a_ext.set("cx", str(new_cx))
            a_ext.set("cy", str(new_cy))
            resized_figures += 1

    return unwrapped_tables, widened_wrappers, resized_figures


def split_equation_number(omath):
    """Remove the trailing gap and "(n)" runs from an m:oMath; return "n"."""
    tail = list(omath)[-3:]
    if len(tail) != 3 or any(c.tag != f"{M}r" for c in tail):
        raise ValueError("Numbered equation does not end in m:r runs '(' n ')'.")
    opening, number, closing = (m_run_text(c) for c in tail)
    if opening != "(" or closing != ")" or not number.isdigit():
        raise ValueError(f"Expected equation to end in '(n)', got {opening!r}{number!r}{closing!r}.")
    for c in tail:
        omath.remove(c)
    # Drop the whitespace gap Quarto puts before the number.
    while len(omath) and omath[-1].tag == f"{M}r" and not m_run_text(omath[-1]).strip():
        omath.remove(omath[-1])
    if not len(omath):
        raise ValueError("Numbered equation has no math left after removing its number.")
    return number


def equation_cell(width, paragraph):
    tc = etree.Element(f"{W}tc")
    tcPr = etree.SubElement(tc, f"{W}tcPr")
    tcW = etree.SubElement(tcPr, f"{W}tcW")
    tcW.set(f"{W}w", str(width))
    tcW.set(f"{W}type", "dxa")
    etree.SubElement(tcPr, f"{W}vAlign").set(f"{W}val", "center")
    tc.append(paragraph)
    return tc


def equation_paragraph(jc, style):
    p = etree.Element(f"{W}p")
    pPr = etree.SubElement(p, f"{W}pPr")
    etree.SubElement(pPr, f"{W}pStyle").set(f"{W}val", style)
    spacing = etree.SubElement(pPr, f"{W}spacing")
    spacing.set(f"{W}before", "0")
    spacing.set(f"{W}after", "0")
    ind = etree.SubElement(pPr, f"{W}ind")
    ind.set(f"{W}left", "0")
    ind.set(f"{W}right", "0")
    ind.set(f"{W}firstLine", "0")
    etree.SubElement(pPr, f"{W}jc").set(f"{W}val", jc)
    return p


def equation_table(text_width):
    tbl = etree.Element(f"{W}tbl")
    tblPr = etree.SubElement(tbl, f"{W}tblPr")
    tblW = etree.SubElement(tblPr, f"{W}tblW")
    tblW.set(f"{W}w", str(text_width))
    tblW.set(f"{W}type", "dxa")
    etree.SubElement(tblPr, f"{W}jc").set(f"{W}val", "center")
    borders = etree.SubElement(tblPr, f"{W}tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        etree.SubElement(borders, f"{W}{side}").set(f"{W}val", "nil")
    etree.SubElement(tblPr, f"{W}tblLayout").set(f"{W}type", "fixed")
    mar = etree.SubElement(tblPr, f"{W}tblCellMar")
    for side in ("left", "right"):
        el = etree.SubElement(mar, f"{W}{side}")
        el.set(f"{W}w", "0")
        el.set(f"{W}type", "dxa")
    grid = etree.SubElement(tbl, f"{W}tblGrid")
    middle = text_width - EQ_NUMBER_CELL
    for w in (middle, EQ_NUMBER_CELL):
        etree.SubElement(grid, f"{W}gridCol").set(f"{W}w", str(w))
    return tbl, middle


def fix_equation_numbers(tree, dims_by_child):
    expected = {
        b.attrib[f"{W}name"] for b in tree.iter(f"{W}bookmarkStart")
        if b.attrib[f"{W}name"].startswith(EQ_BOOKMARK_PREFIX)
    }
    fixed = set()
    for p in list(tree.iter(f"{W}p")):
        starts = [b for b in p.findall(f"{W}bookmarkStart")
                  if b.attrib[f"{W}name"].startswith(EQ_BOOKMARK_PREFIX)]
        if not starts:
            continue
        if len(starts) != 1:
            raise ValueError(f"Paragraph holds several equation bookmarks: "
                             f"{[b.attrib[f'{W}name'] for b in starts]}.")
        start = starts[0]
        name = start.attrib[f"{W}name"]
        bid = start.attrib[f"{W}id"]
        ends = [e for e in p.findall(f"{W}bookmarkEnd") if e.attrib[f"{W}id"] == bid]
        paras = p.findall(f"{M}oMathPara")
        if len(ends) != 1 or len(paras) != 1:
            raise ValueError(f"Equation {name}: expected one m:oMathPara and one bookmarkEnd.")
        omaths = paras[0].findall(f"{M}oMath")
        if len(omaths) != 1:
            raise ValueError(f"Equation {name}: expected one m:oMath, got {len(omaths)}.")
        number = split_equation_number(omaths[0])

        pStyle = p.find(f"{W}pPr/{W}pStyle")
        style = pStyle.attrib[f"{W}val"] if pStyle is not None else "BodyText"

        text_width, _ = element_section_dims(p, dims_by_child)
        tbl, middle = equation_table(text_width)
        tr = etree.SubElement(tbl, f"{W}tr")
        etree.SubElement(etree.SubElement(tr, f"{W}trPr"), f"{W}cantSplit")

        eq_p = equation_paragraph("center", style)
        eq_p.append(paras[0])  # moves the m:oMathPara out of the old paragraph
        tr.append(equation_cell(middle, eq_p))

        num_p = equation_paragraph("right", style)
        num_p.append(start)
        r = etree.SubElement(num_p, f"{W}r")
        set_run_text(r, f"({number})")
        num_p.append(ends[0])
        tr.append(equation_cell(EQ_NUMBER_CELL, num_p))

        # LibreOffice re-saves add empty runs (<w:r><w:rPr/></w:r>) next to the math; drop them.
        for run in p.findall(f"{W}r"):
            if all(child.tag == f"{W}rPr" for child in run):
                p.remove(run)
        if len(p) and any(c.tag != f"{W}pPr" for c in p):
            raise ValueError(f"Equation {name}: unexpected content left in its paragraph.")
        p.getparent().replace(p, tbl)
        fixed.add(name)
    if fixed != expected:
        raise ValueError(f"Equation bookmarks not converted: {sorted(expected - fixed)}.")
    return len(fixed)


# --------------------------------------------------------------------------
# Table column widths
#
# Pandoc sizes docx columns from the dash counts in the markdown separator row,
# i.e. from character counts, so long headers ("Observations", "Respondents")
# and numbers ("1,121,477") get broken mid-word. Re-size every APATable from
# real Times New Roman metrics: each column gets at least its widest
# unbreakable word (split at spaces and after hyphens, where Word may break),
# and the remaining width goes to columns in proportion to how much more they
# would need to sit on one line. A table that cannot fit without breaking a
# word raises instead of silently overflowing.
# --------------------------------------------------------------------------

TABLE_FONT_FILES = {
    False: "/usr/share/fonts/TTF/Times.TTF",
    True: "/usr/share/fonts/TTF/Timesbd.TTF",
}
TABLE_FONT_PT = 11          # Compact style, ms_template.docx
TABLE_CELL_MARGIN = 57      # APATable left/right cell margin, twips
TABLE_WIDTH_SLACK = 40      # twips per column, guards against rounding/kerning
WRAPPER_CELL_MARGIN = 108   # "Table" style cell margin of Quarto's float wrapper
_table_fonts = {}


def table_font(bold):
    if bold not in _table_fonts:
        from PIL import ImageFont
        # Size in tenths of a point keeps sub-point precision in getlength().
        _table_fonts[bold] = ImageFont.truetype(TABLE_FONT_FILES[bold], TABLE_FONT_PT * 10)
    return _table_fonts[bold]


def text_twips(text, bold):
    # getlength() is in pixels at size TABLE_FONT_PT*10; 1 pt = 20 twips.
    return table_font(bold).getlength(text) / 10 * 20


def cell_runs(tc):
    """(text, bold) per paragraph of a cell."""
    out = []
    for p in tc.findall(f"{W}p"):
        runs = p.findall(f".//{W}r")
        text = "".join(run_text(r) for r in runs)
        bold = bool(runs) and all(r.find(f"{W}rPr/{W}b") is not None for r in runs)
        out.append((text, bold))
    return out


TABLE_LINE_PITCH = round(TABLE_FONT_PT * 1.15 * 20)  # single-spaced Times line, twips
TABLE_PARAGRAPH_SPACING = 2 * 36  # Compact style: 36 twips before and after each paragraph
TABLE_CELL_VERTICAL_MARGIN = 2 * 100  # APATable top and bottom cell margins, twips


def wrapped_line_count(text, bold, width):
    """Lines a cell paragraph takes when Word wraps it at spaces and after hyphens within `width` twips."""
    lines = 1
    line_width = 0.0
    for word in re.split(r"\s+", text.strip()):
        if not word:
            continue
        word_width = text_twips(word, bold)
        space_width = text_twips(" ", bold) if line_width else 0.0
        if line_width and line_width + space_width + word_width > width:
            lines += 1
            line_width = word_width
        else:
            line_width += space_width + word_width
    return lines


def estimated_table_height(tbl):
    """Estimate a table's rendered height in twips from its fitted column widths and real font metrics."""
    col_widths = [int(col.attrib[f"{W}w"]) for col in tbl.find(f"{W}tblGrid").findall(f"{W}gridCol")]
    height = 0
    for row in tbl.findall(f"{W}tr"):
        row_height = 0
        k = 0
        for tc in row.findall(f"{W}tc"):
            span = cell_grid_span(tc)
            text_width = sum(col_widths[k : k + span]) - 2 * TABLE_CELL_MARGIN
            paragraphs = cell_runs(tc)
            lines = sum(wrapped_line_count(text, bold, text_width) for text, bold in paragraphs)
            cell_height = (lines * TABLE_LINE_PITCH + len(paragraphs) * TABLE_PARAGRAPH_SPACING
                           + TABLE_CELL_VERTICAL_MARGIN)
            row_height = max(row_height, cell_height)
            k += span
        height += row_height
    return height


def is_group_label_row(row, column_count):
    """A row holding one cell that spans every column, e.g. the italic "KEV-9B" panel label."""
    cells = row.findall(f"{W}tc")
    return len(cells) == 1 and cell_grid_span(cells[0]) == column_count


def keep_table_on_page(tbl, text_height):
    """Choose which rows of a body-level table stay on the same page as the next row.

    A table that fits on a page (with room for its caption) has every row but the last kept with the
    next, so it moves to the next page whole. A taller table must break: only its header rows, its
    first body row and every group label stay with the next row, so neither the caption and header
    nor a panel label is left alone at the foot of a page, and the table starts right after the text.
    Returns True when the whole table is kept on one page.
    """
    rows = tbl.findall(f"{W}tr")
    if estimated_table_height(tbl) <= text_height - FIGURE_CAPTION_RESERVE:
        kept_rows = rows[:-1]
        whole = True
    else:
        column_count = len(tbl.find(f"{W}tblGrid").findall(f"{W}gridCol"))
        header_rows = [row for row in rows if is_header_row(row)]
        body_rows = rows[len(header_rows):]
        if not body_rows:
            raise ValueError("Table taller than a page has no body rows.")
        group_labels = [row for row in body_rows[:-1] if is_group_label_row(row, column_count)]
        kept_rows = header_rows + [body_rows[0]] + group_labels
        whole = False
    for row in kept_rows:
        for paragraph in row.findall(f"{W}tc/{W}p"):
            set_paragraph_keep_next(paragraph)
    return whole


def unbreakable_pieces(text):
    return [t for t in re.split(r"\s+|(?<=-)", text) if t]


def fit_table_columns(tbl, available):
    grid = tbl.find(f"{W}tblGrid")
    cols = grid.findall(f"{W}gridCol")
    n = len(cols)
    pad = 2 * TABLE_CELL_MARGIN + TABLE_WIDTH_SLACK
    min_w = [float(pad)] * n
    one_line = [float(pad)] * n
    spanners = []
    for row in tbl.findall(f"{W}tr"):
        k = 0
        for tc in row.findall(f"{W}tc"):
            span = cell_grid_span(tc)
            if k + span > n:
                raise ValueError(f"APATable row overflows {n} grid columns at {k + span}.")
            if not is_vmerge_continue(tc):
                raw_min = 0.0
                raw_one = 0.0
                for text, bold in cell_runs(tc):
                    for piece in unbreakable_pieces(text):
                        raw_min = max(raw_min, text_twips(piece, bold))
                    raw_one = max(raw_one, text_twips(text.strip(), bold))
                if span == 1:
                    min_w[k] = max(min_w[k], raw_min + pad)
                    one_line[k] = max(one_line[k], raw_one + pad)
                else:
                    spanners.append((k, span, raw_min + pad, raw_one + pad))
            k += span
        if k != n:
            raise ValueError(f"APATable row spans {k} grid columns, expected {n}.")

    for k, span, span_min, span_one in spanners:
        cur_min = sum(min_w[k : k + span])
        if span_min > cur_min:
            deficit = span_min - cur_min
            for j in range(k, k + span):
                min_w[j] += deficit * min_w[j] / cur_min
                one_line[j] = max(one_line[j], min_w[j])
        cur_one = sum(one_line[k : k + span])
        if span_one > cur_one:
            deficit = span_one - cur_one
            for j in range(k, k + span):
                one_line[j] += deficit * one_line[j] / cur_one

    if sum(min_w) > available:
        raise ValueError(f"APATable needs {sum(min_w):.0f} twips without breaking words; "
                         f"only {available} available.")
    if sum(one_line) <= available:
        # Everything fits on one line: share the spare width in proportion.
        widths = [w * available / sum(one_line) for w in one_line]
    else:
        spare = available - sum(min_w)
        want = [o - m for o, m in zip(one_line, min_w)]
        widths = [m + spare * w / sum(want) for m, w in zip(min_w, want)]
    widths = [int(w) for w in widths]
    widths[-1] += available - sum(widths)
    for col, w in zip(cols, widths):
        col.set(f"{W}w", str(w))
    for row in tbl.findall(f"{W}tr"):
        k = 0
        for tc in row.findall(f"{W}tc"):
            span = cell_grid_span(tc)
            w = sum(widths[k : k + span])
            tcPr = ensure_tc_pr(tc)
            tcW = tcPr.find(f"{W}tcW")
            if tcW is None:
                tcW = etree.Element(f"{W}tcW")
                insert_at = 1 if tcPr.find(f"{W}cnfStyle") is not None else 0
                tcPr.insert(insert_at, tcW)
            tcW.set(f"{W}w", str(w))
            tcW.set(f"{W}type", "dxa")
            k += span


def table_available_width(tbl, text_width):
    """Width the table fills: the text block, or Quarto's wrapper cell inside it."""
    parent = tbl.getparent()
    if parent.tag == f"{W}body":
        return text_width
    if parent.tag != f"{W}tc":
        raise ValueError(f"APATable inside unexpected element {parent.tag}.")
    wrapper = parent.getparent().getparent()
    if len(wrapper.find(f"{W}tblGrid").findall(f"{W}gridCol")) != 1:
        raise ValueError("APATable wrapper is not a one-cell float table.")
    return text_width - 2 * WRAPPER_CELL_MARGIN


FALSE_VALUES = {"false", "off", "0"}


def is_header_row(row):
    tblHeader = row.find(f"{W}trPr/{W}tblHeader")
    if tblHeader is None:
        return False
    val_attr = f"{W}val"
    if val_attr not in tblHeader.attrib:
        return True
    return tblHeader.attrib[val_attr].lower() not in FALSE_VALUES


# --------------------------------------------------------------------------
# Page numbers
#
# Quarto/pandoc emits no header or footer part, and the reference doc has none
# either, so the output has no page numbers. Add a footer part holding a PAGE
# field and point every section at it.
# --------------------------------------------------------------------------

R_URI = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
R = "{%s}" % R_URI
PKG_REL_URI = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_URI = "http://schemas.openxmlformats.org/package/2006/content-types"

FOOTER_PART = "word/footer-pagenum.xml"
FOOTER_REL_TYPE = f"{R_URI}/footer"
FOOTER_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"
)

# Where the number sits: "center" (Springer/JBE house style) or "right" (APA 7).
PAGE_NUMBER_ALIGN = "center"
# Distance from the page edge to the footer, in twips (720 = 0.5").
FOOTER_MARGIN = "720"

FOOTER_XML = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_URI}">
  <w:p>
    <w:pPr><w:pStyle w:val="Footer"/><w:jc w:val="{PAGE_NUMBER_ALIGN}"/></w:pPr>
    <w:r><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:t>1</w:t></w:r>
    <w:r><w:fldChar w:fldCharType="end"/></w:r>
  </w:p>
</w:ftr>
""".encode("utf-8")

# Per CT_SectPr, header/footer references come before everything else.
SECT_PR_REF_TAGS = {f"{W}headerReference", f"{W}footerReference"}


def serialize(tree):
    return etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)


def next_rel_id(rels_tree):
    used = set()
    for rel in rels_tree:
        rid = rel.attrib["Id"]
        if rid.startswith("rId") and rid[3:].isdigit():
            used.add(int(rid[3:]))
    return "rId%d" % (max(used, default=0) + 1)


def add_footer_relationship(rels_bytes):
    tree = etree.fromstring(rels_bytes)
    for rel in tree:
        if rel.attrib["Target"] == FOOTER_PART.split("/", 1)[1]:
            return rels_bytes, rel.attrib["Id"]
    rid = next_rel_id(tree)
    etree.SubElement(
        tree,
        f"{{{PKG_REL_URI}}}Relationship",
        Id=rid,
        Type=FOOTER_REL_TYPE,
        Target=FOOTER_PART.split("/", 1)[1],
    )
    return serialize(tree), rid


def add_footer_content_type(ct_bytes):
    tree = etree.fromstring(ct_bytes)
    part = "/" + FOOTER_PART
    for child in tree:
        if "PartName" in child.attrib and child.attrib["PartName"] == part:
            return ct_bytes
    etree.SubElement(
        tree,
        f"{{{CT_URI}}}Override",
        PartName=part,
        ContentType=FOOTER_CONTENT_TYPE,
    )
    return serialize(tree)


DC_URI = "http://purl.org/dc/elements/1.1/"
CP_URI = "http://schemas.openxmlformats.org/package/core-properties"
CP_URI_2006 = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"


def strip_author_metadata(core_bytes):
    tree = etree.fromstring(core_bytes)
    for tag in (
        f"{{{DC_URI}}}creator",
        f"{{{CP_URI}}}lastModifiedBy",
        f"{{{CP_URI_2006}}}lastModifiedBy",
    ):
        for el in tree.findall(tag):
            el.text = ""
    return serialize(tree)


def reference_footer(tree, rid):
    """Point every section at the footer part and give it room to breathe."""
    sections = 0
    type_attr = f"{W}type"
    footer_attr = f"{W}footer"
    for sectPr in tree.iter(f"{W}sectPr"):
        existing = [
            el for el in sectPr.findall(f"{W}footerReference")
            if type_attr not in el.attrib or el.attrib[type_attr] == "default"
        ]
        if existing:
            for el in existing:
                el.set(f"{R}id", rid)
        else:
            ref = etree.Element(f"{W}footerReference")
            ref.set(type_attr, "default")
            ref.set(f"{R}id", rid)
            insert_at = 0
            for i, child in enumerate(sectPr):
                if child.tag in SECT_PR_REF_TAGS:
                    insert_at = i + 1
                else:
                    break
            sectPr.insert(insert_at, ref)
        pgMar = sectPr.find(f"{W}pgMar")
        if pgMar is not None and (footer_attr not in pgMar.attrib or pgMar.attrib[footer_attr] in ("0", "")):
            pgMar.set(footer_attr, FOOTER_MARGIN)
        sections += 1
    return sections


def fix_document_xml(xml_bytes, footer_rid):
    tree = etree.fromstring(xml_bytes)
    # lxml needs the r: prefix declared on the root to serialize w:footerReference.
    etree.register_namespace("r", R_URI)
    normalized_sections = normalize_sections(tree)
    dims_by_child = build_section_dims(tree)
    unwrapped_tables, wrappers, figures = fix_float_containers_and_figures(tree, dims_by_child)
    tables = tree.findall(f".//{W}tbl")
    fixed = 0
    tables_kept_whole = 0
    tables_breaking = 0
    val_attr = f"{W}val"
    for tbl in tables:
        tblStyle = tbl.find(f"{W}tblPr/{W}tblStyle")
        if tblStyle is None or val_attr not in tblStyle.attrib or tblStyle.attrib[val_attr] != "APATable":
            continue
        rows = tbl.findall(f"{W}tr")
        if not rows:
            continue
        header_rows = [r for r in rows if is_header_row(r)]
        if not header_rows:
            header_rows = [rows[0]]
        has_merges = len(header_rows) > 1 or any(
            tc.find(f"{W}tcPr/{W}vMerge") is not None or cell_grid_span(tc) > 1
            for r in rows for tc in r.findall(f"{W}tc")
        )
        add_row_border(header_rows[0], "top")
        for hr in header_rows[:-1]:
            hcells = hr.findall(f"{W}tc")
            for idx_c, tc in enumerate(hcells):
                tcBorders = ensure_tc_borders(ensure_tc_pr(tc))
                if cell_grid_span(tc) > 1 and not is_vmerge_continue(tc):
                    set_border_side(tcBorders, "bottom", SPANNER_BORDER_ATTRS)
                    if idx_c > 0 and cell_grid_span(hcells[idx_c - 1]) > 1:
                        set_border_side(tcBorders, "left", WHITE_GAP_BORDER_ATTRS)
                    if idx_c + 1 < len(hcells) and cell_grid_span(hcells[idx_c + 1]) > 1:
                        set_border_side(tcBorders, "right", WHITE_GAP_BORDER_ATTRS)
                else:
                    set_border_side(tcBorders, "bottom", NIL_BORDER_ATTRS)
        add_row_border(header_rows[-1], "bottom")
        add_row_border(rows[-1], "bottom")
        if has_merges:
            for hr in header_rows:
                for tc in hr.findall(f"{W}tc"):
                    set_cell_valign(tc, "bottom")
            for br in rows[len(header_rows):]:
                for tc in br.findall(f"{W}tc"):
                    set_cell_valign(tc, "top")
            preserve_pandoc_cell_jc(tbl)
        left_justify_first_column(tbl)
        section_width, section_height = element_section_dims(tbl, dims_by_child)
        fit_table_columns(tbl, table_available_width(tbl, section_width))
        if tbl.getparent().tag == f"{W}body":
            if keep_table_on_page(tbl, section_height):
                tables_kept_whole += 1
            else:
                tables_breaking += 1
        fixed += 1
    captions = fix_captions(tree)
    equations = fix_equation_numbers(tree, dims_by_child)
    sections = reference_footer(tree, footer_rid)
    return (serialize(tree), fixed, captions, equations, sections, normalized_sections,
            unwrapped_tables, tables_kept_whole, tables_breaking, wrappers, figures)


def main():
    docx_path = sys.argv[1] if len(sys.argv) > 1 else "manuscript.docx"
    # Leave the Quarto output untouched; write a sibling with a "_" suffix.
    src = pathlib.Path(docx_path)
    out_path = src.with_name(src.stem + "_" + src.suffix)

    rels_name = "word/_rels/document.xml.rels"
    ct_name = "[Content_Types].xml"
    core_name = "docProps/core.xml"

    with zipfile.ZipFile(docx_path, "r") as zin:
        names = set(zin.namelist())
        new_rels, footer_rid = add_footer_relationship(zin.read(rels_name))
        new_ct = add_footer_content_type(zin.read(ct_name))
        (
            new_document,
            fixed,
            captions,
            equations,
            sections,
            normalized_sections,
            unwrapped_tables,
            tables_kept_whole,
            tables_breaking,
            wrappers,
            figures,
        ) = fix_document_xml(zin.read("word/document.xml"), footer_rid)
        replacements = {
            "word/document.xml": new_document,
            rels_name: new_rels,
            ct_name: new_ct,
            FOOTER_PART: FOOTER_XML,
        }
        if core_name in names:
            replacements[core_name] = strip_author_metadata(zin.read(core_name))

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
            written = set()
            for item in zin.infolist():
                if item.filename in replacements:
                    zout.writestr(item, replacements[item.filename])
                else:
                    zout.writestr(item, zin.read(item.filename))
                written.add(item.filename)
            for name, data in replacements.items():
                if name not in written:
                    zout.writestr(name, data)

    if normalized_sections:
        print(f"Normalized {normalized_sections} landscape/preceding section(s) to template page size and margins.")
    print(f"Unwrapped {unwrapped_tables} table(s) from their float wrapper: {tables_kept_whole} fit on a page "
          f"and are kept whole, {tables_breaking} are taller and break between rows.")
    print(f"Widened {wrappers} float wrapper container(s) and sized {figures} figure(s) to fit.")
    print(f"Baked borders, left-aligned stub column and fitted column widths in {fixed} "
          f"APATable table(s).")
    print(f"Reformatted {captions} float caption(s) to INFORMS style.")
    print(f"Set {equations} equation number(s) flush right.")
    print(f"Added a {PAGE_NUMBER_ALIGN}ed page-number footer to {sections} section(s).")
    print(f"Wrote {out_path}.")


if __name__ == "__main__":
    main()
