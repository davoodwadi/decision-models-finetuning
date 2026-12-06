"""Split the rendered manuscript docx into the main manuscript and the Web Appendix.

Usage:
    python quarto-files/split-docx.py <input.docx> <main_out.docx> <appendix_out.docx>

The split point is the level-1 heading whose text is exactly "Web Appendix". Everything before it
(title, abstract, sections, References) goes to the main manuscript; the heading and everything after it go
to the Web Appendix. Both files keep the document's final section properties (page size, margins, footer).

Cleanups so that each file stands on its own:
  * bookmarks whose start and end land in different files are dropped (the whole-document bookmark Quarto adds);
  * internal hyperlinks whose target bookmark is now in the other file are unwrapped to plain text, so the
    cross-reference text ("Web Appendix E", "Table W3") stays but no longer points at a missing target;
  * images, charts and other relationships no longer referenced by the body are removed from the package.

Run it on the output of fix-docx.py, i.e. after equation numbers, tables and footers are fixed.
"""

from __future__ import annotations

import copy
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
CT = "{http://schemas.openxmlformats.org/package/2006/content-types}"

SPLIT_HEADING_TEXT = "Web Appendix"
SPLIT_HEADING_STYLE = "Heading1"

# Relationship types that only the body uses and that become dead weight once their element is gone.
PRUNABLE_REL_TYPES = (
    f"{R_NS}/image",
    f"{R_NS}/chart",
    f"{R_NS}/hyperlink",
    f"{R_NS}/oleObject",
    f"{R_NS}/package",
)


def paragraph_style(element) -> str | None:
    """Return the w:pStyle value of a w:p element, or None when it has no explicit style."""
    style = element.find(f"{W}pPr/{W}pStyle")
    return style.get(f"{W}val") if style is not None else None


def find_split_index(body_children: list) -> int:
    """Return the index of the single "Web Appendix" Heading1 paragraph among the body's children."""
    matches = [
        index for index, element in enumerate(body_children)
        if element.tag == f"{W}p"
        and paragraph_style(element) == SPLIT_HEADING_STYLE
        and "".join(element.itertext()).strip() == SPLIT_HEADING_TEXT
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {SPLIT_HEADING_STYLE} paragraph '{SPLIT_HEADING_TEXT}', found {len(matches)}")
    return matches[0]


def drop_unpaired_bookmarks(body) -> int:
    """Remove bookmarkStart/bookmarkEnd elements whose partner is not in this body; return how many were removed."""
    starts = {element.get(f"{W}id"): element for element in body.iter(f"{W}bookmarkStart")}
    ends = {element.get(f"{W}id"): element for element in body.iter(f"{W}bookmarkEnd")}
    unpaired = [starts[i] for i in starts.keys() - ends.keys()] + [ends[i] for i in ends.keys() - starts.keys()]
    for element in unpaired:
        element.getparent().remove(element)
    return len(unpaired)


def unwrap_dead_internal_links(body) -> int:
    """Replace w:hyperlink elements pointing at a bookmark that is not in this body with their own runs."""
    bookmark_names = {element.get(f"{W}name") for element in body.iter(f"{W}bookmarkStart")}
    unwrapped = 0
    for link in list(body.iter(f"{W}hyperlink")):
        anchor = link.get(f"{W}anchor")
        if anchor is None or anchor in bookmark_names:
            continue
        parent = link.getparent()
        position = parent.index(link)
        for child in list(link):
            parent.insert(position, child)
            position += 1
        parent.remove(link)
        unwrapped += 1
    return unwrapped


def build_part(document_root, body_children: list, final_sect_pr) -> tuple[bytes, int, int]:
    """Return (document.xml bytes, bookmarks dropped, links unwrapped) for a body made of `body_children`."""
    root = copy.deepcopy(document_root)
    body = root.find(f"{W}body")
    for child in list(body):
        body.remove(child)
    for child in body_children:
        body.append(copy.deepcopy(child))
    body.append(copy.deepcopy(final_sect_pr))
    dropped = drop_unpaired_bookmarks(body)
    unwrapped = unwrap_dead_internal_links(body)
    xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    return xml, dropped, unwrapped


def write_package(source: zipfile.ZipFile, document_xml: bytes, out_path: Path) -> int:
    """Write a copy of `source` with a new document.xml, pruning body relationships it no longer uses.

    Returns the number of relationships removed.
    """
    rels_name = "word/_rels/document.xml.rels"
    rels_root = etree.fromstring(source.read(rels_name))
    used_ids = set(re.findall(rb'r:(?:id|embed|link|pict)="([^"]+)"', document_xml))
    removed_targets = set()
    removed = 0
    for rel in list(rels_root):
        if rel.get("Type") in PRUNABLE_REL_TYPES and rel.get("Id").encode() not in used_ids:
            if rel.get("TargetMode") != "External":
                removed_targets.add("word/" + rel.get("Target").lstrip("/").removeprefix("word/"))
            rels_root.remove(rel)
            removed += 1

    # A part (e.g. a chart) may have its own .rels file; drop it with the part.
    removed_parts = removed_targets | {
        str(Path(target).parent / "_rels" / (Path(target).name + ".rels")) for target in removed_targets
    }

    content_types = etree.fromstring(source.read("[Content_Types].xml"))
    for override in list(content_types.findall(f"{CT}Override")):
        if override.get("PartName").lstrip("/") in removed_parts:
            content_types.remove(override)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as out:
        for item in source.infolist():
            if item.filename in removed_parts:
                continue
            if item.filename == "word/document.xml":
                data = document_xml
            elif item.filename == rels_name:
                data = etree.tostring(rels_root, xml_declaration=True, encoding="UTF-8", standalone=True)
            elif item.filename == "[Content_Types].xml":
                data = etree.tostring(content_types, xml_declaration=True, encoding="UTF-8", standalone=True)
            else:
                data = source.read(item.filename)
            # A fresh ZipInfo: writing with the source's own entry would overwrite its offsets and corrupt
            # later reads of the source archive.
            entry = zipfile.ZipInfo(item.filename, date_time=item.date_time)
            entry.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(entry, data)
    return removed


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    in_path, main_path, appendix_path = (Path(arg) for arg in sys.argv[1:])
    if not in_path.is_file():
        raise FileNotFoundError(in_path)

    with zipfile.ZipFile(in_path) as source:
        document_root = etree.fromstring(source.read("word/document.xml"))
        body = document_root.find(f"{W}body")
        children = list(body)
        final_sect_pr = children[-1]
        if final_sect_pr.tag != f"{W}sectPr":
            raise ValueError("Expected the document body to end with its section properties (w:sectPr)")
        content = children[:-1]
        split_index = find_split_index(content)

        for label, part_children, out_path in (
            ("main manuscript", content[:split_index], main_path),
            ("web appendix", content[split_index:], appendix_path),
        ):
            xml, dropped, unwrapped = build_part(document_root, part_children, final_sect_pr)
            pruned = write_package(source, xml, out_path)
            print(f"{label}: {len(part_children)} body elements, dropped {dropped} unpaired bookmark(s), "
                  f"unwrapped {unwrapped} cross-file link(s), pruned {pruned} unused relationship(s) -> {out_path}")


if __name__ == "__main__":
    main()
