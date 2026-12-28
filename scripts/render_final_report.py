#!/usr/bin/env python3
"""Render the final Markdown report as a conference-style PDF."""

import argparse
from pathlib import Path
from urllib.parse import urlsplit

import markdown
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from weasyprint import HTML


class PortableLinks(Treeprocessor):
    def run(self, root):
        for link in root.iter("a"):
            href = link.get("href", "")
            if not urlsplit(href).scheme and not href.startswith("#"):
                # Repository-relative links are available in the Markdown source.
                link.attrib.pop("href", None)


class PortableLinkExtension(Extension):
    def extendMarkdown(self, md):
        md.treeprocessors.register(PortableLinks(md), "portable_links", 5)


STYLE = """
@page {
    size: A4;
    margin: 17mm 17mm 18mm;
    @bottom-center { content: counter(page); font: 9pt sans-serif; }
}
html { font: 10.6pt/1.32 'Liberation Serif', serif; color: #151719; }
body { margin: 0; }
main { columns: 2; column-gap: 7mm; }
h1, h2, h3 { break-after: avoid; }
h1 { font-size: 22pt; line-height: 1.12; text-align: center;
     margin: 0 0 5mm; column-span: all; }
h2 { font-size: 13pt; line-height: 1.15; margin: 4mm 0 1.6mm; }
h3 { font-size: 11.2pt; line-height: 1.2; margin: 2.6mm 0 1.3mm; }
p, ul, ol { margin: 0 0 2mm; orphans: 2; widows: 2; }
ul, ol { padding-left: 4.5mm; }
li + li { margin-top: 1mm; }
table { border-collapse: collapse; width: 100%; font-size: 9pt;
        margin: 1.2mm 0 2.6mm; column-span: all; break-inside: avoid; }
th, td { padding: 1.1mm 1.4mm; line-height: 1.2; border-bottom: .35pt solid #aeb7be; }
th { text-align: left; background: #e9eef2; border-bottom: .7pt solid #465363; }
tr { break-inside: avoid; }
code { font: .87em 'Liberation Mono', monospace; overflow-wrap: anywhere; }
a[href] { color: #174a71; }
"""


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "docs/report_final.pdf")
    args = parser.parse_args()
    source = root / "docs/report_final.md"
    body = markdown.markdown(
        source.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", PortableLinkExtension()],
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Quantized ResNet-18 Acceleration on RV64IMC CV-Wally</title>
<style>{STYLE}</style></head><body><main>{body}</main></body></html>"""
    document = HTML(string=html).render()
    page_count = len(document.pages)
    if not 6 <= page_count <= 8:
        raise SystemExit(f"Expected a 6–8 page report; rendering produced {page_count}")
    document.write_pdf(args.output)
    print(f"Rendered {page_count} pages: {args.output}")


if __name__ == "__main__":
    main()
