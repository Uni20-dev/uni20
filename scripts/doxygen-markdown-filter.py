#!/usr/bin/env python3
"""Resolve directory and page-local Markdown section links for Doxygen."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"(```+|~~~+)")
MARKDOWN_LINK = re.compile(r"\[([^\[\]]*)\]\(([^)\n]+)\)")


def section_id(page: Path, fragment: str) -> str:
    # Doxygen resolves section labels across the whole project. GitHub numbers
    # repeated headings independently on each page.
    path = page.relative_to(ROOT).with_suffix("").as_posix()
    return f"section-{path.replace('/', '--')}--{fragment}"


def heading_fragment(title: str, used: set[str]) -> str:
    # The repository uses plain ATX headings. Keep the visible text of links
    # and inline code, and drop punctuation other than '-' and '_'.
    title = re.sub(r"\s+#+$", "", title)
    title = MARKDOWN_LINK.sub(r"\1", title)
    base = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
    fragment = base
    index = 0
    while fragment in used:
        index += 1
        fragment = f"{base}-{index}"
    used.add(fragment)
    return fragment


def rewrite_target(raw: str, source: Path) -> str:
    stripped = raw.strip()
    if not stripped:
        return raw
    leading = raw[: len(raw) - len(raw.lstrip())]
    trailing = raw[len(raw.rstrip()) :]

    if stripped.startswith("<") and ">" in stripped:
        close = stripped.index(">")
        target = stripped[1:close]
        remainder = stripped[close + 1 :]
        angle_brackets = True
    else:
        parts = stripped.split(maxsplit=1)
        target = parts[0]
        remainder = f" {parts[1]}" if len(parts) == 2 else ""
        angle_brackets = False

    if target.startswith("/") or re.match(r"[A-Za-z][\w+.-]*:", target):
        return raw

    match = re.fullmatch(r"([^?#]*)(.*)", target)
    if match is None:
        return raw
    path_part, suffix = match.groups()
    if path_part.endswith("/") and (source.parent / path_part / "README.md").is_file():
        path_part += "README.md"

    rewritten = path_part + suffix
    if suffix.startswith("#") and (not path_part or path_part.endswith(".md")):
        fragment = unquote(suffix[1:])
        page = (source.parent / path_part).resolve() if path_part else source
        if re.fullmatch(r"[\w-]+", fragment) and page.is_relative_to(ROOT) and page.is_file():
            rewritten = "#" + section_id(page, fragment)
    if rewritten == target:
        return raw
    if angle_brackets:
        rewritten = f"<{rewritten}>{remainder}"
    else:
        rewritten = f"{rewritten}{remainder}"
    return f"{leading}{rewritten}{trailing}"


def filter_markdown(source: Path) -> str:
    def link(match: re.Match[str]) -> str:
        # A newline in a link label can leave Doxygen's generated @ref
        # unterminated and swallow later headings on the page.
        text = re.sub(r"\s*\n\s*", " ", match[1])
        return f"[{text}]({rewrite_target(match[2], source)})"

    output: list[str] = []
    prose: list[str] = []
    used: set[str] = set()
    fence = ""

    for line in source.read_text().splitlines(keepends=True):
        marker = FENCE.match(line.lstrip())
        if marker:
            if not fence:
                output.append(MARKDOWN_LINK.sub(link, "".join(prose)))
                prose.clear()
                fence = marker[1]
            elif marker[1].startswith(fence) and line.strip() == marker[1]:
                fence = ""
            output.append(line)
            continue

        if fence:
            output.append(line)
            continue

        heading = HEADING.match(line)
        if heading:
            label = section_id(source, heading_fragment(heading[2], used))
            if heading[1] == "#":
                # An explicit ID on the title renames the Doxygen page and
                # breaks ordinary links to the .md file.
                line = f'{line.rstrip()}\n<a id="{label}"></a>\n'
            else:
                line = f"{line.rstrip()} {{#{label}}}\n"

        prose.append(line)

    output.append(MARKDOWN_LINK.sub(link, "".join(prose)))
    return "".join(output)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} MARKDOWN_FILE", file=sys.stderr)
        return 2
    sys.stdout.write(filter_markdown(Path(sys.argv[1]).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
