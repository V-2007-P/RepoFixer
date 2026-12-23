"""Deterministic Markdown/documentation chunking for RAG indexing."""

from __future__ import annotations

from pathlib import Path
import re

from app.rag.models import CodeChunk

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")


class MarkdownChunker:
    """Split Markdown files into heading-aware, line-numbered CodeChunk sections."""

    def __init__(self, max_chars: int = 8_000) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self._max_chars = max_chars

    def chunk_file(
        self,
        file_path: Path,
        relative_path: Path,
        *,
        repository_id: str,
        commit_sha: str,
    ) -> tuple[CodeChunk, ...]:
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ()
        return self.chunk_text(
            text,
            relative_path=relative_path.as_posix(),
            repository_id=repository_id,
            commit_sha=commit_sha,
        )

    def chunk_text(
        self,
        text: str,
        *,
        relative_path: str,
        repository_id: str,
        commit_sha: str,
    ) -> tuple[CodeChunk, ...]:
        lines = text.splitlines(keepends=True)
        if not lines or not text.strip():
            return ()

        sections: list[tuple[str, str | None, int, int, str]] = []
        heading_stack: list[tuple[int, str]] = []
        current_title = "document"
        current_parent: str | None = None
        current_start = 1
        current_lines: list[str] = []
        in_fence = False
        fence_marker = ""

        for idx, line in enumerate(lines, start=1):
            stripped = line.rstrip("\r\n")
            fence_match = _FENCE_RE.match(stripped)
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker[0]
                elif stripped.lstrip().startswith(fence_marker * 3):
                    in_fence = False
                    fence_marker = ""

            heading_match = None if in_fence else _ATX_HEADING_RE.match(stripped)
            if heading_match:
                if current_lines and "".join(current_lines).strip():
                    sections.append(
                        (current_title, current_parent, current_start, idx - 1, "".join(current_lines))
                    )
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                parent_title = " > ".join(item[1] for item in heading_stack) if heading_stack else None
                heading_stack.append((level, heading_text))
                current_title = " > ".join(item[1] for item in heading_stack)
                current_parent = parent_title
                current_start = idx
                current_lines = [line]
            else:
                current_lines.append(line)

        if current_lines and "".join(current_lines).strip():
            sections.append(
                (current_title, current_parent, current_start, len(lines), "".join(current_lines))
            )

        module_name = Path(relative_path).with_suffix("").as_posix().replace("/", ".")
        seen_names: dict[str, int] = {}
        chunks: list[CodeChunk] = []
        for title, parent, start_line, end_line, content in sections:
            count = seen_names.get(title, 0) + 1
            seen_names[title] = count
            base_name = title if count == 1 else f"{title} ({count})"
            parts = self._split_content(content)
            offset = 0
            for part_idx, part in enumerate(parts):
                if not part.strip():
                    offset += max(1, len(part.splitlines()))
                    continue
                line_count = max(1, len(part.splitlines()))
                part_start = start_line + offset
                part_end = min(end_line, part_start + line_count - 1)
                sym_name = base_name if part_idx == 0 else f"{base_name}#part{part_idx + 1}"
                chunks.append(
                    CodeChunk.build(
                        repository_id=repository_id,
                        commit_sha=commit_sha,
                        path=relative_path,
                        language="markdown",
                        symbol_name=sym_name,
                        symbol_type="markdown_section",
                        parent_symbol=parent,
                        module_name=module_name,
                        line_start=part_start,
                        line_end=part_end,
                        content=part,
                        imports=(),
                        docstring=title,
                    )
                )
                offset += line_count
        return tuple(chunks)

    def _split_content(self, content: str) -> tuple[str, ...]:
        if len(content) <= self._max_chars:
            return (content,)
        parts: list[str] = []
        current = ""
        for line in content.splitlines(keepends=True):
            if current and len(current) + len(line) > self._max_chars:
                parts.append(current)
                current = ""
            current += line
        if current:
            parts.append(current)
        return tuple(parts)
