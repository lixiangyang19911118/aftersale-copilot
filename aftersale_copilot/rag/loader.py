"""切块：把 corpus/ 下的 markdown 政策文档，切成带「出处」的片段。

这是 RAG 里最影响效果的一步，也是最容易被跳过的一步。
切得太碎 → 单段信息不完整，模型看到半句话会得出相反结论；
切得太大 → 一段里混进多个主题，向量被平均掉，检索变模糊。

每个片段都带 citation（`文档名#小节名`），下游的引用、评估、追责全靠它。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


@dataclass(frozen=True)
class Chunk:
    """一个检索单元。frozen=True 表示不可变——片段一旦建好就不该被改。"""

    chunk_id: str      # 全局唯一，格式 f"{doc_id}#{section}#{序号}"
    doc_id: str        # 文档标识，就是文件名去掉 .md，例如 "01-退货总则"
    doc_title: str     # 文档 H1 标题
    section: str       # 所属 ## 小节标题
    text: str          # 片段正文

    @property
    def citation(self) -> str:
        """引用串，格式 f"{doc_id}#{section}"。

        模型回答时用它标注来源，评估时用它判断「引用对不对」。
        所以这个格式不能随便改，是全链路的约定。
        """
        return f"{self.doc_id}#{self.section}"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "section": self.section,
            "text": self.text,
        }

    @staticmethod
    def from_dict(d: dict) -> Chunk:
        return Chunk(**d)


_H1 = re.compile(r"^#\s+(.+)$")
_H2 = re.compile(r"^##\s+(.+)$")


def _split_sections(text: str) -> list[tuple[str, str]]:
    """按 ## 把文档切成 [(小节标题, 正文), ...]。

    契约：
      - 每遇到一行 "## xxx" 就开一个新小节
      - 第一个 ## 之前的内容（文档引言）统一归到一个叫「概述」的小节
      - "# xxx" 是文档标题，不参与切分（标题由 _doc_title 单独取）
      - 空正文的小节不要产出

    做法提示：逐行扫描 + 缓冲区，比正则 findall 更好写，
    因为你能清楚地控制「什么时候把缓冲区落成一个小节」。
    """
    sections: list[tuple[str, str]] = []
    current_title: str = "概述"
    buf: list[str] = []
    for line in text.splitlines():
        m2 = _H2.match(line)
        if m2:
            if buf and "".join(buf).strip():
                sections.append((current_title, "\n".join(buf).strip()))
            current_title = m2.group(1).strip()
            buf = []
            continue
        if _H1.match(line):
            continue
        buf.append(line)
    if buf and "".join(buf).strip():
        sections.append((current_title, "\n".join(buf).strip()))
    return sections


def _doc_title(text: str, fallback: str) -> str:
    """取文档第一行的 # 标题；没有就用 fallback（通常是 doc_id）。"""
    for line in text.splitlines():
        m = _H1.match(line)
        if m:
            return m.group(1).strip()
    return fallback

def load_corpus(
        corpus_dir: Path | None = None,
        chunk_size: int = config.DEFAULT_CHUNK_SIZE,
        overlap: int = config.DEFAULT_OVERLAP,
) -> list[Chunk]:
    corpus_dir = corpus_dir or config.CORPUS_DIR
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=config.CN_SEPARATORS,
        keep_separator=False,
        length_function=len,
    )

    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        doc_id = path.stem  # 01-退货总则
        title = _doc_title(raw, doc_id)

        for section, body in _split_sections(raw):
            pieces = [p.strip() for p in splitter.split_text(body) if p.strip()]
            for i, piece in enumerate(pieces):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#{section}#{i}",
                        doc_id=doc_id,
                        doc_title=title,
                        section=section,
                        text=piece,
                    )
                )
    return chunks
