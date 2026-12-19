"""Run the cv-lab layout parser on an uploaded PDF, then ingest the result into Qdrant.

The parser lives in the cv-lab project (its own Python environment). This module starts it as a
separate process, so the RAG project never has to install the CV libraries. Edit CV_LAB_DIR (and,
if needed, CV_PYTHON) in config.py.

The return value has the same shape as document_processor.ingest_pdf:
    {'doc_id': ..., 'chunks': ..., 'skipped': ...}
"""

import re
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import config
import parsed_ingest

ProgressFn = Optional[Callable[[str, float], None]]


def scripts_dir() -> Path:
    d = Path(config.CV_LAB_DIR).expanduser()
    if not (d / "layout_parser.py").exists():
        raise FileNotFoundError(
            f"layout_parser.py not found in {d}. Set CV_LAB_DIR in config.py to the cv-lab folder "
            "that contains it (run `pwd` there to see the path)."
        )
    return d


def find_cv_python(scripts: Path) -> Path:
    if config.CV_PYTHON:
        p = Path(config.CV_PYTHON).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"CV_PYTHON does not exist: {p}")
        return p
    for parent in [scripts, *scripts.parents]:
        candidate = parent / ".venv" / "bin" / "python"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find the cv-lab virtual environment (a .venv folder above CV_LAB_DIR). "
        "Set CV_PYTHON in config.py to that environment's python."
    )


def parse_with_layout(pdf_path: str, display_name: str, progress: ProgressFn = None) -> Path:
    """Run layout_parser.py. Returns the path of the chunks.json it wrote."""
    scripts = scripts_dir()
    python = find_cv_python(scripts)
    cmd = [str(python), "layout_parser.py", str(pdf_path), "--name", display_name,
           "--out", str(scripts / "parsed"), "--no-views"]
    if config.LAYOUT_PARSE_VLM:
        cmd.append("--vlm")
    if config.LAYOUT_MODEL_OVERRIDE:
        cmd += ["--model", config.LAYOUT_MODEL_OVERRIDE]

    proc = subprocess.Popen(cmd, cwd=scripts, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    tail: deque = deque(maxlen=25)
    total, done, result = None, 0, None
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        tail.append(line)
        m = re.match(r"Parsing (\d+) pages", line)
        if m:
            total = int(m.group(1))
        elif re.match(r"page\s+\d+:", line):
            done += 1
            if progress and total:
                progress(f"Parsing page {done}/{total}", min(done / total, 1.0))
        m = re.match(r"RESULT_JSON (.+)", line)
        if m:
            result = Path(m.group(1).strip())

    code = proc.wait()
    if code != 0 or result is None or not result.exists():
        raise RuntimeError("The layout parser failed:\n" + "\n".join(tail))
    return result


def persist_source_pdf(pdf_path: str, chunks_json: Path) -> Optional[Path]:
    """Keep a copy of the uploaded PDF beside the parsed output.

    Uploads arrive as temp files that are deleted after ingest; the copy lets the
    walkthrough render empty/near-empty pages on demand (Phase 2).
    """
    try:
        dest = chunks_json.parent / "source.pdf"
        if not dest.exists():
            shutil.copyfile(pdf_path, dest)
        return dest
    except OSError:
        return None


def ingest_pdf_layout(pdf_path: str, filename: str, progress: ProgressFn = None) -> dict:
    chunks_json = parse_with_layout(pdf_path, filename, progress)
    persist_source_pdf(pdf_path, chunks_json)
    if progress:
        progress("Embedding and storing", 1.0)
    result = parsed_ingest.ingest_parsed(str(chunks_json), replace=True)
    return {"doc_id": result["doc_id"], "chunks": result["chunks"], "skipped": result["skipped"]}