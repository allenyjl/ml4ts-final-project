#!/usr/bin/env python3
"""Bundle the final code archive: runnable project, freeze record, manifests, frozen outputs, and paper source."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "output/Liu_Allen_FinalCode.zip"
REQUIRED = [
    "REPRODUCE.md", "README.md", "PROJECT PROPOSAL.md", "pyproject.toml", "uv.lock", ".gitignore",
    "paper/final_paper.tex", "scripts/export_final_paper.py",
    "outputs/analysis_complete/freeze.json", "outputs/analysis_complete/test_source_manifest.json",
    "outputs/checkpoint/source_manifest.json", "outputs/checkpoint/predictions.csv",
]
TREES = ["src", "scripts", "tests", "docs", "paper", "outputs/analysis_complete"]
SUFFIXES = {".py", ".sh", ".md", ".csv", ".json", ".tex"}
# Earlier-milestone report builders need milestones/ manuscripts that the final archive does not ship.
EXCLUDE = {
    "scripts/crosscheck_analysis_report.py", "scripts/export_analysis.py", "scripts/export_early_draft.py",
    "scripts/export_report.py", "scripts/package_checkpoint.py", "scripts/write_checkpoint_report.py",
    "paper/early_draft_header.tex",
}


def check_freeze():
    """Fail if frozen pipeline code or the lockfile changed since the freeze record was written."""
    frozen = json.loads((ROOT / "outputs/analysis_complete/freeze.json").read_text())["code_sha256"]
    changed = [rel for rel, digest in frozen.items()
               if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != digest]
    if changed:
        raise SystemExit(f"Frozen files changed since freeze.json: {changed}")
    return len(frozen)


def main():
    frozen = check_freeze()
    paths = {ROOT / p for p in REQUIRED}
    for tree in TREES:
        paths.update(p for p in (ROOT / tree).rglob("*") if p.is_file() and p.suffix in SUFFIXES
                     and "__pycache__" not in p.parts and str(p.relative_to(ROOT)) not in EXCLUDE)
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"Missing archive inputs: {missing}")
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(ZIP, "w", ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(ROOT))
    with ZipFile(ZIP) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert all(p in names for p in REQUIRED)
        assert not any(n.startswith(("data/", ".venv/", "archive/")) or n.endswith(".env") for n in names)
        for rel in REQUIRED:
            assert archive.read(rel) == (ROOT / rel).read_bytes(), rel
    print(f"Freeze hashes verified: {frozen}. {ZIP} ({len(paths)} files, {ZIP.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
