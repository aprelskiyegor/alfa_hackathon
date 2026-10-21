"""Reproducible allowlist ZIP: no datasets, credentials, models or run artifacts."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


def package(destination=None):
    root = Path(__file__).resolve().parent.parent
    destination = Path(destination) if destination else root / "dist" / "solution.zip"
    files = [root / name for name in ["solution.py", "requirements-mvp.txt", "README.md",
                                      "RESEARCH_PLAN_RUZIK.md", "docs/DEMO.md", "docs/VALIDATION.md", "docs/validation.json"]]
    files += sorted((root / "ruzik_agent").glob("*.py"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            entry = ZipInfo(path.relative_to(root).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())
    print(destination)
    return destination


if __name__ == "__main__":
    package()
