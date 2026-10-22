"""Reproducible allowlist ZIP: no datasets, credentials, models or run artifacts."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import hashlib
import json
import re


def package(destination=None):
    root = Path(__file__).resolve().parent.parent
    destination = Path(destination) if destination else root / "dist" / "solution.zip"
    # The platform copies ONLY root Python files and requirements.txt.
    # Keep the development package intact; compile its relative imports to
    # uniquely named, flat modules. No extraction/bootstrap trick is required.
    sources = {"solution.py": (root / "solution.py").read_text().replace('from ruzik_agent.cli import', 'from ruzik_cli import').encode(),
               "requirements.txt": (root / "requirements.txt").read_bytes()}
    modules = sorted((root / "ruzik_agent").glob("*.py"))
    for path in modules:
        source = path.read_text()
        source = re.sub(r"from \. import", "from ruzik_version import", source)
        source = re.sub(r"from \.(\w+) import", r"from ruzik_\1 import", source)
        name = "version" if path.stem == "__init__" else path.stem
        sources[f"ruzik_{name}.py"] = source.encode()
    manifest = {name: hashlib.sha256(value).hexdigest() for name, value in sources.items()}
    sources["ruzik_manifest.py"] = ("FILES = " + repr(manifest) + "\n").encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in sorted(sources.items()):
            entry = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)
    destination.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(destination)
    return destination


if __name__ == "__main__":
    package()
