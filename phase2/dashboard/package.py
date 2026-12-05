"""Build the portable dashboard, or refresh an existing local release.

Use --full after dependency changes. A refresh reuses compressed dependencies,
updates presentation assets and the existing backend modules, and checks the
result before replacing the output. Frozen research inputs are never modified.
"""
import argparse
import hashlib
import json
import marshal
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[1]
BACKEND_MODULES = ("phase2.dashboard.backend.app", "phase2.dashboard.backend.service")


def local_release(path):
    path = Path(path).resolve()
    if path.parent != (FOLDER / "dist").resolve() or path.suffix.lower() != ".exe":
        raise ValueError("Release paths must be .exe files inside dashboard/dist")
    return path


def refresh(source, output):
    from PyInstaller.archive.readers import CArchiveReader
    from PyInstaller.archive.writers import CArchiveWriter, ZlibArchiveWriter
    from PyInstaller.loader.pyimod01_archive import ZlibArchiveReader
    from PyInstaller.utils.win32 import winutils

    source, output = local_release(source), local_release(output)
    if source == output:
        raise ValueError("Use a separate output; the working release is preserved until verification")
    archive = CArchiveReader(str(source))
    manifest_path = FOLDER / "artifacts/bundle_integrity.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    replacements = {}
    for relative, expected in manifest["hashes"].items():
        path = ROOT / relative
        name = str(Path(relative))
        if name not in archive.toc or hashlib.sha256(archive.extract(name)).hexdigest() != expected:
            replacements[name] = path
    replacements[str(manifest_path.relative_to(ROOT))] = manifest_path
    prefix = str(Path("phase2/dashboard/frontend/dist")) + "\\"
    expected_frontend = {str(Path(p)) for p in manifest["hashes"] if "frontend/dist/" in p}
    removed = {n for n in archive.toc if n.startswith(prefix) and n not in expected_frontend}
    added = replacements.keys() - archive.toc.keys()
    pyz_name = next(name for name, value in archive.toc.items() if value[4] == "z")

    with tempfile.TemporaryDirectory(prefix="terra-package-", dir=FOLDER) as temporary:
        temporary = Path(temporary).resolve()
        assert temporary.parent == FOLDER.resolve()  # Bound automatic recursive cleanup.
        old_pyz = temporary / "original.pyz"
        old_pyz.write_bytes(archive.extract(pyz_name))
        modules = ZlibArchiveReader(str(old_pyz))
        code = {}
        for name in BACKEND_MODULES:
            if name not in modules.toc:
                raise ValueError("Backend dependency graph changed; use --full")
            path = ROOT / (name.replace(".", "/") + ".py")
            code[name] = compile(path.read_text(encoding="utf-8"), name.replace(".", "/") + ".py", "exec")

        class ModuleWriter(ZlibArchiveWriter):
            def _write_entry(self, target, entry, code_dict):
                name = entry[0]
                kind, offset, size = modules.toc[name]
                new_offset = target.tell()
                if name in code:
                    data = zlib.compress(marshal.dumps(code[name]), self._COMPRESSION_LEVEL)
                else:
                    with old_pyz.open("rb") as handle:
                        handle.seek(offset)
                        data = handle.read(size)
                target.write(data)
                return name, (kind, new_offset, len(data))

        new_pyz = temporary / "updated.pyz"
        ModuleWriter(str(new_pyz), [(n, None, "PYMODULE") for n in modules.toc])
        checked_modules = ZlibArchiveReader(str(new_pyz))
        for name in code:
            assert checked_modules.extract(name) == code[name]
        replacements[pyz_name] = new_pyz

        class PackageWriter(CArchiveWriter):
            def _write_entry(self, target, entry):
                name = entry[0]
                if name in replacements:
                    return self._write_blob(target, replacements[name].read_bytes(), name, entry[3], name != pyz_name)
                if entry[3] == "o":
                    return super()._write_entry(target, entry)
                offset, size, original_size, compressed, kind = archive.toc[name]
                new_offset = target.tell()
                with source.open("rb") as handle:
                    handle.seek(archive._start_offset + offset)
                    remaining = size
                    while remaining:
                        data = handle.read(min(remaining, 1024 * 1024))
                        if not data:
                            raise ValueError("Truncated source release")
                        target.write(data)
                        remaining -= len(data)
                return new_offset, size, original_size, compressed, kind, name

        pkg = temporary / "dashboard.pkg"
        entries = [(n, None, False, row[4]) for n, row in archive.toc.items() if n not in removed]
        entries += [(n, None, False, "x") for n in sorted(added)]
        entries += [(option, None, False, "o") for option in archive.options]
        PackageWriter(str(pkg), entries, "python312.dll")
        checked = CArchiveReader(str(pkg))
        assert set(checked.toc) == (archive.toc.keys() - removed) | added
        for name, path in replacements.items():
            assert checked.extract(name) == path.read_bytes()

        executable = temporary / "TERRA.exe"
        with executable.open("wb") as target, source.open("rb") as handle:
            target.write(handle.read(archive._start_offset))
            with pkg.open("rb") as payload:
                shutil.copyfileobj(payload, target)
        winutils.set_exe_build_timestamp(str(executable), int(time.time()))
        winutils.update_exe_pe_checksum(str(executable))
        output.parent.mkdir(exist_ok=True)
        executable.replace(output)
    return {"updated_python_modules": list(code), "updated_archive_entries": len(replacements),
            "removed_obsolete_frontend_entries": sorted(removed), "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Reanalyze all Python dependencies")
    parser.add_argument("--source")
    parser.add_argument("--output")
    args = parser.parse_args()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from phase2.dashboard.prepare import prepare
    prepare()
    if args.full:
        subprocess.run([sys.executable, "-m", "PyInstaller", str(FOLDER / "Terra.spec"),
                        "--noconfirm", "--distpath", str(FOLDER / "dist"),
                        "--workpath", str(FOLDER / "build")], cwd=ROOT, check=True)
        report = {"mode": "full", "output": str(FOLDER / "dist/TERRA.exe")}
    else:
        source = Path(args.source) if args.source else FOLDER / "dist/TERRA.exe"
        output = Path(args.output) if args.output else FOLDER / ("dist/TERRA-new.exe" if source.name == "TERRA.exe" else "dist/TERRA.exe")
        report = {"mode": "refresh", **refresh(source, output)}
    output = Path(report["output"])
    report.update(bytes=output.stat().st_size, sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (FOLDER / "artifacts/package.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
