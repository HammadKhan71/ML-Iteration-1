"""Refresh only presentation assets in an already-completed PyInstaller PKG.

Unchanged compressed entries are copied byte-for-byte. Numerical Python code,
models and research results are not recompiled or recompressed.
"""
from pathlib import Path
import json
import hashlib
from PyInstaller.archive.readers import CArchiveReader
from PyInstaller.archive.writers import CArchiveWriter


def main():
    folder=Path(__file__).resolve().parent;root=folder.parents[1]
    manifest=folder/'artifacts/bundle_integrity.json'
    value=json.loads(manifest.read_text())
    for relative in value['hashes']:
        if 'frontend/dist/' in relative:
            value['hashes'][relative]=hashlib.sha256((root/relative).read_bytes()).hexdigest()
    manifest.write_text(json.dumps(value,indent=2)+'\n')
    replacements={str(Path(relative)):root/relative for relative in value['hashes'] if 'frontend/dist/' in relative}
    replacements[str(manifest.relative_to(root))]=manifest
    source=folder/'build/Terra/TERRA-Dashboard.pkg'
    destination=folder/'build/Terra/TERRA-Updated.pkg'
    reader=CArchiveReader(str(source))
    assert set(replacements)<=set(reader.toc)

    class AssetWriter(CArchiveWriter):
        def _write_entry(self,out_fp,entry):
            name=entry[0]
            if name in replacements:
                return self._write_blob(out_fp,replacements[name].read_bytes(),name,reader.toc[name][4],True)
            if entry[3]=='o':return super()._write_entry(out_fp,entry)
            offset,length,raw_length,compressed,typecode=reader.toc[name]
            new_offset=out_fp.tell()
            with source.open('rb') as handle:
                handle.seek(reader._start_offset+offset)
                remaining=length
                while remaining:
                    chunk=handle.read(min(remaining,1024*1024))
                    if not chunk:raise ValueError('Truncated original archive')
                    out_fp.write(chunk);remaining-=len(chunk)
            return new_offset,length,raw_length,compressed,typecode,name

    entries=[(name,None,False,row[4]) for name,row in reader.toc.items()]
    entries += [(option,None,False,'o') for option in reader.options]
    AssetWriter(str(destination),entries,'python312.dll')
    updated=CArchiveReader(str(destination))
    assert set(updated.toc)==set(reader.toc)
    for name,path in replacements.items():assert updated.extract(name)==path.read_bytes()
    print('Verified updated presentation entries:',len(replacements))


if __name__=='__main__':main()
