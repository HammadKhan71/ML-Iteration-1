"""Resume PyInstaller's final EXE step when the old output is locked.

Uses the completed PKG and the EXE settings that PyInstaller saved, without
rerunning dependency analysis or compression. The original executable is kept.
"""
import ast
import argparse
from pathlib import Path
from types import SimpleNamespace
from PyInstaller.building.api import EXE
from PyInstaller.config import CONF


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='TERRA-Glassy.exe')
    parser.add_argument('--pkg',default='TERRA-Dashboard.pkg')
    args=parser.parse_args()
    if Path(args.name).name!=args.name or Path(args.pkg).name!=args.pkg:
        raise ValueError('Output and package names must be filenames only')
    folder=Path(__file__).resolve().parent
    build=folder/'build/Terra'
    saved=ast.literal_eval((build/'EXE-00.toc').read_text())
    if len(saved)!=len(EXE._GUTS):
        raise ValueError('PyInstaller EXE settings do not match this installed version')
    CONF.update(workpath=str(build),distpath=str(folder/'dist'),noconfirm=True)
    target=folder/'dist'/args.name
    if target.exists():
        raise FileExistsError('Completed output already exists: '+str(target))
    executable=object.__new__(EXE)
    for (name,_),value in zip(EXE._GUTS,saved):setattr(executable,name,value)
    executable.name=str(target)
    executable.tocbasename='resumed final EXE settings'
    executable.pkg=SimpleNamespace(name=str(build/args.pkg))
    if not Path(executable.pkg.name).is_file():
        raise FileNotFoundError('Completed PyInstaller PKG required')
    executable.assemble()
    print(str(target))


if __name__=='__main__':main()
