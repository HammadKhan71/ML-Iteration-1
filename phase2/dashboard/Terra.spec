# Run from repository root: python -m PyInstaller phase2/dashboard/Terra.spec --noconfirm
import json
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules
root=Path(SPECPATH).parents[1]
manifest=json.loads((root/'phase2/dashboard/artifacts/bundle_integrity.json').read_text())
datas=[(str(root/rel),str(Path(rel).parent)) for rel in manifest['hashes']]
datas.append((str(root/'phase2/dashboard/artifacts/bundle_integrity.json'),'phase2/dashboard/artifacts'))
hidden=['uvicorn.logging','uvicorn.loops.auto','uvicorn.protocols.http.auto','uvicorn.protocols.http.h11_impl',
 'uvicorn.lifespan.on','phase2.src.gaussian','sklearn.naive_bayes','sklearn.impute._base',
 'sklearn.impute._knn','sklearn.preprocessing._data','sklearn.ensemble._forest',
 'sklearn.ensemble._hist_gradient_boosting.gradient_boosting','sklearn.neighbors._partition_nodes']
a=Analysis([str(root/'phase2/dashboard/launcher.py')],pathex=[str(root)],binaries=[],datas=datas,
 hiddenimports=hidden,hookspath=[],hooksconfig={'matplotlib':{'backends':['Agg']}},
 excludes=['torch','tensorflow','IPython','jupyter','notebook','streamlit','PyQt5','PyQt6','PySide6','tkinter','pytest'],
 noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,a.binaries,a.datas,[],name='TERRA-Dashboard',debug=False,
 bootloader_ignore_signals=False,strip=False,upx=False,console=False,disable_windowed_traceback=False)
