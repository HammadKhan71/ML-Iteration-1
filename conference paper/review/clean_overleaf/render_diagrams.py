"""Render the editable PlantUML diagrams to vector figures; no ML code runs."""
import argparse, subprocess, json
from pathlib import Path
import cairosvg
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--jar',required=True,help='Path to the official PlantUML JAR');a=p.parse_args()
files=sorted((R/'diagrams').glob('*.puml'))
subprocess.run(['java','-Djava.awt.headless=true','-jar',str(Path(a.jar).resolve()),'-tsvg','-charset','UTF-8',*[str(x) for x in files]],check=True)
for file in files:
 svg=file.with_suffix('.svg');out=R/'figures'/(file.stem+'_uml.pdf')
 cairosvg.svg2pdf(url=str(svg),write_to=str(out),background_color='white')
print('Rendered',len(files),'PlantUML diagrams to vector PDF figures.')
