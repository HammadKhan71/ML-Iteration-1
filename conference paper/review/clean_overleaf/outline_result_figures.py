"""Convert glyphs in frozen vector result PDFs to paths, without rasterization.

The original PDFs are preserved; only *_outlined.pdf outputs are written.
This is a presentation operation and executes no model or experiment.
"""
from pathlib import Path
import pymupdf
P=Path(__file__).resolve().parent/'figures'
for name in ['08_calibration_mismatch','09_accuracy_cost']:
    doc=pymupdf.open(P/(name+'.pdf'))
    svg=doc[0].get_svg_image(text_as_path=True).encode('utf-8')
    (P/(name+'_outlined.pdf')).write_bytes(pymupdf.open('svg',svg).convert_to_pdf())
