"""Remove duplicate Figure 5D while retaining original vector panels A--C.

The original Figure5.pdf stays intact. A/B remain in place; C and its inset
are translated to the right of B in a single row. No plot is redrawn.
"""
from pathlib import Path
import hashlib,json
import pymupdf
import numpy as np

P=Path(__file__).resolve().parents[3]
V=P/'validation/original_figures_narrative_20261001'
source=P/'figures/Figure5.pdf'
original=pymupdf.open(source)
rect=original[0].rect
top_clip=pymupdf.Rect(0,0,504,180)
c_clip=pymupdf.Rect(0,180,244,rect.height)
top=pymupdf.open(source)
top[0].add_redact_annot(pymupdf.Rect(0,180,504,rect.height),fill=False)
top[0].apply_redactions(images=2,graphics=2,text=0)
bottom=pymupdf.open(source)
bottom[0].add_redact_annot(pymupdf.Rect(0,0,504,180),fill=False)
bottom[0].add_redact_annot(pymupdf.Rect(244,180,504,rect.height),fill=False)
bottom[0].apply_redactions(images=2,graphics=2,text=0)
out=pymupdf.open();page=out.new_page(width=756,height=rect.height-180)
page.show_pdf_page(top_clip,top,0,clip=top_clip)
page.show_pdf_page(pymupdf.Rect(504,0,748,rect.height-180),bottom,0,clip=c_clip)
dest=P/'figures/Figure5_deduplicated.pdf'
out.save(dest,garbage=4,deflate=True)
out.close();out=pymupdf.open(dest);page=out[0]
page.get_pixmap(matrix=pymupdf.Matrix(3,3),alpha=False).save(dest.with_suffix('.png'))
dest.with_suffix('.svg').write_text(page.get_svg_image(text_as_path=False),encoding='utf-8')

def pixels(doc,clip):
    p=doc[0].get_pixmap(matrix=pymupdf.Matrix(2,2),clip=clip,alpha=False)
    return np.frombuffer(p.samples,dtype=np.uint8).reshape(p.height,p.width,p.n)
comparisons={}
for name,before,after in [('A_B',top_clip,top_clip),('C_with_inset',c_clip,pymupdf.Rect(504,0,748,rect.height-180))]:
    a,b=pixels(original,before),pixels(out,after)
    assert a.shape==b.shape,(a.shape,b.shape)
    changed=int(np.any(a!=b,axis=2).sum())
    comparisons[name]={'changed_pixels':changed,'pixels':int(a.shape[0]*a.shape[1])}
    assert changed==0,(name,changed)
text=page.get_text()
assert 'Cumulative bias' not in text and 'Linear response' not in text and 'Full chain' not in text
assert not page.get_images()
result={'original_pdf_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'output_pdf_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
    'removed':'Original Figure 5D duplicates Figure 6C.',
    'retained':'A, B, C and the original single-founder inset.',
    'change':'A, B, C arranged in one row. C translated by (504, -180) PDF points; no plot redrawn.',
    'render_comparisons_at_144_dpi':comparisons,'all_vector':True}
(V/'duplicate_panel_removal_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
