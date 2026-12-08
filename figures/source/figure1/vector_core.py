"""Native editable geometry reconstructed from the supplied scientific schematic."""
from pathlib import Path
import json, math, html, sys
from copy import deepcopy
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pymupdf as fitz

sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[2]
BUILD=Path(__file__).resolve().parent
W,H=1200,770
FONTDIR=Path('C:/Windows/Fonts')
for name,file in [('T','times.ttf'),('Ti','timesi.ttf'),('Tb','timesbd.ttf'),('Tbi','timesbi.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTDIR/file)))
pdfmetrics.registerFont(TTFont('M',str(FONTDIR/'cambria.ttc'),subfontIndex=1))
E=[]
GRADS={
 'blue':{'angleDeg':90,'stops':[{'offset':0,'color':'#99C4FF'},{'offset':.5,'color':'#8EBBFD'},{'offset':1,'color':'#87B4F6'}]},
 'orange':{'angleDeg':90,'stops':[{'offset':0,'color':'#FFB36F'},{'offset':.5,'color':'#FEA862'},{'offset':1,'color':'#FDA35D'}]},
 'purple':{'angleDeg':90,'stops':[{'offset':0,'color':'#DBB7FF'},{'offset':.5,'color':'#D6AEFB'},{'offset':1,'color':'#CCA0F0'}]},
 'pink':{'angleDeg':90,'stops':[{'offset':0,'color':'#FFAFC5'},{'offset':.5,'color':'#FDA0BA'},{'offset':1,'color':'#F895B1'}]},
 'gray':{'angleDeg':90,'stops':[{'offset':0,'color':'#D7D8DA'},{'offset':.5,'color':'#CFD0D2'},{'offset':1,'color':'#C8C9CC'}]},
}
INK='#090909'; RULE='#999EA7'
def fontkey(font='Times New Roman',bold=False,italic=False):
    return 'M' if font=='Cambria Math' else 'T'+('b' if bold else '')+('i' if italic else '')
def txt(text,size=26,italic=False,bold=False,font='Times New Roman'):
    width=pdfmetrics.stringWidth(text,fontkey(font,bold,italic),size)
    return {'w':width,'els':[{'kind':'text','x':0,'y':0,'text':text,'size':size,'font':font,'bold':bold,'italic':italic,'width':width,'color':INK}]}
def moved(b,x=0,y=0):
    n=deepcopy(b)
    for e in n['els']:
        if e['kind']=='text':e['x']+=x;e['y']+=y
        elif e['kind']=='path':e['points']=[[a+x,c+y] for a,c in e['points']]
    return n
def cat(*parts,gap=0):
    out={'w':0,'els':[]}
    for i,b in enumerate(parts):
        out['els']+=moved(b,out['w'],0)['els'];out['w']+=b['w']+(gap if i<len(parts)-1 else 0)
    return out
def sub(base,index,size=28):
    a=txt(base,size,True); b=txt(index,size*.65,True)
    return cat(a,moved(b,0,size*.22))
def sup(base,power='2',size=26):
    return cat(txt(base,size,True),moved(txt(power,size*.64),0,-size*.42))
def rad(b,size=26):
    # Draw a true vector radical, rather than raster math or font-dependent overbars.
    rw=size*.57; has_sup=any(e.get('kind')=='text' and e.get('y',0)<-size*.2 for e in b['els']); top=-size*(1.14 if has_sup else .82)
    path={'kind':'path','points':[[0,-size*.17],[size*.12,-size*.26],[size*.27,size*.09],[size*.43,top],[rw+b['w']+2,top]],'closed':False,'fill':'none','stroke':INK,'sw':1.35}
    return {'w':rw+b['w']+2,'els':[path]+moved(b,rw,0)['els']}
def put(b,x,y,anchor='middle',group='labels',id='formula'):
    if anchor=='middle':x-=b['w']/2
    elif anchor=='end':x-=b['w']
    for i,e in enumerate(moved(b,x,y)['els']):
        e['group']=group;e['id']=id+f'-{i+1}';E.append(e)
def label(text,x,y,size=26,anchor='middle',italic=False,bold=False,group='labels',id=None):
    put(txt(text,size,italic,bold),x,y,anchor,group,id or text)
def path(points,stroke=INK,sw=1.8,fill='none',closed=False,dash=None,group='connections',id='line'):
    e={'kind':'path','points':points,'closed':closed,'fill':fill,'stroke':stroke,'sw':sw,'group':group,'id':id}
    if dash:e['dash']=dash
    E.append(e)
def arrow(x1,y1,x2,y2,sw=1.8,group='connections',id='arrow',head=12):
    dx,dy=x2-x1,y2-y1;l=math.hypot(dx,dy);ux,uy=dx/l,dy/l;nx,ny=-uy,ux
    bx,by=x2-head*ux,y2-head*uy
    path([[x1,y1],[bx+2*ux,by+2*uy]],sw=sw,group=group,id=id+'-shaft')
    path([[x2,y2],[bx+head*.43*nx,by+head*.43*ny],[bx-head*.43*nx,by-head*.43*ny]],stroke='none',sw=0,fill=INK,closed=True,group=group,id=id+'-head')
def circle(cx,cy,r,fill,stroke,sw=1.7,group='nodes',id='circle'):
    E.append({'kind':'circle','cx':cx,'cy':cy,'r':r,'fill':fill,'stroke':stroke,'sw':sw,'group':group,'id':id})
def node(cx,cy,r,text,kind='blue',size=None,group='nodes',id=None):
    border={'blue':'#07266F','orange':'#542000','purple':'#48147C','pink':'#91082F','gray':'#171717'}[kind]
    name=id or text+f'-{cx}-{cy}'
    circle(cx,cy,r,kind,border,group=group,id=name+'-circle')
    if isinstance(text,str):label(text,cx,cy+(size or r*.96)*.34,size or r*.96,group=group,id=name+'-label')
    else:put(text,cx,cy+8,group=group,id=name+'-label')
def rect(x,y,w,h,fill='none',stroke=INK,sw=1.6,dash=None,group='boxes',id='rect'):
    e={'kind':'rect','x':x,'y':y,'w':w,'h':h,'fill':fill,'stroke':stroke,'sw':sw,'group':group,'id':id}
    if dash:e['dash']=dash
    E.append(e)
def curve(a,b,c,d,steps=22):
    return [[(1-t)**3*a[0]+3*(1-t)**2*t*b[0]+3*(1-t)*t*t*c[0]+t**3*d[0],(1-t)**3*a[1]+3*(1-t)**2*t*b[1]+3*(1-t)*t*t*c[1]+t**3*d[1]] for t in [i/steps for i in range(steps+1)]]
def rounded_rect(x,y,w,h,r=7,**kwargs):
    p=[]
    for cx,cy,start in [(x+w-r,y+r,-90),(x+w-r,y+h-r,0),(x+r,y+h-r,90),(x+r,y+r,180)]:
        p += [[cx+r*math.cos(math.radians(start+i*90/12)),cy+r*math.sin(math.radians(start+i*90/12))] for i in range(13)]
    path(p,closed=True,**kwargs)

def svg(scene,dest):
    esc=lambda s:html.escape(str(s),quote=True)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<title>Exposure structure and competition update</title>',
         '<desc>Editable vector reconstruction. Every label remains live text. Unit variance illustration; fixed N=6 before and after one C-for-D replacement.</desc>','<defs>']
    for name,g in GRADS.items():
        out.append(f'<linearGradient id="{name}" x1="0" y1="0" x2="0" y2="1">')
        out += [f'<stop offset="{s["offset"]*100}%" stop-color="{s["color"]}"/>' for s in g['stops']]
        out.append('</linearGradient>')
    out+=['</defs>','<rect width="1200" height="770" fill="#FFFFFF"/>']
    current=None
    for i,e in enumerate(scene['elements']):
        if e['group']!=current:
            if current is not None:out.append('</g>')
            current=e['group'];out.append(f'<g id="group-{esc(current)}-{i}" data-layer="{esc(current)}">')
        attrs=f'id="{esc(e["id"])}-{i}"'
        if e['kind']=='text':
            out.append(f'<text {attrs} x="{e["x"]:.4f}" y="{e["y"]:.4f}" font-family="{esc(e["font"])}, serif" font-size="{e["size"]}" font-weight="{"bold" if e["bold"] else "normal"}" font-style="{"italic" if e["italic"] else "normal"}" fill="{e["color"]}" xml:space="preserve" style="font-kerning:none">{esc(e["text"])}</text>')
            continue
        fill='url(#'+e['fill']+')' if e['fill'] in GRADS else e['fill']
        attrs+=f' fill="{fill}" stroke="{e["stroke"]}" stroke-width="{e["sw"]}" stroke-linejoin="round" stroke-linecap="round"'
        if e.get('dash'):attrs+=' stroke-dasharray="'+' '.join(map(str,e['dash']))+'"'
        if e['kind']=='circle':out.append(f'<circle {attrs} cx="{e["cx"]}" cy="{e["cy"]}" r="{e["r"]}"/>')
        elif e['kind']=='rect':out.append(f'<rect {attrs} x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}"/>')
        elif e['kind']=='path':
            d='M '+' L '.join(f'{x:.3f},{y:.3f}' for x,y in e['points'])+(' Z' if e['closed'] else '')
            out.append(f'<path {attrs} d="{d}"/>')
    out+=['</g>','</svg>'];dest.write_text('\n'.join(out),encoding='utf-8')

def render_pdf(scene,dest):
    # Vector PDF at a compact 10.06 x 7.54 in size; source coordinates map 1px to 0.5pt.
    c=canvas.Canvas(str(dest),pagesize=(W*.5,H*.5),pageCompression=1)
    c.setTitle('Figure 1 — Exposure structure and competition update')
    c.setAuthor('Scientific schematic reconstructed from the supplied reference')
    c.scale(.5,.5)
    for e in scene['elements']:
        c.saveState()
        if e['kind']=='text':
            c.setFont(fontkey(e['font'],e['bold'],e['italic']),e['size'])
            c.setFillColor(HexColor(e['color']));c.drawString(e['x'],H-e['y'],e['text']);c.restoreState();continue
        p=c.beginPath()
        if e['kind']=='circle':
            p.circle(e['cx'],H-e['cy'],e['r']);bounds=(e['cx']-e['r'],e['cy']-e['r'],2*e['r'],2*e['r'])
        elif e['kind']=='rect':p.rect(e['x'],H-e['y']-e['h'],e['w'],e['h']);bounds=(e['x'],e['y'],e['w'],e['h'])
        else:
            p.moveTo(e['points'][0][0],H-e['points'][0][1])
            for x,y in e['points'][1:]:p.lineTo(x,H-y)
            if e['closed']:p.close()
            xs=[a[0] for a in e['points']];ys=[a[1] for a in e['points']];bounds=(min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys))
        fill=e['fill'];hasfill=fill!='none'
        if fill in GRADS:
            c.saveState();c.clipPath(p,stroke=0,fill=0)
            x,y,w,h=bounds;g=GRADS[fill]
            c.linearGradient(x,H-y,x,H-y-h,[HexColor(s['color']) for s in g['stops']],[s['offset'] for s in g['stops']])
            c.restoreState();hasfill=False
        elif hasfill:c.setFillColor(HexColor(fill))
        stroke=e['stroke']!='none' and e['sw']>0
        if stroke:c.setStrokeColor(HexColor(e['stroke']));c.setLineWidth(e['sw']);c.setLineCap(1);c.setLineJoin(1)
        if e.get('dash'):c.setDash(e['dash'])
        c.drawPath(p,stroke=int(stroke),fill=int(hasfill));c.restoreState()
    c.showPage();c.save()

