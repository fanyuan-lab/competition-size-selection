"""A lighter two-tier layout, preserving the original figure's visual language."""
from vector_core import *

# A. Both structures share a source row and an individual row.
label('A',30,38,30,anchor='start',bold=True,group='panel-headings')
label('Exposure structure',70,38,28,anchor='start',bold=True,group='panel-headings')
label('Matched marginals and C–D law',1155,38,22,anchor='end',group='matching')
label('Common / private',300,92,28,bold=True,group='common-private')
label('Strategy-shared',920,92,28,bold=True,group='strategy-shared')
path([[611,80],[611,408]],stroke='#BCBEC3',sw=1.1,group='dividers',id='vertical')
path([[30,433],[1170,433]],stroke='#BCBEC3',sw=1.1,group='dividers',id='horizontal')

g='common-private'
path([[221,153],[400,153]],sw=1.6,dash=[6,4],group=g,id='source-correlation')
put(cat(txt('Corr = ',21),txt('ω',23,True)),310,137,group=g,id='source-correlation-label')
for i,p in enumerate([(178,179,147,224),(207,179,237,224),(415,179,385,224),(444,179,475,224)]):arrow(*p,group=g,id=f'common-loading-{i}',head=10)
for i,x in enumerate([142,242,380,480]):arrow(x,337,x,279,group=g,id=f'private-loading-{i}',head=10)
node(192,153,29,sub('ξ','C',29),'purple',group=g,id='xi-C')
node(430,153,29,sub('ξ','D',29),'purple',group=g,id='xi-D')
for x,s,k in [(142,'C','blue'),(242,'C','blue'),(380,'D','orange'),(480,'D','orange')]:node(x,252,26,s,k,27,group=g)
for x,s in [(142,'C1'),(242,'C2'),(380,'D1'),(480,'D2')]:node(x,362,25,sub('ε',s,25),'gray',group=g,id='epsilon-'+s)
put(cat(txt('κ',23,True),rad(txt('q',23,True),23)),124,204,group=g,id='C-common-coefficient')
put(rad(txt('q',23,True),23),497,204,group=g,id='D-common-coefficient')
put(rad(cat(txt('1 − ',22),sup('κ',size=22),txt('q',22,True)),22),192,317,group=g,id='C-private-coefficient')
put(rad(cat(txt('1 − ',22),txt('q',22,True)),22),430,317,group=g,id='D-private-coefficient')

g='strategy-shared'
path([[829,153],[1019,153]],sw=1.6,dash=[6,4],group=g,id='source-correlation')
put(cat(txt('Corr = ',21),txt('ωκq(x)',23,True)),924,137,group=g,id='source-correlation-label')
for i,p in enumerate([(786,179,754,224),(814,179,846,224),(1034,179,1002,224),(1062,179,1094,224)]):arrow(*p,group=g,id=f'shared-loading-{i}',head=10)
node(800,153,29,sub('z','C',29),'purple',group=g,id='z-C')
node(1048,153,29,sub('z','D',29),'pink',group=g,id='z-D')
for x,s,k in [(750,'C','blue'),(850,'C','blue'),(998,'D','orange'),(1098,'D','orange')]:node(x,252,26,s,k,27,group=g)

# The competition comparison occupies the formerly empty right-hand space.
g='competition-scope'
label('Comparing structures',924,323,23,group=g,id='title')
path([[924,340],[924,402]],stroke='#C8C9CD',sw=1,group=g,id='separator')
put(cat(txt('m',24,True),txt(' = 2',24)),809,357,group=g,id='m2')
put(cat(txt('m',24,True),txt(' ≥ 3',24)),1038,357,group=g,id='m3')
label('same strategy-transition',809,386,20,group=g,id='m2-result-line1')
label('law',809,409,20,group=g,id='m2-result-line2')
label('can differ',1038,389,21,group=g,id='m3-result')

# B. Four evenly spaced visual stages: population, weighted candidates, parent, population.
g='workflow'
label('B',30,476,30,anchor='start',bold=True,group='panel-headings')
label('Competition update',70,476,28,anchor='start',bold=True,group='panel-headings')

def population(cx,cy,initial=True):
    g='initial-population' if initial else 'updated-population'
    circle(cx,cy,64,'#FFFFFF',INK,1.6,group=g,id='boundary')
    pts=[(-35,-16,'C'),(0,-31,'D'),(35,-16,'C'),(-35,25,'D'),(0,18,'C'),(35,25,'D' if initial else 'C')]
    for i,(dx,dy,s) in enumerate(pts):node(cx+dx,cy+dy,16.5,s,'blue' if s=='C' else 'orange',21,group=g,id=f'individual-{i+1}-{s}')
population(110,607,True)
population(1080,607,False)
label('x',110,528,27,italic=True,group='initial-population',id='frequency')
put(cat(txt('x′',25,True),txt(' = ',25),txt('x',25,True),txt(' + 1/',25),txt('N',25,True)),1080,528,group='updated-population',id='frequency')
label('Population',110,707,24,group='initial-population',id='caption')
arrow(188,607,299,607,sw=1.9,group=g,id='sample')
label('Sample',243,585,24,group=g,id='sample-label')

g='weighted-candidates'
label('Common/private example',410,528,21,group=g,id='example-label')
for i,(x,s,h) in enumerate([(340,'C',25),(410,'C',40),(480,'D',25)]):
    node(x,566,23,s,'blue' if s=='C' else 'orange',25,group=g,id=f'candidate-{i+1}')
    rect(x-14,636-h,28,h,'blue' if s=='C' else 'orange','#07266F' if s=='C' else '#542000',1.3,group=g,id=f'weight-{i+1}')
path([[317,636],[503,636]],sw=.9,group=g,id='weight-baseline')
put(cat(txt('m',24,True),txt(' = 3',24)),410,670,group=g,id='scope')
put(cat(sub('F','a',25),txt(' = exp(',25),txt('β',25,True),sub('π','i',25),txt(' + ',25),txt('σ',25,True),sub('z','a',25),txt(')',25)),410,712,group=g,id='weight-formula')

g='selection'
arrow(526,607,707,607,sw=1.9,group=g,id='select')
label('Select',616,585,24,group=g,id='select-label')
put(cat(sub('p','a',23),txt(' =',23)),578,664,group=g,id='probability-label')
put(sub('F','a',23),644,645,group=g,id='probability-numerator')
path([[618,653],[670,653]],sw=1.3,group=g,id='probability-bar')
put(cat(txt('∑',25,font='Cambria Math'),moved(txt('b',13,True),-1,7),sub('F','b',23)),644,679,group=g,id='probability-denominator')
circle(750,607,32,'#FFFFFF',INK,1.6,group='chosen-parent',id='halo')
node(750,607,23,'C','blue',25,group='chosen-parent',id='parent')
label('Parent',750,674,24,group='chosen-parent',id='caption')

g='workflow'
arrow(795,607,992,607,sw=1.9,group=g,id='replace')
label('Replace',893,585,24,group=g,id='replace-label')
label('uniform target',893,650,22,group=g,id='target-label')
p=[[1080,686],[1080,706]]+curve([1080,706],[1080,727],[1072,739],[1052,739])+[[136,739]]+curve([136,739],[112,739],[110,730],[110,723])
path(p,sw=1.4,group=g,id='repeat-loop')
arrow(110,726,110,718,sw=1.4,head=9,group=g,id='repeat-head')

SCENE={'width':W,'height':H,'elements':E,'gradients':GRADS,'metadata':{'revision':'simplified two-tier layout','populationCounts':{'initial':{'C':3,'D':3},'updated':{'C':4,'D':2}},'allArtworkNativeVector':True}}
(BUILD/'scene.json').write_text(json.dumps(SCENE,ensure_ascii=False,indent=2),encoding='utf-8')
svg(SCENE,ROOT/'Figure1.svg')
render_pdf(SCENE,ROOT/'Figure1.pdf')
doc=fitz.open(ROOT/'Figure1.pdf')
doc[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(str(ROOT/'Figure1.png'))
doc[0].get_pixmap(matrix=fitz.Matrix(4,4),alpha=False).save(str(BUILD/'Figure1_preview_2x.png'))
(BUILD/'vector_validation.json').write_text(json.dumps({'elements':len(E),'textObjects':sum(e['kind']=='text' for e in E),'rasterImages':len(doc[0].get_images()),'canvas':[W,H]},indent=2),encoding='utf-8')
print(json.dumps({'scene':str(BUILD/'scene.json'),'elements':len(E)},ensure_ascii=False))
