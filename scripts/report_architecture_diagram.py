"""Draw the implemented network, without changing the model or its weights."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = Path('.tmp_mpl/latest_report/architecture.png')
fig, ax = plt.subplots(figsize=(12, 7.6))
ax.set(xlim=(0,12), ylim=(0,8)); ax.axis('off')
def box(x,y,w,h,text,color='#e8eff5',size=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',facecolor=color,edgecolor='#586471'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size)
def arrow(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#586471',lw=1.4))
ax.text(6,7.7,'Detector YOLO-like implementado',ha='center',fontsize=18,weight='bold')
ax.text(6,7.35,'10.186.595 parámetros · 33 convoluciones · 30 BatchNorm · SiLU',ha='center',fontsize=11)
labels=['Entrada RGB\n320 × 320 × 3','Stem: dos Conv 3×3\nstrides 1 y 2\n160 × 160 × 32',
        'Etapa 2\n1 bloque residual\n80 × 80 × 64','Etapa 3\n2 bloques residuales\n40 × 40 × 128',
        'Etapa 4\n2 bloques residuales\n20 × 20 × 256','Etapa 5\n1 bloque residual\n10 × 10 × 512']
for i,t in enumerate(labels):
    box(.12+i*2,5.9,1.73,1.05,t,size=9)
    if i<5: arrow((1.88+i*2,6.42),(2.08+i*2,6.42))
box(.3,4.65,11.4,.7,'Cada etapa comienza con Conv 3×3, stride 2.\nBloque residual: Conv 1×1 → Conv 3×3 + suma de la entrada. No hay división CSP.',size=11)
box(.3,3.15,11.4,1,'Neck FPN/PAN\nRuta descendente: proyecciones 1×1 + upsampling + concatenación + Conv 3×3\nRuta ascendente: Conv stride 2 + concatenación + Conv 3×3',size=11)
for x in (7,9,11): arrow((x,5.85),(x,5.4))
arrow((6,4.6),(6,4.2))
for x,t in [(1.2,'Head P3\n40 × 40 × 65'),(4.7,'Head P4\n20 × 20 × 65'),(8.2,'Head P5\n10 × 10 × 65')]:
    box(x,1.85,2.6,.8,t,'#f2e8e8',11); arrow((x+1.3,3.1),(x+1.3,2.7))
box(.3,.45,11.4,.9,'2.100 candidatas · 65 valores por celda: 4 caja + 1 objectness + 60 clases\nSalida: candidata con mayor sigmoid(objectness) × max softmax(clases)\nAdamW · learning rate inicial 0,0005 · weight decay 0,0005',size=11)
for x in (2.5,6,9.5): arrow((x,1.8),(x,1.4))
fig.tight_layout(); out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,dpi=180,bbox_inches='tight'); plt.close(fig)
print(out)
