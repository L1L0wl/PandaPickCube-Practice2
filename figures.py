"""Render figures from the saved TensorBoard data and fixed evaluation starts."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.colors import LinearSegmentedColormap
from series import ROOT,EXPS

figdir=ROOT/'figures'
figdir.mkdir(exist_ok=True)
navy='#142f42'
grey='#526878'
line='#d7e2e6'
teal='#00776f'
orange='#bc5529'
blue='#2d5fa0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':line,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,
 'axes.axisbelow':True,'figure.facecolor':'#ffffff','axes.facecolor':'#ffffff',
 'axes.titleweight':'bold','axes.titlecolor':navy,'grid.color':line,'grid.linewidth':0.65})
folders=[ROOT/'results'/name for name in EXPS]
labels=['Базовая модель','500 итераций','Вес цели 40','Вес позы 30','Вес цели 4']
get=lambda root,t:json.loads((root/(t+'.json')).read_text())
train=[get(p,'training') for p in folders]
ev=[get(p,'evaluation') for p in folders]
curves=[]
for folder in folders:
    with (folder/'curve.csv').open() as f:
        rows=list(csv.DictReader(f))
    curves.append((np.array([int(r['iteration']) for r in rows]),
                   np.array([float(r['mean_reward']) for r in rows])))

def ru(x):
    return f'{x:,.2f}'.replace(',',' ').replace('.',',')

def finish(fig,name):
    fig.savefig(figdir/(name+'.png'),dpi=160,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(10.5,4.45))
for idx,col in [(0,teal),(1,orange)]:
    steps,v=curves[idx]
    ax.plot(steps,v,color=col,lw=.8,alpha=.3)
    ax.plot(steps[19:],np.convolve(v,np.ones(20)/20,mode='valid'),color=col,lw=2.3,label=labels[idx])
    ax.scatter(steps[-1],v[-1],s=44,facecolor=col,edgecolor='white',zorder=4)
    ax.annotate(ru(v[-1]),(steps[-1],v[-1]),xytext=(-8,14 if idx==0 else -25),
          textcoords='offset points',ha='right',color=col,fontweight='bold',bbox=dict(fc='white',ec='none',pad=1.5))
ax.set_xlim(0,1020)
ax.set_ylim(0,max(curves[0][1].max(),curves[1][1].max())*1.16)
ax.set_xlabel('Итерация PPO (отсчёт с нуля)')
ax.grid(axis='y')
ax.xaxis.set_major_locator(mt.MultipleLocator(100))
ax.legend(loc='lower right',frameon=False)
ax.set_title('Как менялась награда при разной длительности обучения',loc='left',pad=30,fontsize=15)
ax.text(0,1.025,'Train/mean_reward из TensorBoard. Тонкие линии — исходные значения, толстые — среднее за 20 итераций.',
        transform=ax.transAxes,fontsize=9.5,color=grey)
finish(fig,'scale')

fig,axes=plt.subplots(1,2,figsize=(10.8,3.9),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(wspace=.20,top=.76)
fig.text(.003,.97,'Награда при обучении и точность переноса куба',fontsize=15,weight='bold')
fig.text(.003,.888,'Каждый запуск проверен на одних и тех же десяти стартах. Для успеха нужно закончить ближе 5 см к цели.',fontsize=9.5,color=grey)
for j,ax in enumerate(axes):
    vals=[x['mean_reward'] for x in train] if j==0 else [x['successes'] for x in ev]
    m=max(vals)
    y=np.arange(len(vals))
    ax.set_ylim(len(vals)-.47,-.57)
    ax.set_xlim(0,m*1.31)
    ax.set_yticks(y,labels if j==0 else ['']*len(vals))
    ax.tick_params(axis='y',length=0,pad=11,colors=navy)
    ax.barh(y,vals,height=.48,color=(blue if j==0 else teal))
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.axvline(0,color=line,lw=1.2)
    ax.set_title('Последняя средняя награда' if j==0 else 'Успешные переносы',loc='left',fontsize=11,pad=6)
    for i,v in enumerate(vals):
        ax.text(v+.033*m,i,ru(v) if j==0 else f'{v}/10',ha='left',va='center',fontsize=10.5,weight='bold')
finish(fig,'metrics')

distance=np.array([[ep['final_error_m']*100 for ep in get(folder,'motion')['episodes']] for folder in folders])
fig,ax=plt.subplots(figsize=(10.7,3.25))
ax.set_title('Расстояние от куба до цели в конце эпизода, см',loc='left',pad=46,fontsize=15)
ax.text(0,1.12,'Зелёный фон — успех, оранжевый — промах. Вверху указаны начальные значения генератора.',transform=ax.transAxes,color=grey,fontsize=9.5)
ax.imshow(distance>=5,cmap=LinearSegmentedColormap.from_list('result',['#d9f3eb','#ffe5d4']),vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(10),[str(i) for i in range(42,52)])
ax.set_yticks(range(5),labels)
ax.xaxis.tick_top()
ax.tick_params(length=0,pad=8)
ax.set_xticks(np.arange(10)-.5,minor=True)
ax.set_yticks(np.arange(5)-.5,minor=True)
ax.tick_params(which='minor',length=0)
ax.grid(which='minor',color='white',linewidth=2.5)
for i,j in np.ndindex(distance.shape):
    v=distance[i,j]
    ax.text(j,i,f'{v:.2f}'.replace('.',','),ha='center',va='center',fontsize=10,
            color='#005247' if v<5 else '#8e3517')
finish(fig,'distance')
