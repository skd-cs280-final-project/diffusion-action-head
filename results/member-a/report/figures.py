from pathlib import Path
import csv,os
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
folder=root/'analysis/figures'
def read(name):
    with (folder/name).open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def ft(b=False):
    path=os.getenv('CJK_BOLD' if b else 'CJK_REGULAR','C:/Windows/Fonts/'+('msyhbd.ttc' if b else 'msyh.ttc'))
    return FontProperties(fname=path)
ink='#142B42';muted='#455F72';line='#D6E1E8';teal='#00685D'
palette=['#7F7F7F','#0072B2','#E69F00','#009E73','#CC79A7']
names=['原始 AeroVLA','扩散头 best','联合初始化','联合 1,000 步','联合 final']
def label(fig,x,y,s,size=12,bold=False,color=ink,align='left'):
    return fig.text(x,y,s,fontsize=size,fontproperties=ft(bold),color=color,va='center',ha=align)
def rule(fig,y):fig.add_artist(Rectangle((.045,y),.91,.0013,transform=fig.transFigure,facecolor=line,edgecolor='none'))
def head(fig,lab,title,right,leg=True):
    label(fig,.045,.954,lab,12,True,teal)
    label(fig,.955,.954,right,12,True,'#965026',align='right')
    label(fig,.045,.902,title,23,True)
    if leg:
        for j,nm in enumerate(names):
            x=.055+j*.184
            fig.add_artist(Rectangle((x,.839),.013,.019,transform=fig.transFigure,facecolor=palette[j],edgecolor=ink,lw=.6))
            label(fig,x+.02,.85,f'M{j}  '+nm,12,True)
        rule(fig,.82)
def export(fig,stem):
    for ext in ['png','pdf','svg']:
        fig.savefig(folder/(stem+'.'+ext),dpi=300,facecolor='white',metadata={'Creator':'CS280 | Navigation evaluation'})
    with Image.open(folder/(stem+'.png')) as im:
        assert im.info['dpi'][0]>=299 and im.getextrema()[-1]==(255,255)
        print(stem,im.size)
    (root/'work').mkdir(exist_ok=True)
    fig.savefig(root/'work'/(stem+'.png'),dpi=85,facecolor='white')
    plt.close(fig)
def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',which='both',length=0,colors=muted,labelsize=10)
    ax.grid(axis='y',color=line,lw=.75)
    ax.set_axisbelow(True)
    ax.axhline(0,color=muted,lw=1)
def v01():
    vs=read('V01-source-partial.csv')
    fig=plt.figure(figsize=(18,11))
    head(fig,'V01    /    全组闭环导航评测','联合初始化模型总体成功率最高，原始模型在未见地图上领先','PARTIAL     15,023 / 15,025 次')
    for i,(col,title) in enumerate(zip(['SR_pct','OSR_pct','SPL_pct_approx','NE_m_approx'],['导航成功率  SR  (%)  ↑','Oracle 成功率  OSR  (%)  ↑','路径加权成功率  SPL  (%)  ↑','终点距离误差  NE  (m)  ↓'])):
        top=.778-.334*(i//2);left=.062+.464*(i%2)
        label(fig,left-.015,top,'ABCD'[i]+'    '+title,14,True)
        ax=fig.add_axes([left,top-.234,.427,.205])
        style(ax)
        ax.set_ylim(0,100);ax.set_yticks([0,25,50,75,100])
        ax.set_xlim(-.53,3.53)
        ax.set_xticks(range(4),['总体','已见','未见物体','未见地图'],fontproperties=ft(True))
        ax.tick_params(axis='x',pad=19,labelsize=11)
        for j,r in enumerate(vs):
            v=float(r[col]);k=j%5;x=j//5+(k-2)*.174
            ax.bar(x,v,width=.153,color=palette[k],edgecolor='#2A4154',lw=.42,zorder=2)
            ax.text(x,v+1.3,f'{v:.1f}',ha='center',va='bottom',fontsize=9.1,color=ink,fontweight='medium')
            ax.text(x,-.035,'M'+str(k),ha='center',va='top',fontsize=8.6,color=muted,transform=ax.get_xaxis_transform())
    rule(fig,.146)
    label(fig,.045,.118,'有效样本数 n',12,True)
    for j,split in enumerate(['总体','已见','未见物体','未见地图']):
        x=.205+j*.194
        label(fig,x,.118,split,11.5,True)
        label(fig,x,.091,' / '.join(str(r['n']) for r in vs[j*5:j*5+5]),10.6,False,muted)
    label(fig,.045,.091,'按 M0 至 M4 排列',10.6,False,muted)
    label(fig,.045,.041,'M2 已见、M4 未见地图各缺 1 次。SPL 与 NE 含 B 已舍入的分组均值，按有效样本数加权，结果为近似值。',11,False,muted)
    export(fig,'V01')
def scenes():
    fig=plt.figure(figsize=(16,9.6))
    data=read('A-scenes.csv')
    head(fig,'成员 A    /    6 组场景划分','五个模型在六组场景中的成功率与路径效率','5,010 / 5,010 次')
    labels=['Town07 · 未见物体','Town07 · 已见','ModernCityMap · 已见','纽约 · 未见物体','纽约 · 已见','ModularPark · 未见地图']
    for j,lab in enumerate(labels):
        y=.702-(j+.5)*.082
        label(fig,.045,y,lab,11.5,True)
        label(fig,.292,y,'n = '+data[j*5]['full_n'],11,False,muted,align='right')
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('sea',['#f3f8fb','#9ccfd3','#18647a','#082743'])
    for i,col in enumerate(['full_SR_pct','full_SPL_pct']):
        left=.32+.331*i
        label(fig,left,.773,['成功率  SR  (%)  ↑','路径加权成功率  SPL  (%)  ↑'][i],14,True)
        ax=fig.add_axes([left,.21,.303,.492])
        vals=np.array([float(row[col]) for row in data]).reshape(6,5)
        ax.imshow(vals,vmin=0,vmax=100,cmap=cmap,aspect='auto')
        ax.set_axis_off()
        for k in range(5):
            label(fig,left+(k+.5)*.303/5,.724,'M'+str(k),11,True,align='center')
            for j in range(6):
                v=vals[j,k]
                ax.text(k,j,f'{v:.2f}',ha='center',va='center',color='white' if v>=58 else '#0b2438',fontweight='bold',fontsize=12)
        for j in range(1,6):ax.axhline(j-.5,color='white',lw=2)
        for j in range(1,5):ax.axvline(j-.5,color='white',lw=2)
    cb=fig.add_axes([.32,.162,.634,.015]);cb.imshow(np.linspace(0,100,256)[None,:],aspect='auto',cmap=cmap,extent=[0,100,0,1]);cb.set_yticks([]);cb.set_xticks([0,25,50,75,100]);cb.tick_params(length=0,colors=muted);cb.spines[:].set_visible(False)
    label(fig,.045,.161,'两幅图共用 0–100% 色标',11,True)
    label(fig,.045,.069,'纽约为 NYCEnvironmentMegapa。每行 n 为单个模型的任务数。Town07 未见物体仅有 11 条任务，单次成功会改变 9.09 个百分点。',11,False,muted)
    export(fig,'A-scenes')
def v04():
    vs=read('V04-partial.csv')
    fig=plt.figure(figsize=(15,10))
    head(fig,'V04    /    联合检查点离线评测','已核验的 17 个检查点中，初始化模型的动作误差最低','PARTIAL    17 / 25 个检查点',False)
    label(fig,.045,.846,'圆点为 C 的结果，方点为 A 的结果。浅灰竖带表示 当前缺少的检查点。',11.5,False,muted)
    for i,(col,title) in enumerate(zip(['noise_mse','action_mse','land_f1_pct'],['噪声预测 MSE  ↓','归一化动作 MSE  ↓','LAND F1  (%)  ↑'])):
        top=.79-i*.222
        label(fig,.045,top,title,13,True)
        ax=fig.add_axes([.098,top-.164,.85,.141])
        ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=muted,labelsize=10)
        ax.grid(axis='y',color=line,lw=.85)
        xs=[int(x['step'])/1000 for x in vs]
        ys=[float(x[col]) if x[col] else float('nan') for x in vs]
        for x,y in zip(xs,ys):
            if not np.isfinite(y):ax.axvspan(x-.25,x+.25,color='#e6ecf0',lw=0)
        ax.plot(xs,ys,color='#627d8d',lw=1.4)
        for owner,color,marker in [('A','#0072B2','s'),('C','#B04A15','o')]:
            pts=[j for j,r in enumerate(vs) if r['owner']==owner]
            ax.scatter([xs[j] for j in pts],[ys[j] for j in pts],s=62,marker=marker,c=color,edgecolors='white',linewidths=.8,zorder=5)
        best=int(np.nanargmax(ys) if i==2 else np.nanargmin(ys))
        ax.annotate(f'{ys[best]:.2f}%' if i==2 else f'{ys[best]:.5f}',(xs[best],ys[best]),xytext=(9,-6 if i!=2 else 3),textcoords='offset points',color=ink,fontweight='bold',fontsize=10.5)
        ax.set_xlim(-.3,23.5);ax.margins(y=.19)
        ax.set_xticks([*range(0,23,2),23.08])
        ax.set_xticklabels([] if i<2 else [*map(str,range(0,23,2)),'23.08'])
    label(fig,.525,.108,'联合训练步数（千步）',11.5,True,align='center')
    label(fig,.045,.048,'固定验证集 41,176 帧，seed 42，去噪 10 步。仅连接相邻且已有实测值的检查点。离线误差不能直接代替闭环导航成功率。',11,False,muted)
    export(fig,'V04-partial')
if __name__=='__main__':
    with mpl.rc_context({'pdf.fonttype':42,'svg.fonttype':'path','font.family':'DejaVu Sans','axes.unicode_minus':False}):
        v01();scenes();v04()
