from figures import plt,mpl,read,export,head,label,rule,muted,ink,line,ft
import numpy as np
with mpl.rc_context({'pdf.fonttype':42,'svg.fonttype':'path','font.family':'DejaVu Sans'}):
    b=read('B-history.csv')
    fig=plt.figure(figsize=(15,10))
    head(fig,'V04    /    补充材料 · B 的历史验证记录','固定 512 帧上的八个联合检查点','训练监控子集    /    355 条轨迹',False)
    label(fig,.045,.848,'同一组 512 帧中仅有 13 个 LAND 正例。第 8,000 步和第 14,000 步各漏检 1 个，其余六个检查点均识别出全部正例。',12,False,muted)
    rule(fig,.817)
    x=[int(r['checkpoint'][-6:]) for r in b[1:]]
    for i,(key,title) in enumerate([('noise_mse','噪声 MSE  ↓'),('normalized_continuous_mse','归一化动作 MSE  ↓'),('LAND_F1','LAND F1  (%)  ↑')]):
        yy=.63-i*.193
        ax=fig.add_axes([.219,yy,.711,.133])
        y=np.array([float(r[key]) for r in b[1:]])*(100 if i==2 else 1)
        ax.spines[:].set_visible(False);ax.grid(axis='y',color=line);ax.set_axisbelow(True)
        ax.set_ylim(min(y)-.25*np.ptp(y),max(y)+.4*np.ptp(y));ax.set_xlim(900,24100)
        ax.plot(x,y,marker='o',color=['#0072B2','#007F66','#944714'][i],lw=2,ms=8,markeredgecolor='white')
        for xx,yy1 in zip(x,y):
            ax.annotate(f'{yy1:.2f}' if i==2 else f'{yy1:.5f}',(xx,yy1),xytext=(0,9),textcoords='offset points',ha='center',fontsize=10,color=ink)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{xx:,}' for xx in x] if i==2 else [])
        ax.tick_params(length=0,colors=muted,labelsize=10)
        label(fig,.045,yy+.067,title,12,True)
    label(fig,.568,.182,'联合训练步数',12,True,align='center')
    rule(fig,.143)
    label(fig,.045,.108,'独立参考  ·  diffusion_head_best',12,True)
    label(fig,.32,.108,'历史全量验证  /  41,176 帧    ·    噪声 MSE 0.02927    ·    动作 MSE 0.01798    ·    LAND F1 92.63%',11,False,ink)
    label(fig,.045,.053,'来源为权重自带的 last_validation。子集结果只用于八个检查点之间的描述性比较，未用于填补 V04 全量曲线的缺失点。',11,False,muted)
    export(fig,'V04-B-monitor')