"""Render V06/V07 from the returned case ZIP. No inference or extraction to disk."""
import argparse,io,json,math,hashlib,csv,zipfile
from figures import plt, label, np, Image, palette, names, root, folder, read, ft, ink, muted, mpl
from pathlib import Path

def build(src,output=folder,preview=False):
    def emit(fig,name):
        if preview:
            fig.canvas.draw()
        else:
            for ext in ['png','pdf']:
                fig.savefig(output/(name+'.'+ext),dpi=300,facecolor='white')
        (root/'work').mkdir(exist_ok=True)
        fig.savefig(root/'work'/(name+'.png'),dpi=76)
        plt.close(fig)
    ref=json.loads((root/'给C/reference.json').read_text(encoding='utf8'))
    plan=read('V06-selected.csv')
    tagged=[]
    with zipfile.ZipFile(src) as arc:
        if len(arc.namelist())!=102 or len(set(arc.namelist()))!=102:raise ValueError('Expected 102 unique files')
        if sum(i.file_size for i in arc.infolist())>1024**3:raise ValueError('Unexpected archive size')
        def get(k):return arc.read(k)
        def tab(k):return list(csv.DictReader(io.StringIO(get(k).decode())))
        checks={k:v for v,k in (s.split('  ',1) for s in get('SHA256SUMS').decode().splitlines())}
        if set(checks)!=set(arc.namelist())-{'SHA256SUMS'}:raise ValueError('Missing checksum')
        for k,v in checks.items():
            if hashlib.sha256(get(k)).hexdigest()!=v:raise ValueError(k)
        frames=tab('frames.csv')
        if len(frames)!=40:raise ValueError('Frame count')
        for case in ['success','failure']:
            group=[x for x in plan if x['M1_case']==case]
            uid=group[0]['trajectory_uuid']
            pair='成功' if case=='success' else '未成功'
            refpts=np.array(ref[uid],float)
            tracks=[];views=[]
            for j,r in enumerate(group):
                model=r['model_id'];prefix=uid+'/'+model+'/'
                data=tab(prefix+'positions.csv')
                if [int(d['frame']) for d in data]!=list(range(len(data))):raise ValueError(prefix)
                pts=np.array([[d[k] for k in 'xyz'] for d in data],float)
                if not np.isfinite(pts).all() or abs(np.linalg.norm(pts[-1]-refpts[-1])-float(r['ne_m']))>.01:raise ValueError('Position check failed: '+prefix)
                tracks.append(pts)
                fs=[p for p in frames if p['uuid']==uid and p['model_id']==model]
                if [p['selection'] for p in fs]!=['first','max_interior_xy','penultimate','last']:raise ValueError(prefix)
                for p in fs:
                    for camera in ['frontcamera','downcamera']:
                        if not p[camera].startswith(prefix+camera+'/') or int(Path(p[camera]).stem)!=int(p['frame']):raise ValueError(p[camera])
                        with Image.open(io.BytesIO(get(p[camera]))) as im: im.verify()
                views.append(fs)
                tagged.append(dict(case=case,uuid=uid,model=model,run=r['run_id'],attempt=r['accepted_attempt_id'],result=r['accepted_result_dir'],start_warning=r['start_warning'],resumed=r['resumed'],frames=[i['frame'] for i in fs]))
            fig=plt.figure(figsize=(17,7.2))
            label(fig,.042,.93,'V06    /    纽约已见场景     ·     M1 '+pair+'案例',19,True)
            label(fig,.042,.86,uid+'     /     世界坐标 XY（米）     /     黑虚线为参考轨迹，圆点为起点，叉号为末点',11)
            allpts=np.vstack([*tracks,refpts])[:,:2]
            center=(allpts.min(axis=0)+allpts.max(axis=0))/2
            rad=max(float(np.ptp(allpts,axis=0).max())*.56,1)
            rxy=np.stack([center-rad,center+rad]).T
            for j,(pts,r) in enumerate(zip(tracks,group)):
                ax=fig.add_axes([.044+j*.19,.26,.16,.46])
                ax.set_aspect('equal',adjustable='box');ax.set_xlim(*rxy[0]);ax.set_ylim(*rxy[1])
                ax.grid(color='#dce5eb',linewidth=.5)
                for tr,color,style in [(refpts,'#151515','--'),(pts,palette[j],'-')]:
                    ax.plot(*tr[:,:2].T,style,c=color,lw=1.6)
                    for idx,mark in [(0,'o'),(-1,'X')]:
                        ax.scatter(*tr[idx,:2],marker=mark,s=49,c=color,edgecolor='white',lw=.65,zorder=4)
                ax.tick_params(labelsize=8)
                label(fig,.124+j*.19,.754,f'M{j}  '+('成功' if r['success']=='1' else '未成功'),13,True,align='center')
                label(fig,.124+j*.19,.223,f"NE {float(r['ne_m']):.2f} m   /   SPL {float(r['spl_percent']):.2f}%",10,align='center')
            label(fig,.044,.103,'同一坐标范围，保留实际起点偏移。参考末点不代表真实目标。连线只表示已保存的位置序列。',11,False,muted)
            emit(fig,'V06-'+case)
            fig=plt.figure(figsize=(18,13.6))
            label(fig,.033,.957,'V07    /    纽约已见场景     ·     M1 '+pair+'案例',20,True)
            label(fig,.033,.916,uid+'    /    每组左图为前视，右图为下视。各模型按独立记录帧取图，不表示时间同步。',12)
            for k,title in enumerate(['首个可用帧','中段最大 XY 偏离','倒数第二个图像帧','末个可用帧']):
                label(fig,.228+.214*k,.863,title,13,True,align='center')
            for j,(fs,r) in enumerate(zip(views,group)):
                y=.713-.151*j
                label(fig,.037,y+.063,'M'+str(j),15,True)
                label(fig,.037,y+.033,'成功' if r['success']=='1' else '未成功',11)
                for k,p in enumerate(fs):
                    x=.124+k*.214
                    for camid,cam in enumerate(['frontcamera','downcamera']):
                        ax=fig.add_axes([x+camid*.105,y,.103,.116])
                        with Image.open(io.BytesIO(get(p[cam]))) as im:ax.imshow(np.asarray(im.convert('RGB')))
                        ax.set_axis_off()
                    label(fig,x+.104,y-.009,'帧 '+p['frame'],10.5,align='center')
            label(fig,.035,.042,'排除首帧和最后两帧后，选取距参考路径最近采样点的 XY 距离最大的一帧。图像保留原比例和完整视野。',11,False,muted)
            emit(fig,'V07-'+case)
    if not preview:
        (output/'V06-V07-index.json').write_text(json.dumps(tagged,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('zipfile',type=Path)
    with mpl.rc_context({'pdf.fonttype':42}):build(p.parse_args().zipfile)
