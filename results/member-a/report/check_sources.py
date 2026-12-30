from pathlib import Path
import csv, io, sys, json, math, hashlib, zipfile
import numpy as np
from PIL import Image
out=Path(__file__).resolve().parent
src=Path(sys.argv[1])
def rows(d):return list(csv.DictReader(io.StringIO(d.decode('utf-8-sig'))))
def csvbytes(rs):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rs[0]))
    w.writeheader();w.writerows(rs)
    return s.getvalue().encode('utf-8-sig')
def sha(d):return hashlib.sha256(d).hexdigest()
def verify(b,what):
    if not b:raise ValueError(what)
fig=out/'analysis/figures'
audit={}
B=rows((src/'offline-checkpoint-metrics.csv').read_bytes())
verify(len(B)==9 and B[0]['checkpoint']=='diffusion_head_best','B head')
verify(len({r['subset_indices_sha256'] for r in B[1:]})==1 and B[1]['subset_indices_sha256'],'subset')
verify(len({r['split_sha256'] for r in B})==1,'split')
gap={r['model_id'] for r in rows((fig/'V04-partial.csv').read_bytes()) if r['status']=='missing'}
verify(gap=={r['checkpoint'] for r in B[1:]},'steps')
for i,r in enumerate(B):
    tp,tn,fp,fn=[int(r[k]) for k in ['TP','TN','FP','FN']]
    verify(tp+tn+fp+fn==int(r['num_samples'])==(512 if i else 41176),'samples')
    verify(int(r['num_trajectories'])==(355 if i else 761),'trajectories')
    for col,calc in zip(['LAND_Precision','LAND_Recall','LAND_F1'],[tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fn+fp)]):
        verify(abs(float(r[col])-calc)<1e-9,col)
    verify([r['seed'],r['num_inference_steps'],r['eval_batch_size']]==['42','10','2'],'parameters')
(fig/'B-history.csv').write_bytes(csvbytes(B))
print('B matched',[(r['checkpoint'],r['TP'],r['FN'],r['FP']) for r in B])
audit['B']={'source':'training_metadata.last_validation','sha256':sha((src/'offline-checkpoint-metrics.csv').read_bytes()),'subset':B[1]['subset_indices_sha256'],'rows':9}
refs=json.loads((out/'给C/reference.json').read_text(encoding='utf8'))
blobs={};frame_rows=[];trackinfo=[]
for phase in ['cases','preflight']:
    p=src/('A-NYC-'+phase+'.zip')
    with zipfile.ZipFile(p) as z:
        ns=z.namelist()
        verify(len(ns)==len(set(ns)),'duplicates')
        chk={k:s for s,k in (line.split('  ',1) for line in z.read('SHA256SUMS').decode('utf-8-sig').splitlines() if line)}
        verify(set(chk)==set(ns)-{'SHA256SUMS'},'zip listing')
        for name,s in chk.items():
            data=z.read(name)
            verify(sha(data)==s,name)
            if name.endswith('.png'):
                with Image.open(io.BytesIO(data)) as im: im.verify()
        tab=rows(z.read('manifest.csv'))
        expect=rows((fig/'V06-selected.csv').read_bytes()) if phase=='cases' else rows(z.read('records/episodes.csv'))
        idx={(r['trajectory_uuid'],r['model_id']):r for r in expect}
        verify(len(idx)==len(tab)==(10 if phase=='cases' else 15) and set(idx)=={(e['trajectory_uuid'],e['model_id']) for e in tab},'coverage')
        verify(all(sum(r['trajectory_uuid']==uid for r in tab)==5 for uid in set(r['trajectory_uuid'] for r in tab)),'model coverage')
        total=0; pairs=0
        for r in tab:
            uid,model=r['trajectory_uuid'],r['model_id'];e=idx[(uid,model)]
            folder=r['result_dir']+'/'
            verify(e['accepted_result_dir'].endswith(r['result_dir']),'result')
            for key in ['success','run_id','accepted_attempt_id','start_warning','start_collision','ne_m','spl_percent']:
                verify(e[key]==r[key],key)
            verify(json.loads(z.read(folder+'ori_info.json'))['ori_traj_dir'].rstrip('/').endswith(uid),'ori')
            ref=np.array([x['position'] for x in json.loads(z.read(r['reference_json']))['trajectory_raw_detailed']],float)
            if phase=='cases':verify(np.allclose(ref,refs[uid],atol=1e-8,rtol=0),'reference')
            logs=sorted(n for n in ns if n.startswith(folder+'log/') and n.endswith('.json'))
            pts=[]
            for k,n in enumerate(logs):
                rec=json.loads(z.read(n));verify(rec['frame']==int(Path(n).stem)==k,'frame')
                pts.append(rec['sensors']['state']['position'])
            pts=np.array(pts,float)
            verify(len(pts)==int(r['state_count']) and np.isfinite(pts).all(),folder)
            total+=len(pts)
            cams=['frontcamera','downcamera']
            sets=[sorted(int(Path(n).stem) for n in ns if n.startswith(folder+cn+'/') and n.endswith('.png')) for cn in cams]
            avail=sets[0]
            verify(avail==sets[1] and set(avail)<=set(range(len(pts))) and len(avail)==int(r['front_count'])==int(r['down_count']),'camera coverage')
            pairs+=len(avail)
            ne=float(np.linalg.norm(pts[-1]-ref[-1]))
            start=float(np.linalg.norm(pts[0]-ref[0]))
            verify(abs(ne-float(r['ne_m']))<.0001,('ne',ne,r['ne_m']))
            r['start_vs_ref_m']=round(start,6)
            if phase=='cases':
                pre=uid+'/'+model+'/'
                blobs[pre+'positions.csv']=csvbytes([dict(frame=k,x=x,y=y,z=z1) for k,(x,y,z1) in enumerate(pts)]).decode('utf-8-sig').encode()
                blobs[pre+'ori_info.json']=json.dumps(dict(ori_traj_dir=r['scene']+'/'+uid)).encode()
                distance=np.linalg.norm(pts[avail,None,:2]-ref[None,:,:2],axis=2).min(axis=1)
                selected=[0,int(np.argmax(distance[1:-2]))+1,len(avail)-2,len(avail)-1]
                for sel,j in zip(['first','max_interior_xy','penultimate','last'],selected):
                    k=avail[j];row=dict(uuid=uid,model_id=model,selection=sel,frame=k)
                    for cn in cams:
                        name=cn+f'/{k:06}.png'
                        blobs[pre+name]=z.read(folder+name);row[cn]=pre+name
                    row['nearest_reference_xy_m']=float(distance[j]);frame_rows.append(row)
                trackinfo.append(dict(uid=uid,model_id=model,xy_peak_frame=avail[selected[1]],interior_peak_xy_m=round(distance[selected[1]],4),**{k:r[k] for k in ['state_count','front_count','start_m','start_vs_ref_m','legacy_outcome','ne_m','spl_percent','start_warning','start_collision','accepted_attempt_id']}))
        audit[phase]=dict(input_sha256=sha(p.read_bytes()),checksums=len(chk),runs=len(tab),states=total,rgb_pairs=pairs,warnings=sum(r['start_warning']=='True' for r in tab),flags=sum(r['start_collision']=='True' for r in tab),max_start_m=max(float(r['start_m']) for r in tab),at_least_one_m=sum(float(r['start_m'])>=1 for r in tab))
        print(phase,audit[phase])
        if phase=='preflight':
            verify(len(sets)==2,'pairs')
            (fig/'A-preflight.csv').write_bytes(csvbytes(tab))
            (fig/'A-preflight-metrics.csv').write_bytes(csvbytes(rows(z.read('records/closed-loop-results.partial.csv'))))
            print('offsets',[(r['model'],r['trajectory_uuid'][:4],round(float(r['start_m']),3),r['start_vs_ref_m']) for r in tab])
(fig/'V06-details.csv').write_bytes(csvbytes(trackinfo))
(fig/'V07-frames.csv').write_bytes(csvbytes(frame_rows))
blobs['frames.csv']=csvbytes(frame_rows).decode('utf-8-sig').encode()
blobs['SHA256SUMS']=''.join(sha(v)+'  '+k+'\n' for k,v in sorted(blobs.items())).encode()
verify(len(blobs)==102,'compact zip')
with zipfile.ZipFile(out/'A-NYC-selected.zip','w',zipfile.ZIP_DEFLATED) as z:
    for k,v in blobs.items(): z.writestr(k,v)
(out/'analysis/input-checks.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
