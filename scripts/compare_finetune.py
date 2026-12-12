# Builds results/finetune_pk960/compare.json (SA comparison: original vs fine-tuned 640 vs 960). Run from sa-roadnet/.
import json, sys, numpy as np
sys.path.insert(0, '.')
from sa_roadnet.selfmonitor.surprise import SurpriseModel
def conf_same_cov(rows, cov):
    c=np.array([x['conf'] for x in rows]); y=np.array([x['correct'] for x in rows],float)
    k=max(1,int(round(cov*len(rows)))); i=np.argsort(-c)[:k]; return y[i].mean()
def flag(rows, npz, f=1.25):
    t=SurpriseModel.load(npz).threshold; s={}
    for x in rows: s[x['image']]=x['surprise']
    v=np.array(list(s.values())); return t, (v>f*t).mean(), float(np.median(v))
out={}
for name, rows, res, npz in [
  ('orig', 'results/finetune_pk/orig_rows_frame440.json','results/finetune_pk/orig_sa_frame440/results.json','weights/feature_stats.npz'),
  ('ft_pk', 'results/finetune_pk/out/sa_pk_test/rows.json','results/finetune_pk/out/sa_pk_test/results.json','results/finetune_pk/out/feature_stats.npz'),
  ('ft_rdd','results/finetune_pk/out/sa_rdd_test/rows.json','results/finetune_pk/out/sa_rdd_test/results.json','results/finetune_pk/out/feature_stats.npz'),
  ('ft960_pk','results/finetune_pk960/out/sa_pk_test/rows.json','results/finetune_pk960/out/sa_pk_test/results.json','results/finetune_pk960/out/feature_stats.npz'),
  ('ft960_rdd','results/finetune_pk960/out/sa_rdd_test/rows.json','results/finetune_pk960/out/sa_rdd_test/results.json','results/finetune_pk960/out/feature_stats.npz')]:
    try:
        R=json.load(open(rows)); X=json.load(open(res))
    except Exception as e:
        print(name,'skip',e); continue
    full=X['self_aware']['full']; b=X['baseline']
    t,fr,med=flag(R,npz)
    out[name]=dict(images=X['n_images'],dets=X['n_detections'],base_prec=b['precision'],base_ece=b['ece_conf'],
      sa_prec=full['precision'],sa_cov=full['coverage'],conf_same_cov=conf_same_cov(R,full['coverage']),
      caught=full['errors_caught'],sa_ece=full['ece_reliability'],util_base=b['realised_utility_if_dropped_counts_as_defer'],
      util_sa=full['realised_utility'],surprise_thr=t,flagged=fr,median_surprise=med)
json.dump(out,open('results/finetune_pk960/compare.json','w'),indent=1)
for k,v in out.items(): print(k,{a:round(b,3) if isinstance(b,float) else b for a,b in v.items()})
