import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, config as C
from utils import temporal as T
from model.results import AnalysisResult
from utils.report_generator import build_report
n=120; ts=np.arange(n)/2; fsc=np.clip(np.random.default_rng(1).normal(0.15,0.05,n),0,1); fsc[40:70]=0.93
starts,_,_=T.make_window_index(n,32,16); wp=np.array([fsc[s:s+32].mean() for s in starts])
sm=T.smooth_scores(fsc,2); ivs=T.describe_intervals(fsc,ts,2,C.FRAME_THRESHOLD,True)
sp=np.random.default_rng(2).dirichlet(np.ones(13)); pp=np.random.default_rng(3).dirichlet(np.ones(5))
r=AnalysisResult(video=dict(filename="demo.mp4",size_bytes=3_400_000,fps=30.0,frame_count=1800,width=320,height=240,duration=60.0,path="x"),sha1="a"*40,
  video_prob=0.81,is_anomaly=True,parent_probs=pp,spec_probs=sp,win_prob=wp,win_starts=starts,pool_weights=np.ones(len(starts))/len(starts),
  frame_scores=fsc,smoothed=sm,timestamps=ts,frame_idx=(ts*30).astype(int),intervals=ivs,features=np.zeros((n,768),np.float16),
  extract_seconds=1.0,infer_ms=5.0,device="cpu",pooling="lse")
yy,xx=np.mgrid[0:240,0:320]; cam=np.exp(-(((yy-120)/50)**2+((xx-200)/60)**2)); frame=(np.random.default_rng(4).random((240,320,3))*255).astype(np.uint8)
r.gradcam=[dict(frame=frame,cam=cam,timestamp=30.0,native_frame=900,frame_score=0.93,target="anomaly",method="gradcam")]
pdf=build_report(r); open('/tmp/vd_report_test.pdf','wb').write(pdf); print("PDF bytes",len(pdf),"intervals",len(ivs),"top",r.top_k('spec',2),"consistent",r.hierarchy_consistent)
r.is_anomaly=False; r.intervals=[]; r.gradcam=[]; print("normal-case PDF bytes",len(build_report(r)))
