import sys, math, zipfile, pickle, collections
from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2
import config as C
from utils import temporal as T
from utils.video_processing import probe_video, iter_sampled_frames, read_native_frames, VideoError

# 1. notebook cell 17 assertions
for n in [5,16,17,32,33,100,257]:
    for W,S in [(32,16),(16,8)]:
        st, idx, val = T.make_window_index(n,W,S)
        assert set(idx[val].ravel()) == set(range(n)) and idx.shape[1]==W and (idx<=n-1).all()
fs = T.window_scores_to_frame_scores([1.0,0.0],[0,2],4,6); assert np.allclose(fs,[1,1,.5,.5,0,0]), fs
print("1. window/frame-score unit tests (from notebook) PASS")

# 2. sampler vs notebook sampled_native_indices on real encoded videos
def sampled_native_indices(native_fps, n_native_frames, fps):
    n_samples = int(math.floor((n_native_frames - 1) / native_fps * fps)) + 1
    k = np.arange(n_samples); idx = np.minimum(np.round(k / fps * native_fps).astype(int), int(n_native_frames) - 1)
    return idx, k / fps
def mk(path, fourcc, fps, secs, size=(160,120)):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, size); assert vw.isOpened(), path
    for i in range(int(fps*secs)):
        f = np.full((size[1],size[0],3), (i*3)%255, np.uint8); cv2.putText(f,str(i),(5,60),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2); vw.write(f)
    vw.release()
for name,fc,fps,secs in [("a.mp4","mp4v",30,21),("b.avi","MJPG",25,13),("c.mp4","mp4v",29.97,9.5)]:
    p=f"/tmp/vd_test_{name}"; mk(p,fc,fps,secs); pr=probe_video(p)
    got=list(iter_sampled_frames(p,C.SAMPLING_FPS,pr['fps']))
    exp_idx,exp_ts=sampled_native_indices(pr['fps'],pr['frame_count'],C.SAMPLING_FPS)
    assert [g[1] for g in got]==list(exp_idx) and np.allclose([g[2] for g in got],exp_ts), (name,len(got),len(exp_idx))
    nat=read_native_frames(p,[got[3][1],got[5][1]]); assert len(nat)==2 and nat[got[3][1]].shape==(120,160,3)
    print(f"2. {name}: fps={pr['fps']:.2f} frames={pr['frame_count']} -> {len(got)} samples match notebook indices PASS")

# 3. invalid inputs
open('/tmp/vd_test_bad.mp4','wb').write(b'not a video'*100)
open('/tmp/vd_test_empty.mov','wb').close(); open('/tmp/vd_test_x.mkv','wb').write(b'1')
for f in ['bad.mp4','empty.mov','x.mkv','missing.avi']:
    try: probe_video('/tmp/vd_test_'+f); print("3. FAIL no error", f)
    except VideoError as e: print(f"3. {f}: VideoError -> {e}")

# 4. postprocessing on synthetic scores
n=120; fsc=np.full(n,0.1); fsc[40:70]=0.95; fsc[75:80]=0.95; ts=np.arange(n)/2
ivs=T.describe_intervals(fsc,ts,2,C.FRAME_THRESHOLD,True)
print("4. intervals:",[(round(i['start'],1),round(i['end'],1),round(i['peak_score'],2)) for i in ivs])
assert len(ivs)==1 and T.form_intervals(fsc,ts,2,C.FRAME_THRESHOLD,False)==[]
assert T.form_intervals(fsc,ts,2,C.FRAME_THRESHOLD)==[(i['start'],i['end']) for i in ivs]
print("   gating + notebook-form_intervals equivalence PASS")

# 5. class mappings vs checkpoint metadata
z=zipfile.ZipFile(str(C.ARTIFACT_PATH)); pk=[n for n in z.namelist() if n.endswith('data.pkl')][0]
class Tn:
    def __init__(s,*a): pass
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if n=='_rebuild_tensor_v2': return lambda *a,**k: Tn()
        if m=='torch' and n.endswith('Storage'): return n
        return super().find_class(m,n)
    def persistent_load(s,pid): return pid
ck=U(z.open(pk)).load()
assert ck['spec_classes']==C.SPECIFIC_CLASSES and ck['parent_classes']==C.PARENT_CLASSES and ck['parent_map']==C.PARENT_MAP
assert ck['exp_cfg']==dict(fps=C.SAMPLING_FPS,window_size=C.WINDOW_SIZE,stride=C.STRIDE) and ck['model_id']==C.MODEL_ID
for k,v in dict(proj_dim=C.PROJ_DIM,lstm_hidden=C.LSTM_HIDDEN,attn_hidden=C.ATTN_HIDDEN,dropout=C.DROPOUT,topk_ratio=C.TOPK_RATIO,lse_r=C.LSE_R,feat_dim=C.FEAT_DIM,input_size=C.INPUT_SIZE,smooth_sec=C.SMOOTH_SEC,merge_gap_sec=C.MERGE_GAP_SEC,min_dur_sec=C.MIN_DUR_SEC).items():
    assert ck['cfg'][k]==v,(k,ck['cfg'][k],v)
print("5. config.py == checkpoint metadata (classes, exp_cfg, model dims, post-processing) PASS; hp pooling =",ck['hp']['pooling'])
