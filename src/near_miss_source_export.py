"""Source export from the Near-Miss Safety Monitoring notebook.
Original environment: Kaggle. Model weights and datasets are external.
Run the original notebook in its intended environment for the complete pipeline.
"""


# ================== NOTEBOOK CELL 0 ==================
import os
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
!pip install -U ultralytics supervision -q   # supervision = ByteTrack



# ================== NOTEBOOK CELL 1 ==================
import glob, os, cv2, numpy as np, pandas as pd, torch
from PIL import Image
import matplotlib.pyplot as plt
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE)

WEIGHTS = [p for p in glob.glob('/kaggle/input/**/best.pt', recursive=True)
           if 'cable' not in p.lower()][0]
print(WEIGHTS)

ppe_model   = YOLO(WEIGHTS)
coco_model  = YOLO('yolov8m.pt')
cable_model = None

EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.jfif', '.bmp')
files = sorted(f for f in glob.glob('/kaggle/input/**/egypt-test-images/**/*', recursive=True)
               if f.lower().endswith(EXTS))
print(len(files), 'images')


# ================== NOTEBOOK CELL 2 ==================
CFG = dict(
    pred_conf  = 0.25,
    coco_conf  = 0.30,     # حد COCO للأشخاص (أقل من موديلك علشان يلقط المنحني)
    cable_conf = 0.30,
    iou        = 0.5,
    imgsz      = 960,
    min_conf   = {'Person': 0.40, 'machinery': 0.40, 'vehicle': 0.40, 'default': 0.30},
    person_ioa = 0.70,     # كان 0.85، نزّلته علشان دمج صناديق الموديلين
    near_ratio = 1.0,
)

PERSON    = 'Person'
OBJ_NAMES = ['machinery', 'vehicle']
PAIRS     = {'Hardhat': ('Hardhat', 'NO-Hardhat'),
             'Vest':    ('Safety Vest', 'NO-Safety Vest'),
             'Mask':    ('Mask', 'NO-Mask')}
REQUIRED  = ['Hardhat', 'Vest']
PPE_NAMES = [n for pair in PAIRS.values() for n in pair]

missing = [n for n in [PERSON] + OBJ_NAMES + PPE_NAMES if n not in ppe_model.names.values()]
print('names not found in model:', missing)


# ================== NOTEBOOK CELL 3 ==================
# ---------------- HELPERS ----------------
def area(b): return max(0, b[2]-b[0]) * max(0, b[3]-b[1])

def ioa(a, b):
    # intersection / area of the SMALLER box (catches "half-body box inside full-body box")
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    return inter / max(1e-9, min(area(a), area(b)))

def center_in(box, p):
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    return p[0] <= cx <= p[2] and p[1] <= cy <= p[3]

def box_gap(a, b):
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx**2 + dy**2) ** 0.5

def parse(r):
    return [dict(name=r.names[int(b.cls)], conf=float(b.conf), box=b.xyxy[0].tolist(), src='ppe')
            for b in r.boxes]

def clean(dets):
    # 0) per-class confidence filter (COCO persons have their own threshold)
    def thr(d):
        if d.get('src') == 'coco':
            return CFG['coco_conf']
        return CFG['min_conf'].get(d['name'], CFG['min_conf']['default'])
    dets = [d for d in dets if d['conf'] >= thr(d)]

    # 1) remove duplicate persons (highest confidence wins)
    persons = sorted([d for d in dets if d['name'] == PERSON], key=lambda d: -d['conf'])
    keep = []
    for p in persons:
        if all(ioa(p['box'], k['box']) < CFG['person_ioa'] for k in keep):
            keep.append(p)

    # 2) attach PPE to each person; for each pair (vest / no-vest) only ONE winner survives
    ppe = [d for d in dets if d['name'] in PPE_NAMES]
    for p in keep:
        inside = [d for d in ppe if center_in(d['box'], p['box'])]
        p['status'], p['ppe'] = {}, []
        for key, (pos, neg) in PAIRS.items():
            cands = [d for d in inside if d['name'] in (pos, neg)]
            if not cands:
                p['status'][key] = 'unknown'
                continue
            best = max(cands, key=lambda d: d['conf'])
            p['ppe'].append(best)
            p['status'][key] = 'ok' if best['name'] == pos else 'missing'

    objs = [d for d in dets if d['name'] in OBJ_NAMES]

    # 3) simple 2D near-miss baseline: person close to machinery/vehicle (relative to person height)
    for p in keep:
        h = p['box'][3] - p['box'][1]
        p['near'] = [o['name'] for o in objs if box_gap(p['box'], o['box']) < CFG['near_ratio'] * h]
    return keep, objs

def draw(img, persons, objs):
    out = img.copy()
    for o in objs:
        x1, y1, x2, y2 = map(int, o['box'])
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 120, 0), 2)
        cv2.putText(out, f"{o['name']} {o['conf']:.2f}", (x1, max(12, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 1)
    for p in persons:
        st = [p['status'][k] for k in REQUIRED]
        color = (0, 0, 255) if 'missing' in st else ((0, 165, 255) if 'unknown' in st else (0, 200, 0))
        if p['near']: color = (255, 0, 255)
        x1, y1, x2, y2 = map(int, p['box'])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = 'P ' + ' '.join(f"{k[0]}:{p['status'][k]}" for k in REQUIRED) + (' NEAR!' if p['near'] else '')
        cv2.putText(out, label, (x1, max(12, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        for d in p['ppe']:
            a, b, c, e = map(int, d['box'])
            cv2.rectangle(out, (a, b), (c, e), color, 1)
    return out


# ================== NOTEBOOK CELL 4 ==================
def detect(img, use_coco=True):
    r = ppe_model.predict(img, conf=CFG['pred_conf'], iou=CFG['iou'], imgsz=CFG['imgsz'],
                          device=DEVICE, verbose=False)[0]
    raw = parse(r)
    if use_coco:
        rc = coco_model.predict(img, conf=CFG['coco_conf'], iou=CFG['iou'], imgsz=CFG['imgsz'],
                                classes=[0], device=DEVICE, verbose=False)[0]
        for b in rc.boxes:
            raw.append(dict(name=PERSON, conf=float(b.conf), box=b.xyxy[0].tolist(), src='coco'))
    return raw

def analyze(img):
    raw = detect(img)
    persons, objs = clean(raw)
    cables = []
    if cable_model is not None:
        rc = cable_model.predict(img, conf=CFG['cable_conf'], imgsz=CFG['imgsz'],
                                 device=DEVICE, verbose=False)[0]
        cables = [dict(name='cable', conf=float(b.conf), box=b.xyxy[0].tolist()) for b in rc.boxes]
    return raw, persons, objs, cables

def draw_cables(img, cables):
    out = img.copy()
    for c in cables:
        x1, y1, x2, y2 = map(int, c['box'])
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(out, f"CABLE {c['conf']:.2f}", (x1, max(12, y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return out


# ================== NOTEBOOK CELL 5 ==================
coco_m = coco_model                 # موديل متوسط (أسرع) للفيديو
coco_x = YOLO('yolov8x.pt')         # موديل كبير (أدق) للصور

def refine_ppe(img, persons, pad=0.10):
    """للأشخاص اللي PPE بتاعهم 'unknown': نقص صورة الشخص ونشغّل موديلك عليها تاني (الشخص بيبان أكبر)."""
    H, W = img.shape[:2]
    negs = {neg for pos, neg in PAIRS.values()}
    for p in persons:
        if 'unknown' not in (p['status']['Hardhat'], p['status']['Vest']):
            continue
        x1, y1, x2, y2 = p['box']
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
        cx2, cy2 = int(min(W, x2 + pad * bw)), int(min(H, y2 + pad * bh))
        if cx2 - cx1 < 20 or cy2 - cy1 < 20:
            continue
        r = ppe_model.predict(img[cy1:cy2, cx1:cx2], conf=0.25, iou=CFG['iou'], imgsz=640,
                              device=DEVICE, verbose=False)[0]
        local = []
        for b in r.boxes:
            name, c = r.names[int(b.cls)], float(b.conf)
            if name not in PPE_NAMES:
                continue
            if c < (0.50 if name in negs else 0.30):      # الحكم بـ "ناقص" لازم ثقة أعلى
                continue
            bx = b.xyxy[0].tolist()
            box = [bx[0] + cx1, bx[1] + cy1, bx[2] + cx1, bx[3] + cy1]
            if center_in(box, p['box']):
                local.append(dict(name=name, conf=c, box=box, src='crop'))
        for key, (pos, neg) in PAIRS.items():
            if p['status'][key] != 'unknown':
                continue
            cands = [d for d in local if d['name'] in (pos, neg)]
            if cands:
                best = max(cands, key=lambda d: d['conf'])
                p['ppe'].append(best)
                p['status'][key] = 'ok' if best['name'] == pos else 'missing'
    return persons

def analyze(img, use_coco=True, refine=True):
    raw = detect(img, use_coco=use_coco)
    persons, objs = clean(raw)
    if refine:
        persons = refine_ppe(img, persons)
    cables = []
    if cable_model is not None:
        rc = cable_model.predict(img, conf=CFG['cable_conf'], imgsz=CFG['imgsz'],
                                 device=DEVICE, verbose=False)[0]
        cables = [dict(name='cable', conf=float(b.conf), box=b.xyxy[0].tolist()) for b in rc.boxes]
    return raw, persons, objs, cables


# ================== NOTEBOOK CELL 6 ==================
CFG['assoc'] = 'region'     # 'region' (الجديد) أو 'center' (القديم) للمقارنة

ZONE_OF = {'Hardhat': 'head', 'NO-Hardhat': 'head', 'Mask': 'head', 'NO-Mask': 'head',
           'Safety Vest': 'torso', 'NO-Safety Vest': 'torso'}

def regions(box):
    """منطقة الرأس ومنطقة الجذع. لو الشخص واقف نقسم الصندوق، ولو منحني/قاعد (عريض) نستخدم الصندوق كله."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if CFG['assoc'] == 'region' and h >= 1.2 * w:
        head  = [x1 - 0.1*w, y1 - 0.1*h, x2 + 0.1*w, y1 + 0.35*h]
        torso = [x1 - 0.1*w, y1 + 0.15*h, x2 + 0.1*w, y1 + 0.75*h]
    else:
        head = torso = [x1, y1, x2, y2]
    return head, torso

def _ctr(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
def _inside(pt, r): return r[0] <= pt[0] <= r[2] and r[1] <= pt[1] <= r[3]

def clean(dets):
    # 0) per-class confidence filter (COCO persons have their own threshold)
    def thr(d):
        if d.get('src') == 'coco':
            return CFG['coco_conf']
        return CFG['min_conf'].get(d['name'], CFG['min_conf']['default'])
    dets = [d for d in dets if d['conf'] >= thr(d)]

    # 1) remove duplicate persons (highest confidence wins)
    persons = sorted([d for d in dets if d['name'] == PERSON], key=lambda d: -d['conf'])
    keep = []
    for p in persons:
        if all(ioa(p['box'], k['box']) < CFG['person_ioa'] for k in keep):
            keep.append(p)

    # 2) كل قطعة PPE تتنسب لشخص واحد بس: الأقرب لمنطقتها (رأس للخوذة، جذع للجاكيت)
    for p in keep:
        p['status'], p['ppe'], p['_c'] = {}, [], []
    for d in [d for d in dets if d['name'] in PPE_NAMES]:
        c = _ctr(d['box'])
        best, best_dist = None, float('inf')
        for i, p in enumerate(keep):
            head, torso = regions(p['box'])
            reg = head if ZONE_OF[d['name']] == 'head' else torso
            if _inside(c, reg):
                rc = _ctr(reg)
                dist = (c[0] - rc[0]) ** 2 + (c[1] - rc[1]) ** 2
                if dist < best_dist:
                    best, best_dist = i, dist
        if best is not None:
            keep[best]['_c'].append(d)

    for p in keep:
        for key, (pos, neg) in PAIRS.items():
            cands = [d for d in p['_c'] if d['name'] in (pos, neg)]
            if not cands:
                p['status'][key] = 'unknown'
                continue
            best = max(cands, key=lambda d: d['conf'])
            p['ppe'].append(best)
            p['status'][key] = 'ok' if best['name'] == pos else 'missing'
        del p['_c']

    objs = [d for d in dets if d['name'] in OBJ_NAMES]

    # 3) simple 2D near-miss baseline
    for p in keep:
        h = p['box'][3] - p['box'][1]
        p['near'] = [o['name'] for o in objs if box_gap(p['box'], o['box']) < CFG['near_ratio'] * h]
    return keep, objs


# ================== NOTEBOOK CELL 7 ==================
def eval_images(assoc='region', refine=True, use_coco=True):
    CFG['assoc'] = assoc
    rows = []
    for f in files:
        img = cv2.cvtColor(np.array(Image.open(f).convert('RGB')), cv2.COLOR_RGB2BGR)
        raw, persons, objs, cables = analyze(img, use_coco=use_coco, refine=refine)
        rows.append({'image': os.path.splitext(os.path.basename(f))[0],
                     'persons':   len(persons),
                     'no_helmet': sum(p['status']['Hardhat'] == 'missing' for p in persons),
                     'no_vest':   sum(p['status']['Vest'] == 'missing' for p in persons),
                     'unknown':   sum('unknown' in (p['status']['Hardhat'], p['status']['Vest']) for p in persons)})
    return pd.DataFrame(rows)

# اختياري: اكتب العدد الحقيقي لكل صورة (12 رقم بنفس ترتيب الجدول) علشان نحسب الخطأ
REAL_NO_HELMET = None      # مثال: [2, 0, 1, ...]
REAL_NO_VEST   = None

results = {}
for assoc in ['center', 'region']:
    for refine in [False, True]:
        d = eval_images(assoc, refine)
        results[(assoc, refine)] = d
        line = f"{assoc:6} | {'refine   ' if refine else 'no-refine'} | persons {d.persons.sum():3d} | no_helmet {d.no_helmet.sum():3d} | no_vest {d.no_vest.sum():3d} | unknown {d.unknown.sum():3d}"
        if REAL_NO_HELMET is not None and REAL_NO_VEST is not None:
            e = (d.no_helmet - pd.Series(REAL_NO_HELMET)).abs().sum() + (d.no_vest - pd.Series(REAL_NO_VEST)).abs().sum()
            line += f" | خطأ PPE الكلي {int(e)}"
        print(line)

CFG['assoc'] = 'region'    # رجّع الإعداد الجديد


# ================== NOTEBOOK CELL 8 ==================
# ================= Phase 2: Tracking (ByteTrack) + Track History + Movement =================
from collections import defaultdict, deque
import inspect, math

PERSON_H_M   = 1.7    # افتراض طول الشخص بالمتر (لتحويل البكسل لمتر تقريبي)
MOVE_W_PER_S = 0.15   # المعدة تعتبر "بتتحرك" لو سرعتها > 15% من عرضها في الثانية

def h_ref(w, h):
    """ارتفاع مرجعي للشخص: لو الشخص منحني/قاعد (الصندوق عريض) نفترض ارتفاعه 2×العرض بدل ما نقلل المسافة بالغلط."""
    return max(h, 2.0 * w, 1.0)

def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = area(a) + area(b) - inter
    return inter / u if u > 0 else 0.0

def _c(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


class Tracker:
    """ByteTrack من supervision. لو مش متثبتة بنستخدم متتبع بديل (IoU + توقع حركة) علشان الكود يفضل شغال."""
    def __init__(self, fps):
        self.kind, self.t = 'fallback', None
        try:
            import supervision as sv
            self.sv = sv
            prm = inspect.signature(sv.ByteTrack.__init__).parameters
            if 'track_activation_threshold' in prm:
                kw = dict(track_activation_threshold=0.25, lost_track_buffer=45,
                          minimum_matching_threshold=0.8, frame_rate=int(fps),
                          minimum_consecutive_frames=1)
                kw = {k: v for k, v in kw.items() if k in prm}
            else:                                               # نسخ supervision القديمة
                kw = dict(track_thresh=0.25, track_buffer=45, match_thresh=0.8, frame_rate=int(fps))
            self.t = sv.ByteTrack(**kw)
            self.kind = 'bytetrack'
        except Exception as e:
            print('supervision مش متاحة، هستخدم المتتبع البديل:', repr(e)[:100])
        self.tracks, self.next_id = {}, 1                       # للبديل بس

    def update(self, dets):
        """dets: قايمة dict فيها box وconf. بترجّع نفس العناصر وفيها d['id'] (أو None لو لسه مش مؤكدة)."""
        for d in dets:
            d['id'] = None
        return self._update_sv(dets) if self.t is not None else self._update_fb(dets)

    # ---------- ByteTrack ----------
    def _update_sv(self, dets):
        if dets:
            xyxy = np.array([d['box'] for d in dets], dtype=float).reshape(-1, 4)
            conf = np.array([d['conf'] for d in dets], dtype=float)
        else:
            xyxy, conf = np.zeros((0, 4)), np.zeros(0)
        det = self.sv.Detections(xyxy=xyxy, confidence=conf, class_id=np.zeros(len(dets), dtype=int))
        out = self.t.update_with_detections(det)
        if out.tracker_id is not None and len(out):
            pairs = sorted(((iou_xyxy(ob, d['box']), k, i) for k, ob in enumerate(out.xyxy)
                            for i, d in enumerate(dets)), reverse=True)
            used_k, used_i = set(), set()
            for s, k, i in pairs:                               # ربط واحد-لواحد (كل ID لصندوق واحد)
                if s < 0.3:
                    break
                if k in used_k or i in used_i:
                    continue
                dets[i]['id'] = int(out.tracker_id[k])
                used_k.add(k); used_i.add(i)
        return dets

    # ---------- البديل ----------
    def _pred(self, tr):
        k = min(tr['miss'] + 1, 10)
        dx, dy = tr['vel']
        b = tr['box']
        return [b[0] + dx * k, b[1] + dy * k, b[2] + dx * k, b[3] + dy * k]

    def _assign(self, tid, d):
        tr = self.tracks[tid]
        (ox, oy), (nx, ny) = _c(tr['box']), _c(d['box'])
        k = tr['miss'] + 1
        tr['vel'] = (0.5 * tr['vel'][0] + 0.5 * (nx - ox) / k, 0.5 * tr['vel'][1] + 0.5 * (ny - oy) / k)
        tr['box'], tr['miss'] = list(d['box']), 0
        d['id'] = tid

    def _update_fb(self, dets):
        used_t, used_d = set(), set()
        cand = sorted(((iou_xyxy(self._pred(tr), d['box']), tid, i)
                       for tid, tr in self.tracks.items() for i, d in enumerate(dets)), reverse=True)
        for s, tid, i in cand:                                  # 1) IoU مع الصندوق المتوقع
            if s < 0.2:
                break
            if tid in used_t or i in used_d:
                continue
            self._assign(tid, dets[i]); used_t.add(tid); used_d.add(i)
        cand = []                                               # 2) مسافة المركز للي فاضل (حركة سريعة)
        for tid, tr in self.tracks.items():
            if tid in used_t:
                continue
            pb = self._pred(tr)
            w, h = pb[2] - pb[0], pb[3] - pb[1]
            for i, d in enumerate(dets):
                if i in used_d:
                    continue
                dw, dh = d['box'][2] - d['box'][0], d['box'][3] - d['box'][1]
                dist = math.dist(_c(pb), _c(d['box']))
                if dist < 0.6 * max(w, h) and 0.6 < dh / max(h, 1) < 1.6:
                    cand.append((dist, tid, i))
        for dist, tid, i in sorted(cand):
            if tid in used_t or i in used_d:
                continue
            self._assign(tid, dets[i]); used_t.add(tid); used_d.add(i)
        for i, d in enumerate(dets):
            if i not in used_d:
                self.tracks[self.next_id] = dict(box=list(d['box']), vel=(0.0, 0.0), miss=0)
                d['id'] = self.next_id
                used_t.add(self.next_id)
                self.next_id += 1
        for tid in list(self.tracks):
            if tid not in used_t:
                self.tracks[tid]['miss'] += 1
                if self.tracks[tid]['miss'] > 45:
                    del self.tracks[tid]
        return dets


def _slope(ts, vs):
    """ميل أفضل خط مستقيم (least squares) — أنعم من الفرق بين نقطتين."""
    n = len(ts)
    if n < 2:
        return 0.0
    mt, mv = sum(ts) / n, sum(vs) / n
    den = sum((t - mt) ** 2 for t in ts)
    return sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den if den > 1e-9 else 0.0


class TrackState:
    """تاريخ كل ID: المسار، السرعة والاتجاه، وتصويت حالة PPE على آخر فريمات."""
    def __init__(self, fps, hist=150, vote=15, hold=6):
        self.fps, self.hold = fps, hold
        self.hist  = defaultdict(lambda: deque(maxlen=hist))      # id -> (frame, foot_x, foot_y, w, h)
        self.votes = defaultdict(lambda: {'Hardhat': deque(maxlen=vote), 'Vest': deque(maxlen=vote)})
        self.last  = {}                                           # id -> (frame, box)

    def update(self, tid, frame, box, status=None):
        x1, y1, x2, y2 = box
        self.hist[tid].append((frame, (x1 + x2) / 2, y2, x2 - x1, y2 - y1))
        if status is not None:
            for k in ('Hardhat', 'Vest'):
                self.votes[tid][k].append(status[k])
        self.last[tid] = (frame, box)

    def stable(self, tid, key):
        v = [s for s in self.votes[tid][key] if s != 'unknown']
        if len(v) < 3:
            return 'unknown'
        return 'missing' if v.count('missing') / len(v) >= 0.5 else 'ok'

    def velocity(self, tid, win=0.5):
        """(vx, vy) بالبكسل/ثانية لنقطة الرجلين، من آخر win ثانية (انحدار خطي)."""
        h = self.hist[tid]
        if len(h) < 3:
            return 0.0, 0.0
        f_last = h[-1][0]
        pts = [p for p in h if f_last - p[0] <= win * self.fps]
        if len(pts) < 3:
            return 0.0, 0.0
        ts = [p[0] / self.fps for p in pts]
        return _slope(ts, [p[1] for p in pts]), _slope(ts, [p[2] for p in pts])

    def speed_ms(self, tid):
        """سرعة الشخص بالمتر/ثانية (تقريبي: بنفترض طوله 1.7م)."""
        vx, vy = self.velocity(tid)
        _, _, _, w, h = self.hist[tid][-1]
        return math.hypot(vx, vy) * PERSON_H_M / h_ref(w, h)

    def is_moving(self, tid):
        """للمعدات: بتتحرك لو سرعتها > MOVE_W_PER_S من عرضها في الثانية."""
        vx, vy = self.velocity(tid)
        w = self.hist[tid][-1][3] if self.hist[tid] else 1.0
        return math.hypot(vx, vy) / max(w, 1.0) >= MOVE_W_PER_S

    def held(self, frame, present):
        return [(tid, box) for tid, (f, box) in self.last.items()
                if tid not in present and 0 < frame - f <= self.hold]

    def trail(self, tid, n=30):
        return [(int(x), int(y)) for _, x, y, _, _ in list(self.hist[tid])[-n:]]

    def summary(self):
        """جدول Track History: لكل ID المدة والمسافة والسرعة المتوسطة (تقريبي بالمتر)."""
        rows = []
        for tid, h in self.hist.items():
            h = list(h)
            if len(h) < 2:
                continue
            path_m = sum(math.hypot(b[1] - a[1], b[2] - a[2]) * PERSON_H_M / h_ref(b[3], b[4])
                         for a, b in zip(h[:-1], h[1:]))
            dur = (h[-1][0] - h[0][0]) / self.fps
            rows.append(dict(id=tid, first_frame=h[0][0], last_frame=h[-1][0], seconds=round(dur, 1),
                             path_m=round(path_m, 1), avg_speed_ms=round(path_m / dur, 2) if dur > 0 else 0))
        return pd.DataFrame(rows).sort_values('id') if rows else pd.DataFrame()



# ================== NOTEBOOK CELL 9 ==================
# ================= Phase 3: Real Near-Miss (مسافة + سرعة نسبية + TTC + مناطق + Risk) =================
LEVELS = ['SAFE', 'LOW', 'MEDIUM', 'HIGH']

RISK = dict(
    d_high=1.5, d_med=3.0, d_low=5.0,     # مسافة بالمتر (تقريبية) بين رجلين الشخص وحافة المعدة
    ttc_high=2.0, ttc_med=4.0,            # ثواني
    horizon=8.0,                          # TTC بيتحسب بس لو المسافة أقل من كده (متر)
    closing_min=0.3,                      # أقل سرعة اقتراب (م/ث) نعتبرها "بيقرب فعلاً"
    win_s=0.5,                            # نافذة حساب السرعة
    smooth_frames=5,                      # المستوى المعروض = أعلى مستوى في آخر N فريم (يقلل الوميض)
    zone_level=3,                         # دخول منطقة محظورة = HIGH
    ppe_escalates=True,                   # نقص PPE يرفع المستوى درجة (لو فيه خطر أصلاً)
    ev_level=2, ev_min_frames=3, ev_gap=12,   # حدث = مستوى >= MEDIUM لمدة >= 3 فريمات، ونقفل بعد 12 فريم هدوء
)

# مناطق محظورة: نسب من أبعاد الفيديو (x, y) بين 0 و1. مثال:
#   RESTRICTED_ZONES = [[(0.60, 0.45), (0.98, 0.45), (0.98, 0.98), (0.60, 0.98)]]
RESTRICTED_ZONES = []


def ground_gap_m(p_box, o_box):
    """المسافة الأرضية التقريبية بالمتر: من رجلين الشخص لأقرب نقطة على الحافة السفلية للمعدة.
    استخدام نقطة الأرض (مش تداخل الصناديق) بيحل مشكلة معدة بعيدة ورا الشخص في الصورة."""
    fx, fy = (p_box[0] + p_box[2]) / 2, p_box[3]
    ox = min(max(fx, o_box[0]), o_box[2])
    oy = o_box[3]
    d_px = math.hypot(fx - ox, fy - oy)
    return d_px * PERSON_H_M / h_ref(p_box[2] - p_box[0], p_box[3] - p_box[1])


class RiskEngine:
    def __init__(self, fps, frame_size, zones=None, cfg=RISK, events_dir='/kaggle/working/events'):
        self.fps, self.cfg, self.events_dir = fps, cfg, events_dir
        W, H = frame_size
        self.zones = [np.array([(x * W, y * H) for x, y in z], dtype=np.float32) for z in (zones or [])]
        self.pair_hist = defaultdict(lambda: deque(maxlen=60))   # (pid, oid) -> (frame, dist_m)
        self.recent    = defaultdict(lambda: deque(maxlen=cfg['smooth_frames']))
        self.open, self.events, self.log = {}, [], []

    def _in_zone(self, box):
        pt = ((box[0] + box[2]) / 2, float(box[3]))
        return any(cv2.pointPolygonTest(z, pt, False) >= 0 for z in self.zones)

    def _level(self, d, ttc):
        c, lvl = self.cfg, 0
        if d <= c['d_low']:
            lvl = 1
        if d <= c['d_med'] or (ttc <= c['ttc_med'] and d <= c['horizon']):
            lvl = 2
        if d <= c['d_high'] or (ttc <= c['ttc_high'] and d <= c['horizon']):
            lvl = 3
        return lvl

    def _closing(self, hist, n):
        pts = [p for p in hist if n - p[0] <= self.cfg['win_s'] * self.fps]
        if len(pts) < 3:
            return 0.0
        return -_slope([p[0] / self.fps for p in pts], [p[1] for p in pts])   # موجب = بيقرب

    def step(self, n, persons, objs, pstate, ostate):
        c, out = self.cfg, {}
        objs = [o for o in objs if o.get('id') is not None]
        for p in persons:
            pid = p.get('id')
            if pid is None:
                continue
            ppe_bad = 'missing' in (pstate.stable(pid, 'Hardhat'), pstate.stable(pid, 'Vest'))
            best = dict(level=0, dist=None, closing=0.0, ttc=float('inf'), obj=None)
            for o in objs:
                d = ground_gap_m(p['box'], o['box'])
                h = self.pair_hist[(pid, o['id'])]
                h.append((n, d))
                closing = self._closing(h, n)
                ttc = d / closing if closing >= c['closing_min'] else float('inf')
                lvl = self._level(d, ttc)
                if not ostate.is_moving(o['id']) and closing < c['closing_min']:
                    lvl = min(lvl, 1 if d > c['d_high'] else 2)  # معدة واقفة ومحدش بيقرب: مش بنصعّد لـ HIGH
                if (lvl, -d) > (best['level'], -(best['dist'] if best['dist'] is not None else 1e9)):
                    best = dict(level=lvl, dist=d, closing=closing, ttc=ttc, obj=o)
            lvl = best['level']
            zone = self._in_zone(p['box'])
            if zone:
                lvl = max(lvl, c['zone_level'])
            if lvl >= 1 and ppe_bad and c['ppe_escalates']:
                lvl = min(3, lvl + 1)
            self.recent[pid].append(lvl)
            shown = max(self.recent[pid])
            info = dict(level=shown, raw=lvl, zone=zone, ppe_bad=ppe_bad, dist=best['dist'], closing=best['closing'],
                        ttc=best['ttc'], obj=best['obj'])
            out[pid] = info
            self._track_event(n, pid, info)
        self._close_stale(n)
        return out

    # ---------- Event logging ----------
    def _track_event(self, n, pid, info):
        c = self.cfg
        if info['level'] < c['ev_level']:
            return
        ev = self.open.get(pid)
        score = (info['level'], -(info['dist'] if info['dist'] is not None else 1e9))
        if ev is None:
            ev = self.open[pid] = dict(person_id=pid, start=n, last=n, max_level=0, min_dist=None,
                                       min_ttc=float('inf'), max_closing=0.0, ppe_bad=False, zone=False,
                                       object='', score=(-1, 0), snap=None, improved=False, frames=0)
        ev['last'], ev['frames'] = n, ev['frames'] + 1
        ev['max_level'] = max(ev['max_level'], info['level'])
        if info['dist'] is not None:
            ev['min_dist'] = info['dist'] if ev['min_dist'] is None else min(ev['min_dist'], info['dist'])
        ev['min_ttc'] = min(ev['min_ttc'], info['ttc'])
        ev['max_closing'] = max(ev['max_closing'], info['closing'])
        ev['ppe_bad'] |= info['ppe_bad']; ev['zone'] |= info['zone']
        if info['obj'] is not None:
            ev['object'] = f"{info['obj']['name']}#{info['obj']['id']}"
        if score > ev['score']:
            ev['score'], ev['improved'] = score, True

    def attach_frame(self, vis):
        """نحفظ أحسن لقطة لكل حدث (أعلى خطر/أقرب مسافة)."""
        for ev in self.open.values():
            if ev['improved']:
                ev['snap'], ev['improved'] = vis.copy(), False

    def _finish(self, ev, events_dir):
        if ev['frames'] < self.cfg['ev_min_frames']:
            return
        eid = len(self.events) + 1
        snap = ''
        if ev['snap'] is not None and events_dir:
            os.makedirs(events_dir, exist_ok=True)
            snap = os.path.join(events_dir, f"event_{eid:03d}_person{ev['person_id']}.jpg")
            cv2.imwrite(snap, ev['snap'])
        self.events.append(dict(
            event_id=eid, person_id=ev['person_id'], object=ev['object'],
            start_s=round(ev['start'] / self.fps, 2), end_s=round(ev['last'] / self.fps, 2),
            duration_s=round((ev['last'] - ev['start'] + 1) / self.fps, 2),
            max_level=LEVELS[ev['max_level']], min_dist_m=None if ev['min_dist'] is None else round(ev['min_dist'], 2),
            min_ttc_s=None if ev['min_ttc'] == float('inf') else round(ev['min_ttc'], 2),
            max_closing_ms=round(ev['max_closing'], 2), no_ppe=ev['ppe_bad'], restricted_zone=ev['zone'], snapshot=snap))

    def _close_stale(self, n, force=False):
        for pid in list(self.open):
            ev = self.open[pid]
            if force or n - ev['last'] > self.cfg['ev_gap']:
                self._finish(ev, self.events_dir)
                del self.open[pid]

    def finalize(self, n):
        self._close_stale(n, force=True)
        return pd.DataFrame(self.events)



# ================== NOTEBOOK CELL 10 ==================
# ================= FIX: إنذار كاذب للناس البعيدة في عمق الصورة =================
# شغّل الخلية دي بعد خلية Phase 3 وقبل تشغيل الصور/الفيديو
DEPTH_W = 3.0     # وزن فرق العمق (فرق خط الأرض). زوّده لو البعيد لسه بيدي إنذار

def ground_gap_m(p_box, o_box):
    """مسافة تقريبية بالمتر من رجلين الشخص لقاعدة المعدة، مع تكبير فرق العمق
    لأن المسافة في عمق الصورة بتظهر بعدد بكسلات قليل."""
    fx, fy = (p_box[0] + p_box[2]) / 2, p_box[3]
    h = h_ref(p_box[2] - p_box[0], p_box[3] - p_box[1])
    dx = max(o_box[0] - fx, fx - o_box[2], 0)      # فرق أفقي
    dy = abs(fy - o_box[3])                        # فرق العمق
    return math.hypot(dx, DEPTH_W * dy) * PERSON_H_M / h

# حدود أضيق للمسافة (بالمتر التقريبي)
RISK.update(d_high=1.5, d_med=2.5, d_low=4.0, horizon=5.0)

# رسم الصور وفيديو المقارنة كانوا بيستخدموا مسافة 2D بين الصناديق: نخليهم يستخدموا نفس المسافة
if '_clean_base' not in globals():
    _clean_base = clean

def clean(dets):
    persons, objs = _clean_base(dets)
    for p in persons:
        p['near'] = [o['name'] for o in objs if ground_gap_m(p['box'], o['box']) <= RISK['d_med']]
    return persons, objs


# ================== NOTEBOOK CELL 11 ==================
# ================= رسم واضح: chips بخلفية ملونة بدل نص ملون على الصورة =================
RISK_BGR = {0: (60, 170, 60), 1: (0, 200, 240), 2: (0, 140, 255), 3: (0, 0, 230)}     # أخضر، أصفر، برتقالي، أحمر
PPE_BGR  = {'ok': (60, 150, 60), 'missing': (40, 40, 210), 'unknown': (110, 110, 110)}
PPE_TXT  = {'ok': 'OK', 'missing': 'NO', 'unknown': '?'}
DARK     = (45, 45, 45)

def chip_row(img, x, y, chips, fs, above=True):
    """بيرسم صف chips (نص أبيض على خلفية ملونة). above=True يعني الصف فوق النقطة y، وإلا تحتها."""
    th = max(1, int(round(fs * 2)))
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0] for t, _ in chips]
    ph = max(s[1] for s in sizes) + int(10 * fs) + 4
    top = y - ph - 2 if above else y + 2
    if top < 0:
        top = 0
    H, W = img.shape[:2]
    total = sum(tw + int(12 * fs) + 4 + 2 for tw, _ in sizes)
    x = int(max(0, min(x, W - total)))                      # الصف كله يفضل جوه الصورة
    top = min(top, H - ph - 1)
    for (t, bg), (tw, tht) in zip(chips, sizes):
        w = tw + int(12 * fs) + 4
        cv2.rectangle(img, (x, top), (x + w, top + ph), bg, -1)
        cv2.putText(img, t, (x + int(6 * fs) + 2, top + ph - int(5 * fs) - 3), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), th, cv2.LINE_AA)
        x += w + 2

def draw_v2(img, persons, objs, pstate, ostate, risk, n, zones, show_trails=True):
    out = img.copy()
    scale = max(1.0, img.shape[0] / 720)
    fs, th = 0.55 * scale, max(2, int(2 * scale))

    for z in zones:                                                    # المناطق المحظورة (شفافة)
        ov = out.copy()
        cv2.fillPoly(ov, [z.astype(np.int32)], (0, 0, 255))
        out = cv2.addWeighted(ov, 0.18, out, 0.82, 0)
        cv2.polylines(out, [z.astype(np.int32)], True, (0, 0, 255), th)

    for o in objs:
        if o.get('id') is None:
            continue
        x1, y1, x2, y2 = map(int, o['box'])
        mov = ostate.is_moving(o['id'])
        col = (255, 120, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        chip_row(out, x1, y1, [(f"{o['name']} #{o['id']}", col), ('MOVING' if mov else 'static', DARK)], fs)

    present, alerts = set(), []
    for p in persons:
        tid = p.get('id')
        if tid is None:
            continue
        present.add(tid)
        r = risk.get(tid, dict(level=0, dist=None, ttc=float('inf'), obj=None, zone=False))
        lvl = r['level']
        hat, vest = pstate.stable(tid, 'Hardhat'), pstate.stable(tid, 'Vest')
        col = RISK_BGR[lvl]
        x1, y1, x2, y2 = map(int, p['box'])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        chip_row(out, x1, y1, [(f"#{tid}", DARK), (f"H {PPE_TXT[hat]}", PPE_BGR[hat]),
                               (f"V {PPE_TXT[vest]}", PPE_BGR[vest]), (f"{pstate.speed_ms(tid):.1f} m/s", DARK)], fs)
        if lvl >= 1:
            txt = f"{LEVELS[lvl]}"
            if r['dist'] is not None:
                txt += f" {r['dist']:.1f}m"
            if r['ttc'] < 9.9:
                txt += f" TTC {r['ttc']:.1f}s"
            if r.get('zone'):
                txt += ' ZONE'
            chip_row(out, x1, y2, [(txt, col)], fs, above=False)
        if lvl >= 3:
            alerts.append(tid)
        if show_trails:
            pts = pstate.trail(tid)
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(out, a, b, col, max(1, th - 1), cv2.LINE_AA)
            vx, vy = pstate.velocity(tid)
            if math.hypot(vx, vy) > 8:                                    # سهم الاتجاه (حركة نص ثانية)
                fx, fy = (x1 + x2) // 2, y2
                cv2.arrowedLine(out, (fx, fy), (int(fx + vx * 0.5), int(fy + vy * 0.5)), col, th, tipLength=0.3)

    for tid, box in pstate.held(n, present):                              # اختفى لحظيًا: نرسمه بخط رفيع رمادي
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (200, 200, 200), 1)

    if alerts:                                                            # شريط تنبيه
        msg = 'ALERT: HIGH RISK  ' + ' '.join(f"#{t}" for t in alerts)
        cv2.rectangle(out, (0, 0), (out.shape[1], int(34 * scale)), (0, 0, 200), -1)
        cv2.putText(out, msg, (10, int(24 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255),
                    max(1, th - 1), cv2.LINE_AA)
    return out, len(present) + len(pstate.held(n, present))



# ================== NOTEBOOK CELL 12 ==================
# ================= Fire & Smoke Detection =================
# محتاج Internet = On في Kaggle (أول مرة بس علشان ينزل الموديل)
from huggingface_hub import hf_hub_download

fire_model = YOLO(hf_hub_download('rabahdev/fire-smoke-yolov8n', 'best.pt'))
print(fire_model.names)

FIRE = dict(conf={'fire': 0.40, 'smoke': 0.45},  # زوّدها لو فيه إنذارات كاذبة
            window=8, need=5)                    # إنذار الفيديو: 5 من آخر 8 فريمات
FIRE_BGR = {'fire': (0, 0, 255), 'smoke': (130, 130, 130)}

def detect_fire(img):
    r = fire_model.predict(img, conf=min(FIRE['conf'].values()), imgsz=640, device=DEVICE, verbose=False)[0]
    dets = [dict(name=r.names[int(b.cls)].lower(), conf=float(b.conf), box=b.xyxy[0].tolist()) for b in r.boxes]
    return [d for d in dets if d['conf'] >= FIRE['conf'].get(d['name'], 0.4)]

def draw_fire(img, dets, alarm):
    for d in dets:
        x1, y1, x2, y2 = map(int, d['box'])
        col = FIRE_BGR.get(d['name'], (0, 0, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        cv2.putText(img, f"{d['name'].upper()} {d['conf']:.2f}", (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    if alarm:                                    # شريط تحت شريط الـ HIGH RISK
        s = max(1.0, img.shape[0] / 720)
        cv2.rectangle(img, (0, int(36 * s)), (img.shape[1], int(70 * s)), (0, 0, 150), -1)
        cv2.putText(img, 'CRITICAL: ' + ' + '.join(alarm).upper() + ' DETECTED', (10, int(61 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), 2)
    return img

fire_hist = deque(maxlen=FIRE['window'])
fire_log = []                                    # الفريمات اللي كان فيها إنذار حريق/دخان

if '_draw_base' not in globals():
    _draw_base, _draw_v2_base = draw, draw_v2

def draw(img, persons, objs):                    # للصور: فريم واحد
    dets = detect_fire(img)
    return draw_fire(_draw_base(img, persons, objs), dets, sorted({d['name'] for d in dets}))

def draw_v2(img, persons, objs, pstate, ostate, risk, n, zones, show_trails=True):   # للفيديو
    if n == 0:
        fire_hist.clear(); fire_log.clear()
    out, shown = _draw_v2_base(img, persons, objs, pstate, ostate, risk, n, zones, show_trails)
    dets = detect_fire(img)
    fire_hist.append({d['name'] for d in dets})
    alarm = [k for k in ('fire', 'smoke') if sum(k in f for f in fire_hist) >= FIRE['need']]
    if alarm:
        fire_log.append(dict(frame=n, alarm='+'.join(alarm)))
    return draw_fire(out, dets, alarm), shown


# ================== NOTEBOOK CELL 13 ==================
def process_video_v2(path, out_path, max_sec=10, use_coco=True, zones=None, events_dir='/kaggle/working/events'):
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(5) or 25
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    ptrack, otrack = Tracker(fps), Tracker(fps)
    print('tracker:', ptrack.kind)
    pstate, ostate = TrackState(fps), TrackState(fps)
    engine = RiskEngine(fps, (w, h), zones=zones, events_dir=events_dir)
    no_status = {'Hardhat': 'unknown', 'Vest': 'unknown'}
    raw_counts, shown_counts, ids_seen, n = [], [], set(), 0

    while n < int(fps * max_sec):
        ok, frame = cap.read()
        if not ok:
            break
        raw = detect(frame, use_coco=use_coco)
        persons, objs = clean(raw)
        ptrack.update(persons)
        otrack.update(objs)
        for p in persons:
            if p.get('id') is not None:
                pstate.update(p['id'], n, p['box'], p['status'])
                ids_seen.add(p['id'])
        for o in objs:
            if o.get('id') is not None:
                ostate.update(o['id'], n, o['box'], no_status)
        risk = engine.step(n, persons, objs, pstate, ostate)
        vis, shown = draw_v2(frame, persons, objs, pstate, ostate, risk, n, engine.zones)
        engine.attach_frame(vis)
        out.write(vis)
        raw_counts.append(len(persons)); shown_counts.append(shown)
        n += 1
        if n % 50 == 0:
            print(n, 'frames done')
    cap.release(); out.release()
    events = engine.finalize(n)

    flicker = lambda c: sum(1 for a, b in zip(c[:-1], c[1:]) if a != b) / max(1, len(c) - 1)
    print('done', n, 'frames')
    print('عدد الـ IDs المختلفة للأشخاص:', len(ids_seen))
    print(f'وميض عدد الأشخاص  بدون تتبع: {flicker(raw_counts):.2f} | مع تتبع: {flicker(shown_counts):.2f}')
    if len(events):
        events.to_csv(os.path.join(os.path.dirname(events_dir.rstrip('/')), 'events.csv'), index=False)
    return pstate, ostate, engine, events



# ================== NOTEBOOK CELL 14 ==================
coco_model = coco_x
out_dir = '/kaggle/working/egypt_results'
os.makedirs(out_dir, exist_ok=True)

rows, saved = [], []
for f in files:
    img = cv2.cvtColor(np.array(Image.open(f).convert('RGB')), cv2.COLOR_RGB2BGR)
    raw, persons, objs, cables = analyze(img)

    stem = os.path.splitext(os.path.basename(f))[0]
    path = os.path.join(out_dir, stem + '.jpg')
    cv2.imwrite(path, draw_cables(draw(img, persons, objs), cables))
    saved.append(path)

    rows.append({
        'image': stem,
        'Person_old': sum(d['name'] == PERSON and d.get('src') == 'ppe'
                          and d['conf'] >= CFG['min_conf']['Person'] for d in raw),
        'Person_new': len(persons),
        'no_helmet':  sum(p['status']['Hardhat'] == 'missing' for p in persons),
        'no_vest':    sum(p['status']['Vest'] == 'missing' for p in persons),
        'unknown_ppe': sum('unknown' in (p['status']['Hardhat'], p['status']['Vest']) for p in persons),
        'machinery': sum(o['name'] == 'machinery' for o in objs),
        'vehicle':   sum(o['name'] == 'vehicle' for o in objs),
        'near_miss': sum(bool(p['near']) for p in persons),
        'cables':    len(cables),
    })

df = pd.DataFrame(rows)
df.to_csv(os.path.join(out_dir, 'summary.csv'), index=False)
display(df)
print('Total persons  old:', int(df.Person_old.sum()), '| new:', int(df.Person_new.sum()))


# ================== NOTEBOOK CELL 15 ==================
# ---------------- VISUAL CHECK: all images in a grid ----------------
cols = 3
n = len(saved)
fig, axes = plt.subplots((n + cols - 1)//cols, cols, figsize=(18, 5.5*((n + cols - 1)//cols)))
for ax in np.array(axes).ravel(): ax.axis('off')
for ax, p in zip(np.array(axes).ravel(), saved):
    ax.imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
    ax.set_title(os.path.basename(p), fontsize=9)
plt.tight_layout(); plt.show()


# ================== NOTEBOOK CELL 16 ==================
for p in saved[:4]:          # غيّرها لـ saved[4:8] ثم saved[8:12]
    plt.figure(figsize=(10, 7))
    plt.imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
    plt.axis('off'); plt.title(os.path.basename(p)); plt.show()


# ================== NOTEBOOK CELL 17 ==================
t = [f for f in files if 'images (10)' in f][0]
img = cv2.cvtColor(np.array(Image.open(t).convert('RGB')), cv2.COLOR_RGB2BGR)

print('--- موديلك')
r = ppe_model.predict(img, conf=0.05, imgsz=1280, device=DEVICE, verbose=False)[0]
for d in sorted(parse(r), key=lambda d: -d['conf']):
    print(d['name'], round(d['conf'], 2), [int(x) for x in d['box']])

print('--- COCO (person فقط)')
rc = coco_model.predict(img, conf=0.05, imgsz=1280, classes=[0], device=DEVICE, verbose=False)[0]
for b in rc.boxes:
    print('person', round(float(b.conf), 2), [int(x) for x in b.xyxy[0]])


# ================== NOTEBOOK CELL 18 ==================
import glob, cv2

VIDEO = [v for v in glob.glob('/kaggle/input/**/test-video/**/*.*', recursive=True)
         if v.lower().endswith(('.mp4', '.mov', '.avi', '.webm', '.mkv'))]
print(VIDEO)

cap = cv2.VideoCapture(VIDEO[0])
print('size', int(cap.get(3)), 'x', int(cap.get(4)), '| fps', cap.get(5), '| frames', int(cap.get(7)))
cap.release()


# ================== NOTEBOOK CELL 19 ==================
coco_model = coco_m                     # الموديل المتوسط علشان السرعة
CFG['min_conf']['machinery'] = 0.30
CFG['min_conf']['vehicle']   = 0.30
CFG['assoc'] = 'region'

# منطقة محظورة (اختياري): نسب من أبعاد الفيديو. مثال لمستطيل في الجنب اليمين التحتاني:
# RESTRICTED_ZONES = [[(0.60, 0.45), (0.98, 0.45), (0.98, 0.98), (0.60, 0.98)]]

pstate, ostate, engine, events = process_video_v2(
    VIDEO[0], '/kaggle/working/result_tracked.mp4', max_sec=10, zones=RESTRICTED_ZONES)

print('\n--- Track History (أشخاص) ---');  display(pstate.summary())
print('--- Track History (معدات) ---');   display(ostate.summary())
print('--- Near-miss events ---');          display(events)


# ================== NOTEBOOK CELL 20 ==================
# إعدادات الفيديو: نفس حدود الفيديو الأول للمعدات (0.30) علشان ما نخسرش اكتشافات
CFG['min_conf']['machinery'] = 0.30
CFG['min_conf']['vehicle']   = 0.30
coco_model = coco_m                 # الموديل المتوسط للسرعة (معرّف في الخلية الجديدة تحت)
USE_COCO   = True                   # جرّب False لو الوميض كتير

cap = cv2.VideoCapture(VIDEO[0])
w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(5) or 25
MAX_FRAMES = int(fps * 10)

scale = min(1.0, 960 / w)           # كل جنب بعرض 960 كحد أقصى
sw, sh = int(w * scale), int(h * scale)
out = cv2.VideoWriter('/kaggle/working/result_compare.mp4',
                      cv2.VideoWriter_fourcc(*'mp4v'), fps, (sw * 2, sh))

def label(img, text):
    cv2.putText(img, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 4)
    cv2.putText(img, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return img

n = 0
while n < MAX_FRAMES:
    ok, frame = cap.read()
    if not ok:
        break
    r = ppe_model.predict(frame, conf=0.3, imgsz=960, device=DEVICE, verbose=False)[0]
    old = r.plot(line_width=2)                                       # الطريقة الأولى
    raw, persons, objs, cables = analyze(frame, use_coco=USE_COCO, refine=False)
    new = draw_cables(draw(frame, persons, objs), cables)            # الطريقة الجديدة
    pair = np.hstack([label(cv2.resize(old, (sw, sh)), 'OLD'),
                      label(cv2.resize(new, (sw, sh)), 'NEW')])
    out.write(pair)
    n += 1
    if n % 50 == 0:
        print(n, 'frames done')

cap.release()
out.release()
print('done', n, 'frames')


# ================== NOTEBOOK CELL 21 ==================
!ffmpeg -y -loglevel error -i /kaggle/working/result_tracked.mp4 -vcodec libx264 -pix_fmt yuv420p /kaggle/working/result_tracked_h265.mp4


# ================== NOTEBOOK CELL 22 ==================
import glob, os
from IPython.display import Video, display

videos = sorted(v for v in glob.glob('/kaggle/input/**/test-video-ai/**/*', recursive=True)
                if v.lower().endswith(('.mp4', '.mov', '.avi', '.webm', '.mkv')))
print(len(videos), 'videos:', videos)

coco_model = coco_m
CFG['min_conf']['machinery'] = 0.30
CFG['min_conf']['vehicle'] = 0.30

for v in videos:
    name = os.path.splitext(os.path.basename(v))[0]
    folder = f'/kaggle/working/{name}'
    os.makedirs(folder, exist_ok=True)
    print('\n==========', name)

    _, _, _, events = process_video_v2(v, f'{folder}/raw.mp4', max_sec=10,
                                       zones=RESTRICTED_ZONES, events_dir=f'{folder}/events')
    display(events)
    print('fire/smoke frames:', len(fire_log))

    os.system(f'ffmpeg -y -loglevel error -i "{folder}/raw.mp4" -vcodec libx264 -pix_fmt yuv420p "{folder}/result.mp4"')
    display(Video(f'{folder}/result.mp4', embed=True, width=800))
