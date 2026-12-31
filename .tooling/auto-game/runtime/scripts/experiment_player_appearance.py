"""Experimental shooter-appearance baseline; run locally with full OpenCV.

This is not a production recognizer. Project data are read-only and no
identity labels are written. Chronologically separated clips from one game
provide only a preliminary within-game comparison.
"""
import argparse, cv2, sqlite3, json, collections

parser = argparse.ArgumentParser()
parser.add_argument('--project-db', required=True, help='Path to an existing project.db')
args = parser.parse_args()
if not hasattr(cv2, 'HOGDescriptor'):
    raise RuntimeError('This experiment requires an OpenCV build with HOGDescriptor')
from pathlib import Path
p=Path(args.project_db).resolve()
c=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
video=c.execute('select source_path from videos limit 1').fetchone()[0]
rows=[dict(r) for r in c.execute('''select c.id,c.event_time_ms,c.evidence_json,r.player_id from candidates c join candidate_reviews r on c.id=r.candidate_id join players p on p.id=r.player_id where r.status != 'excluded' order by c.event_time_ms''')]
by=collections.defaultdict(list)
for r in rows:
 if all(abs(r['event_time_ms']-o['event_time_ms'])>5000 for o in by[r['player_id']]):by[r['player_id']].append(r)
groups=sorted([x for x in by.values() if len(x)>=6],key=len,reverse=True)[:4]
print('group_sizes',[len(x) for x in groups],flush=True)
cap=cv2.VideoCapture(video)
if not cap.isOpened(): raise RuntimeError('source video unavailable')
hog=cv2.HOGDescriptor();hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
res=[]
for group in groups:
 # Split chronologically with a separation gap; no near-duplicate sequence in both sets.
 n=len(group);chosen=group[:3]+group[n//2:n//2+3];split=3
 for idx,r in enumerate(chosen):
  e=json.loads(r['evidence_json']);trajectory=(e.get('overlay') or {}).get('trajectory') or []
  event=r['event_time_ms']/1000
  points=[x for x in trajectory if all(k in x for k in ('time','x','y')) and 0.4 <= event-float(x['time']) <= 3.5]
  if not points:continue
  point=min(points,key=lambda x:float(x['time']));t=float(point['time']);cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read()
  if not ok:continue
  h,w=frame.shape[:2];scale=960/w;im=cv2.resize(frame,(960,round(h*scale)))
  rects,weights=hog.detectMultiScale(im,winStride=(8,8),padding=(8,8),scale=1.06)
  bx,by=float(point['x'])*scale,float(point['y'])*scale
  choices=[]
  for (x,y,rw,rh),conf in zip(rects,weights):
   dist=((bx-(x+rw/2))**2+(by-(y+rh*.23))**2)**.5
   if dist < 170:choices.append((dist,x,y,rw,rh))
  if not choices:continue
  dist,x,y,rw,rh=min(choices);crop=im[max(0,int(y+rh*.18)):min(im.shape[0],int(y+rh*.82)),max(0,x):min(im.shape[1],x+rw)]
  if crop.size==0:continue
  hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV);hist=cv2.calcHist([hsv],[0,1],None,[18,16],[0,180,0,256]);hist=cv2.normalize(hist,None).flatten()
  res.append({'label':r['player_id'],'event':event,'part':'ref' if idx<split else 'test','hist':hist,'ball_player_distance':round(dist,1)})
 print('processed',len(res),flush=True)
cap.release()
refs=[x for x in res if x['part']=='ref'];tests=[x for x in res if x['part']=='test'];scores=[]
for item in tests:
 choices=sorted([(float(cv2.compareHist(item['hist'],x['hist'],cv2.HISTCMP_BHATTACHARYYA)),x['label']) for x in refs]);
 if choices:scores.append({'event':item['event'],'correct':choices[0][1]==item['label'],'best_distance':round(choices[0][0],3)})
print('result',json.dumps({'sampled':len(groups)*6,'extracted':len(res),'references':len(refs),'test_count':len(tests),'accuracy_count':len(scores),'correct':sum(x['correct'] for x in scores),'per_frame':scores},ensure_ascii=True),flush=True)
