#!/usr/bin/env python3
"""Transport measure: mode/res/fps. Phone encodes (CommandHub) + phone
decodes (Termux probe) ONLY. No raw. Lag/disruption/fake-gray = INVALID,
wrong data worse than little data. Miguel rule 2026-12-30.
Example Galaxy: python3 transport_measure.py --hub-url http://127.0.0.1:8080 --camera-id 2 --modes gl,mono --res 2560x1920,1920x1440,960x720 --fps 30,24,20
Example TCL: ... --camera-id 0 --modes mono,gl --res 1280x720,960x720,640x480 --fps 20,15 --torch on --min-bright 20
"""
import argparse, json, subprocess, sys
p=argparse.ArgumentParser()
p.add_argument('--hub-url',required=True); p.add_argument('--camera-id',required=True)
p.add_argument('--modes',default='gl,mono,colour'); p.add_argument('--res',required=True); p.add_argument('--fps',default='30,24,20,15')
p.add_argument('--seconds',type=float,default=30); p.add_argument('--warmup',type=float,default=5)
p.add_argument('--torch'); p.add_argument('--min-bright',type=float,default=0); p.add_argument('--probe',default='sustained_probe.py')
p.add_argument('--out',default='transport_results.json'); p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
assert 'raw' not in a.modes, 'raw forbidden'
def judge(d,fps,mode):
    reasons=[]
    if d.get('verdict')!='ok': reasons.append(str(d.get('verdict')))
    dec,enc=d.get('dec_fps') or 0,d.get('enc_fps') or 0
    if dec < 0.90*fps: reasons.append(f'dec {dec} <90% target {fps} (lag/ceiling)')
    if enc and dec < 0.95*enc: reasons.append(f'dec {dec} <95% enc {enc} (decoder lag)')
    if (d.get('gap_p95_ms') or 999) > max(2500/fps,150): reasons.append('gap_p95 too high (disruption)')
    if (d.get('dec_fps_last10s') or 0) < 0.9*(d.get('dec_fps_first10s') or 1): reasons.append('last10 decay (thermal/lag)')
    if mode in ('gl','mono') and (d.get('spread_median') if d.get('spread_median') is not None else 99) > 2.0: reasons.append('NOT GRAY spread>2')
    if a.min_bright and (d.get('bright_median') or 0) < a.min_bright: reasons.append('dark')
    return reasons
cells=[]
for mode in a.modes.split(','):
 for res in a.res.split(','):
  w,h=map(int,res.split('x'))
  for fps in map(int,a.fps.split(',')):
    if a.dry_run:
        d={'dec_fps':fps*0.99,'enc_fps':fps,'gap_p95_ms':1000/fps,'dec_fps_first10s':fps,'dec_fps_last10s':fps,'spread_median':0,'bright_median':100,'verdict':'ok'}
    else:
        cmd=[sys.executable,a.probe,'--hub-url',a.hub_url,'--camera-id',a.camera_id,'--res',res,'--mode',mode,'--fps',str(fps),'--warmup',str(a.warmup),'--seconds',str(a.seconds),'--min-bright',str(a.min_bright),'--label',f'measure-{mode}-{res}@{fps}']
        if a.torch: cmd+=['--torch',a.torch]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=a.seconds+a.warmup+90)
        try: d=json.loads(r.stdout.strip().splitlines()[-1])
        except Exception: d={'verdict':'INVALID no output','stderr':r.stderr[-300:]}
    reasons=judge(d,fps,mode)
    cell={'mode':mode,'res':res,'fps':fps,'dec_fps':d.get('dec_fps'),'enc_fps':d.get('enc_fps'),'spread':d.get('spread_median'),'bright':d.get('bright_median'),'gap_p95_ms':d.get('gap_p95_ms'),'valid':not reasons,'invalid_reasons':reasons,'raw':d}
    cells.append(cell); print(json.dumps({k:v for k,v in cell.items() if k!='raw'}),flush=True)
print('\n| mode | res | fps | dec | enc | spread | bright | gap_p95 | verdict |')
print('|---|---|---|---|---|---|---|---|---|')
for c in cells: print(f"| {c['mode']} | {c['res']} | {c['fps']} | {c['dec_fps']} | {c['enc_fps']} | {c['spread']} | {c['bright']} | {c['gap_p95_ms']} | {'OK' if c['valid'] else 'INVALID '+'; '.join(c['invalid_reasons'])} |")
json.dump({'cells':cells},open(a.out,'w'),indent=1)
