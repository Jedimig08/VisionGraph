#!/usr/bin/env python3
"""Transport measure: mode/res/fps. Phone encodes (CommandHub) + phone
decodes (Termux probe) ONLY. No raw. Lag/disruption/fake-gray = INVALID,
wrong data worse than little data. Miguel rule 2026-12-30.
Example Galaxy: python3 transport_measure.py --hub-url http://127.0.0.1:8080 --camera-id 2 --modes gl,mono --res 2560x1920,1920x1440,960x720 --fps 30,24,20
Example TCL: ... --camera-id 0 --modes mono,gl --res 1280x720,960x720,640x480 --fps 20,15 --torch on --min-bright 20
"""
import argparse, json, statistics, sys, threading, time, urllib.parse, urllib.request
sys.path.insert(0,'.')
import sources
MAX_GRAY_SPREAD=2.0
def channel_spread(rgb):
    import numpy as np
    f=np.asarray(rgb).astype(np.int16)
    return float(np.mean(f.max(axis=2)-f.min(axis=2)))
def stats(hub):
    try:
        with urllib.request.urlopen(hub.rstrip("/")+"/api/camera/stats", timeout=5) as r:
            data = json.load(r)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def verdict_for(mode, spread_max, st, enc, dec, stalled=False):
    if stalled:
        return "STALL no frames within stall timeout"
    if mode == "raw":
        return "raw ok (no encoded comparison)"
    pipeline = str(st.get("h264Pipeline") or "")
    if "camerax" in pipeline.lower():
        return "INVALID CameraX fallback"
    reported = st.get("grayscaleMode")
    if mode in ("mono", "gl"):
        if spread_max is None:
            return "INVALID unmeasured gray"
        if spread_max > MAX_GRAY_SPREAD:
            return f"INVALID NOT GRAY spread_max {spread_max:.1f}"
        if reported and reported != mode:
            return f"INVALID mode mismatch stats={reported}"
    if mode == "colour" and reported and reported not in ("color","off"):
        return f"INVALID mode mismatch stats={reported}"
    if not st:
        return "INVALID stats unavailable"
    if enc and dec > float(enc) * 1.15 + 1:
        return "INVALID backlog decoded>encoded"
    if enc and dec < float(enc) * 0.8:
        return "DECODER LAG"
    return "ok"

def window_fps(arrivals, start, end):
    pts = [t for t in arrivals if start <= t < end]
    if len(pts) < 2:
        return None
    return round((len(pts) - 1) / (pts[-1] - pts[0]), 2)

def probe_cell(hub_url,camera_id,res,mode,fps,warmup,seconds,torch,min_bright):
    base = hub_url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
    camera = urllib.parse.quote(str(camera_id), safe="")
    if mode == "raw":
        url = f"{base}/gray-ws/{camera}?res={res}&fps={fps}"
        src = sources.RawGrayWebSocketSource(url)
    else:
        w, h = map(int, res.split("x"))
        bitrate = int(min(50_000_000, max(8_000_000, w * h * fps * 0.09)))
        url = f"{base}/h264-ws/{camera}?res={res}&fps={fps}&bitrate={bitrate}"
        if mode in ("mono", "gl"):
            url += f"&grayscale={mode}"
        src = sources.h264_source(url, grayscale=False)
    def apply_torch():
        req=urllib.request.Request(hub_url.rstrip("/")+"/api/camera/control?torch="+("true" if torch=="on" else "false"), method="POST")
        urllib.request.urlopen(req, timeout=5).read()
    if torch and 0>0:
        threading.Timer(0, lambda: apply_torch()).start()
    elif torch:
        try:
            apply_torch()
        except Exception as e:
            return {"res":res,"mode":mode,"verdict":f"INVALID torch control failed {e}"}
    arrivals = []; spreads = []; brights = []
    first = None; measure_start = None; warm = 0
    st = {}; last_stats_at = 0.0; stalled = False; last_frame_at = None
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            now = time.monotonic()
            if last_frame_at is not None and now - last_frame_at > 10.0:
                stalled = True
                break
            last_frame_at = now
            if now - last_stats_at >= 1.0:
                fetched = stats(hub_url)
                if fetched:
                    st = fetched
                last_stats_at = now
            if first is None:
                first = now
            if measure_start is None:
                warm += 1
                if now - first >= warmup:
                    measure_start = now; arrivals = []
                continue
            arrivals.append(now)
            if len(arrivals) % 30 == 1:
                spreads.append(channel_spread(frame) if getattr(frame, "ndim", 0) == 3 else 0.0)
                brights.append(float(frame.mean()))
            if now - measure_start >= seconds:
                break
    finally:
        src.close()
    enc = st.get("encodedFps", st.get("currentFps"))
    try:
        enc = float(enc) if enc is not None else None
    except (TypeError, ValueError):
        enc = None
    elapsed = (arrivals[-1] - arrivals[0]) if len(arrivals) >= 2 else 0
    dec = (len(arrivals) - 1) / elapsed if elapsed else 0
    gaps = [b - a_ for a_, b in zip(arrivals, arrivals[1:])]
    spread_max = max(spreads) if spreads else None
    verdict = verdict_for(mode, spread_max, st, enc, dec, stalled)
    if len(arrivals) < 2: verdict = "INVALID empty/short run"
    bright_med = statistics.median(brights) if brights else None
    if min_bright and (bright_med is None or bright_med < min_bright): verdict = f"INVALID dark bright_median={bright_med} < {min_bright}"
    return {
        "label": '', "res": res, "mode": mode, "torch": torch, "stats": st, "warmup_frames_discarded": warm,
        "frames": len(arrivals), "elapsed": round(elapsed, 3),
        "enc_fps": enc, "dec_fps": round(dec, 2),
        "dec_fps_first10s": window_fps(arrivals, arrivals[0], arrivals[0] + 10) if arrivals else None,
        "dec_fps_last10s": window_fps(arrivals, arrivals[-1] - 10, arrivals[-1] + 1) if arrivals else None,
        "spread_median": round(statistics.median(spreads), 3) if spreads else None,
        "spread_max": round(spread_max, 3) if spread_max is not None else None,
        "bright_median": round(statistics.median(brights), 2) if brights else None,
        "gap_median_ms": round(statistics.median(gaps) * 1000, 2) if gaps else None,
        "gap_p95_ms": round(sorted(gaps)[min(len(gaps) - 1, int(len(gaps) * 0.95))] * 1000, 2) if gaps else None,
        "pipeline": st.get("h264Pipeline"), "grayMode": st.get("grayscaleMode"),
        "locks": st.get("locksApplied"), "verdict": verdict}


p=argparse.ArgumentParser()
p.add_argument('--hub-url',required=True); p.add_argument('--camera-id',required=True)
p.add_argument('--modes',default='gl,mono,colour'); p.add_argument('--res',required=True); p.add_argument('--fps',default='30,24,20,15')
p.add_argument('--seconds',type=float,default=30); p.add_argument('--warmup',type=float,default=5)
p.add_argument('--torch'); p.add_argument('--min-bright',type=float,default=0); p.add_argument('--out',default='transport_results.json'); p.add_argument('--dry-run',action='store_true')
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
        d=probe_cell(a.hub_url,a.camera_id,res,mode,fps,a.warmup,a.seconds,a.torch,a.min_bright)
    reasons=judge(d,fps,mode)
    cell={'mode':mode,'res':res,'fps':fps,'dec_fps':d.get('dec_fps'),'enc_fps':d.get('enc_fps'),'spread':d.get('spread_median'),'bright':d.get('bright_median'),'gap_p95_ms':d.get('gap_p95_ms'),'valid':not reasons,'invalid_reasons':reasons,'raw':d}
    cells.append(cell); print(json.dumps({k:v for k,v in cell.items() if k!='raw'}),flush=True)
print('\n| mode | res | fps | dec | enc | spread | bright | gap_p95 | verdict |')
print('|---|---|---|---|---|---|---|---|---|')
for c in cells: print(f"| {c['mode']} | {c['res']} | {c['fps']} | {c['dec_fps']} | {c['enc_fps']} | {c['spread']} | {c['bright']} | {c['gap_p95_ms']} | {'OK' if c['valid'] else 'INVALID '+'; '.join(c['invalid_reasons'])} |")
json.dump({'cells':cells},open(a.out,'w'),indent=1)
