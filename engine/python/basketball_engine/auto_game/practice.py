"""Read-only, on-demand practice suggestions for fixed 16:9 courts."""
import subprocess

import cv2
import numpy as np

from .media import InputError


def motion(ffmpeg, state, event):
    x = round(sum(event['box'][::2]) * 240 / state['width'])
    y = round(event['box'][1] * 270 / state['height'])
    if not (150 < x < 330 and 60 < y < 145 and event['ms'] >= 5000):
        return None
    cmd = [str(ffmpeg), '-nostdin', '-v', 'error', '-xerror', '-ss', str(event['ms']/1000-5),
           '-i', state['path'], '-an', '-vf', 'fps=6,scale=480:270,format=gray',
           '-frames:v', '49', '-f', 'rawvideo', 'pipe:1']
    try:
        data = subprocess.check_output(cmd, timeout=25, stderr=subprocess.PIPE,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError) as exc:
        raise InputError(f"练习复核在 {event['ms']/1000:.1f} 秒解码失败，未修改记录。") from exc
    if len(data) != 49*270*480:
        return None
    crop = np.frombuffer(data, np.uint8).reshape(49, 270, 480)[:, y-54:y+126, x-150:x+150]
    activity = []
    for a, b in zip(crop, crop[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 13, 3, 5, 1.1, 0)
        shift = np.median(flow[:48:3, ::3], axis=(0, 1))
        speed = np.linalg.norm(flow-shift, axis=2).reshape(15, 12, 25, 12).mean((1, 3))
        activity.append(speed[8:14, 2:23].astype(np.float16) > 3)
    return [float(np.mean(activity[a:b])) for a, b in ((0, 18), (18, 30), (30, 48))]


def suggest(state, measure):
    if state['width']*9 != state['height']*16:
        return {}
    raw = state['events']
    events = [e for e in raw if e['result'] == 'likely' and e['scope'] != 'side']
    ids = {e['id']: i for i, e in enumerate(events)}
    selected = {}
    samples = {}

    def gap(i):
        if i == 0:
            return float('inf')
        a, b = events[i-1:i+1]
        if a['epoch'] != b['epoch'] or (a['hoop'] != b['hoop'] and
                max(abs(x-y) for x, y in zip(a['box'], b['box'])) > .2*(b['box'][2]-b['box'][0])):
            return float('inf')
        return b['ms']-a['ms']

    def sample(i):
        e = events[i]
        if (e['verdict'] != 'pending' or e.get('practice') or e['phase'] != 'unknown'
                or e['conflicts'] or e.get('name') or e.get('corrected')
                or any(z['hoop'] == e['hoop'] and 0 < e['ms']-z['ms'] < 1800
                       and z['reason'] == 'bounce' for z in raw)):
            return None
        if i not in samples:
            samples[i] = measure(e)
        return samples[i]

    for hint in state['rotationHints']:
        group = [ids.get(k, -1) for k in hint['ids']]
        if not group or group[0] < 0 or group != list(range(group[0], group[-1]+1)):
            continue
        for i in group:
            if not 600 <= gap(i) <= 30000:
                continue
            flow = sample(i)
            if flow is None:
                continue
            if i > group[0] and gap(i) <= 7000:
                selected[i] = 'rapid'
            elif flow[0] < .05 and (i != group[0] or max(flow[1:]) < .05):
                selected[i] = 'quiet'
        for i in group[1:-1]:
            if (i not in selected and i-1 in selected and i+1 in selected
                    and 600 <= min(gap(i), gap(i+1)) and max(gap(i), gap(i+1)) <= 15000):
                flow = sample(i)
                if flow is not None and flow[2] < .05:
                    selected[i] = 'between'
        i = group[-1]+1
        if (len(group) >= 3 and i < len(events) and 30000 < gap(i) <= 45000
                and all(selected.get(j) == 'rapid' for j in group[-2:])):
            flow = sample(i)
            if flow is not None and max(flow[1:]) < .05:
                selected[i] = 'followup'
    return {events[i]['id']: kind for i, kind in selected.items()}
