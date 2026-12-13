#!/usr/bin/env python3
"""HHI-P01 Phase 2A, independent offline A/B association. Never runs GVHMR.

Commands: selftest, dev, freeze, generalize. No installation, downloads, manual
ID maps, source edits or overwriting previous experiment directories.
"""
import argparse
import collections
import datetime
import hashlib
import importlib.metadata
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest

import numpy as np


DEVELOPMENT = ('girlwalkchat', '008', '002')
GENERALIZATION = ('024_7f49118a', '019_fcc23570', '039_1f791160')
PARAMETERS = {
    'G_min': 5, 'IOU_split': 0.55, 'K': 8,
    'collapse_min_frames': 5,
    'T_sim': 0.60, 'T_margin': 0.08, 'competition_margin': 0.05,
    'feature_conf': 0.60, 'feature_max_iou': 0.35,
    'feature_min_height_ratio': 0.60, 'height_window': 30,
    'feature_spacing': 3, 'min_feature_samples': 2,
    'min_segment_observations': 3, 'min_height_fraction': 0.20,
    'min_area_fraction': 0.012, 'min_aspect': 0.12, 'max_aspect': 1.30,
    'anchor_clean_overlap': 3, 'max_duplicate_iou': 0.98,
    'prototype_policy': 'fixed_anchor_mean_no_self_training',
    'unresolved_policy': 'reject_without_fill_or_same_id_propagation',
    'feature_dtype': 'float32', 'seed': 0,
}
DETECTOR = dict(conf=0.1, iou=0.7, imgsz=640, classes=0,
                max_det=300, agnostic_nms=False)
TRACKER = dict(track_high_thresh=0.5, track_low_thresh=0.1,
               new_track_thresh=0.6, track_buffer=30, match_thresh=0.8)
WINDOWS = {
    'girlwalkchat': [(105, 195)], '008': [(245, 280), (465, 505)],
    '002': [(0, 599)], '024_7f49118a': [(400, 440)],
    '019_fcc23570': [(220, 310), (385, 520)],
    '039_1f791160': [(0, 599)],
}
SAMPLES = {
    'girlwalkchat': [0, 132, 136, 151, 161, 165, 167, 175, 195, 297],
    '008': [0, 57, 62, 250, 260, 263, 264, 265, 266, 267, 275, 280,
            470, 476, 477, 478, 479, 480, 490, 505, 600],
    '002': [0, 120, 240, 360, 480, 599],
    '024_7f49118a': [0, 400, 407, 410, 417, 421, 425, 430, 440, 599],
    '019_fcc23570': [0, 220, 229, 230, 249, 250, 263, 280, 298, 305, 310,
                     385, 396, 405, 420, 455, 480, 504, 520, 599],
    '039_1f791160': [0, 60, 66, 75, 82, 85, 145, 150, 160, 164, 170,
                     540, 542, 549, 555, 599],
}
REID_SHA = '6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    """Exclusive create, including reports. Partial directories remain diagnostic evidence."""
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    require([r['frame'] for r in rows] == list(range(len(rows))), 'Cache frame numbers are not 0..N-1')
    require(bool(rows), 'Empty detection cache')
    return rows


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = float(np.linalg.norm(x))
    require(np.isfinite(x).all() and norm > 1e-10, 'Invalid appearance embedding')
    return x / norm


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = float(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod())
    area_a = float(np.maximum(0, a[2:] - a[:2]).prod())
    area_b = float(np.maximum(0, b[2:] - b[:2]).prod())
    return intersection / max(area_a + area_b - intersection, 1e-12)


def observations(rows, width, height, cfg):
    items, byframe, byid = [], collections.defaultdict(list), collections.defaultdict(list)
    for row in rows:
        seen = set()
        for index, detection in enumerate(row['tracker_output']):
            tid = int(detection['track_id'])
            require(tid not in seen, f'Duplicate raw ID at frame {row["frame"]}: {tid}')
            seen.add(tid)
            box = np.asarray(detection['xyxy'], dtype=float)
            require(box.shape == (4,) and np.isfinite(box).all() and (box[2:] > box[:2]).all(),
                    f'Invalid tracker box at frame {row["frame"]}')
            bh, bw = float(box[3] - box[1]), float(box[2] - box[0])
            item = dict(key=len(items), frame=row['frame'], source_track_id=tid,
                        source_observation_index=index, xyxy=box.tolist(),
                        confidence=float(detection.get('confidence', 0)),
                        height=bh, area=bh*bw/(width*height), aspect=bw/bh,
                        overlap=0.0, duplicate=False)
            items.append(item); byframe[row['frame']].append(item); byid[tid].append(item)
    for sameframe in byframe.values():
        for a, b in itertools.combinations(sameframe, 2):
            overlap = iou(a['xyxy'], b['xyxy'])
            a['overlap'] = max(a['overlap'], overlap)
            b['overlap'] = max(b['overlap'], overlap)
            if overlap >= cfg['max_duplicate_iou']:
                a['duplicate'] = b['duplicate'] = True
    for sameid in byid.values():
        for item in sameid:
            neighbors = [v['height'] for v in sameid
                         if abs(v['frame']-item['frame']) <= cfg['height_window']]
            item['height_ratio'] = item['height'] / max(float(np.median(neighbors)), 1)
            item['foreground_scale'] = (item['height']/height >= cfg['min_height_fraction'] and
                                         item['area'] >= cfg['min_area_fraction'])
            item['clean'] = bool(item['foreground_scale'] and not item['duplicate'] and
                item['confidence'] >= cfg['feature_conf'] and item['overlap'] <= cfg['feature_max_iou'] and
                item['height_ratio'] >= cfg['feature_min_height_ratio'] and
                cfg['min_aspect'] <= item['aspect'] <= cfg['max_aspect'])
    return items, byframe, byid


def split_tracks(items, byframe, byid, cfg):
    hazard = {item['key']: item['overlap'] >= cfg['IOU_split'] for item in items}
    # Geometry-only collapse heuristic: two foreground boxes become one. This
    # marks uncertainty, not a claim that the single box really contains both.
    previous_count, collapsed = 0, False
    collapse_run=[]
    collapse_runs=[]
    for frame in range(max(byframe, default=-1)+1):
        current_count = sum(item['foreground_scale'] for item in byframe.get(frame, []))
        if previous_count >= 2 and current_count == 1:
            collapsed = True
        if current_count >= 2:
            if collapse_run:
                collapse_runs.append(collapse_run);collapse_run=[]
            collapsed = False
        if collapsed:
            collapse_run.append(frame)
        previous_count = current_count
    if collapse_run:collapse_runs.append(collapse_run)
    for run in collapse_runs:
        if len(run)<cfg['collapse_min_frames']:continue
        for frame in run:
            for item in byframe.get(frame,[]):hazard[item['key']]=True
    segments, events = [], []
    for tid, sameid in sorted(byid.items()):
        chunks, chunk = [], []
        for item in sameid:
            reasons = []
            if chunk:
                prev = chunk[-1]
                if item['frame'] - prev['frame'] - 1 >= cfg['G_min']:
                    reasons.append('missing_gap')
                if hazard[item['key']] != hazard[prev['key']]:
                    reasons.append('overlap_or_pair_collapse_boundary')
            if reasons:
                chunks.append(chunk); chunk = []
                events.append(dict(source_track_id=tid, before_frame=item['frame'],
                                   previous_frame=prev['frame'], reasons=reasons))
            chunk.append(item)
        if chunk:
            chunks.append(chunk)
        for number, chunk in enumerate(chunks):
            # A long pair-count collapse remains a split boundary. It does not
            # prove that the surviving box is contaminated. Apply all existing
            # per-observation quality and appearance gates even inside it.
            # True high-IoU boxes remain unclean under feature_max_iou.
            clean = sorted([item for item in chunk if item['clean']],
                           key=lambda item: (-item['confidence'], item['overlap'], item['frame']))
            chosen = []
            for item in clean:
                if all(abs(item['frame'] - other['frame']) >= cfg['feature_spacing'] for other in chosen):
                    chosen.append(item)
                if len(chosen) == cfg['K']:
                    break
            segment = dict(segment_id=f'{tid}:{number}', source_track_id=tid,
                start_frame=chunk[0]['frame'], end_frame=chunk[-1]['frame'],
                frames=[item['frame'] for item in chunk], observation_keys=[item['key'] for item in chunk],
                sample_keys=[item['key'] for item in chosen], sample_frames=[item['frame'] for item in chosen],
                clean_available=len(clean), hazardous_observations=sum(hazard[item['key']] for item in chunk),
                status='pending', reason=None)
            if len(chunk) < cfg['min_segment_observations']:
                segment.update(status='rejected', reason='short_segment')
            elif not any(item['foreground_scale'] for item in chunk):
                segment.update(status='rejected', reason='small_background_scale')
            elif len(chosen) < cfg['min_feature_samples']:
                segment.update(status='needs_review', reason='insufficient_clean_appearance')
            for item in chunk:
                item['segment_id'] = segment['segment_id']
            segments.append(segment)
    return sorted(segments, key=lambda s: (s['start_frame'], s['source_track_id'], s['segment_id'])), events


class Encoder:
    def __init__(self, weights, device):
        import torch
        require(importlib.metadata.version('boxmot') == '13.0.0', 'Expected existing BoxMOT13.0.0 environment')
        require(Path(weights).is_file() and digest(weights) == REID_SHA, 'ReID weight missing or hash differs')
        require(not device.startswith('cuda') or torch.cuda.is_available(), 'CUDA unavailable')
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        from boxmot.appearance.backends.pytorch_backend import PyTorchBackend
        self.backend = PyTorchBackend(Path(weights), torch.device(device), False)
        self.backend.model.eval()
        self.device = device
        classes=[PyTorchBackend,PyTorchBackend.__mro__[1],type(self.backend.model)]
        self.source_hashes={cls.__module__:digest(inspect.getfile(cls)) for cls in classes}
        self.source_sha256 = canonical_hash(self.source_hashes)

    def encode(self, boxes, image):
        import torch
        with torch.inference_mode():
            values = self.backend.get_features(np.asarray(boxes, dtype=np.float32), image)
        values = np.asarray(values, dtype=np.float32)
        require(values.ndim == 2 and len(values) == len(boxes) and np.isfinite(values).all(), 'Invalid ReID output')
        return np.stack([unit(value) for value in values])


def features(video, rows, items, segments, encoder, cache_root, weights):
    import cv2
    keys = sorted({k for segment in segments if segment['status'] == 'pending' for k in segment['sample_keys']})
    require(bool(keys), 'No geometrically clean appearance samples')
    signature = canonical_hash(dict(video_sha256=digest(video), weights_sha256=digest(weights),
        boxmot_version='13.0.0', backend_sha256=encoder.source_sha256, device=encoder.device,
        python=platform.python_version(), numpy=np.__version__, torch=importlib.metadata.version('torch'),
        opencv=cv2.__version__, samples=[(k,items[k]['frame'],items[k]['xyxy']) for k in keys]))
    cache_root.mkdir(parents=True, exist_ok=True)
    path = cache_root/(signature+'.npz'); proof_path = cache_root/(signature+'.json')
    if path.exists() and proof_path.exists():
        proof = read(proof_path); require(proof['npz_sha256'] == digest(path), 'Feature cache integrity mismatch')
        with np.load(path) as values:
            require(values['keys'].tolist() == keys, 'Feature cache key mismatch')
            vectors = values['features'].copy()
        return dict(zip(keys,vectors)), signature, proof
    require(not path.exists() and not proof_path.exists(), 'Incomplete feature cache; retain evidence and use a new cache directory')
    requested = collections.defaultdict(list)
    for key in keys:
        requested[items[key]['frame']].append(key)
    cap = cv2.VideoCapture(str(video)); vectors = {}; checked=[]; frame_number=0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        require(frame_number < len(rows), 'Video has more frames than cache')
        # Decode and verify every recorded frame hash, not only Top-K samples.
        expected = rows[frame_number].get('decoded_bgr_sha256')
        if expected:
            require(hashlib.sha256(image.tobytes()).hexdigest() == expected,
                    f'Decoded BGR SHA differs at frame {frame_number}; stop, do not bypass')
            checked.append(frame_number)
        if frame_number in requested:
            selected = requested[frame_number]
            encoded = encoder.encode([items[k]['xyxy'] for k in selected], image)
            vectors.update(zip(selected, encoded))
        frame_number += 1
    cap.release()
    require(frame_number == len(rows), f'Frame count differs: video {frame_number}, cache {len(rows)}')
    require(set(vectors) == set(keys), 'Missing requested ReID samples')
    np.savez_compressed(path, keys=np.array(keys), features=np.stack([vectors[k] for k in keys]))
    proof=dict(signature=signature, npz_sha256=digest(path), decoded_frames=frame_number,
               verified_bgr_hash_frames=checked, sample_count=len(keys), device=encoder.device)
    save(proof_path,proof)
    print('FEATURES_READY', len(keys), 'BGR_HASHES',len(checked),flush=True)
    return vectors, signature, proof


def anchor_pair(segments, items, vectors, cfg):
    eligible = [segment for segment in segments if segment['status'] == 'pending']
    pairs=[]
    for a,b in itertools.combinations(eligible,2):
        if a['source_track_id'] == b['source_track_id']:
            continue
        aa={items[k]['frame']:items[k] for k in a['observation_keys']}
        bb={items[k]['frame']:items[k] for k in b['observation_keys']}
        simultaneous=[f for f in aa.keys() & bb.keys() if aa[f]['clean'] and bb[f]['clean']]
        if len(simultaneous) < cfg['anchor_clean_overlap']:
            continue
        pa=unit(np.mean([vectors[k] for k in a['sample_keys']],axis=0))
        pb=unit(np.mean([vectors[k] for k in b['sample_keys']],axis=0))
        if 1-float(pa@pb) < cfg['T_margin']:
            continue
        area=float(np.median([aa[f]['area']+bb[f]['area'] for f in simultaneous]))
        pairs.append((min(simultaneous),-area,a['segment_id'],b['segment_id']))
    if not pairs:
        return None
    choice=min(pairs);lookup={segment['segment_id']:segment for segment in segments}
    raw_area=collections.defaultdict(float)
    for item in items:
        raw_area[item['source_track_id']]+=item['area']
    # A/B naming only; this does not transfer raw-ID identity past a split.
    return sorted([lookup[choice[2]],lookup[choice[3]]],
                  key=lambda s:(-raw_area[s['source_track_id']],s['source_track_id']))


def choose_batch(batch, occupied, cfg):
    """Exact two-person rectangular matching; unmatched is an explicit option."""
    candidates=[]
    for segment in batch:
        role=segment['candidate_role']
        if occupied[role].intersection(segment['frames']):
            segment.update(status='rejected',reason='same_person_observation_time_conflict')
        else:
            candidates.append(segment)
    # Only the best two candidates per role can affect an optimum or its runner-up.
    # All further candidates remain explicitly unassigned; no quadratic explosion
    # in videos with many simultaneously appearing audience tracks.
    options={role:sorted([s for s in candidates if s['candidate_role']==role],
                       key=lambda s:(-s['similarities'][role],s['segment_id'])) for role in ('A','B')}
    solutions=[]
    for a in [None]+options['A'][:2]:
        for b in [None]+options['B'][:2]:
            if a is not None and a is b:
                continue
            score=sum(s['similarities'][role] for role,s in [('A',a),('B',b)] if s is not None)
            solutions.append((score,{'A':a,'B':b}))
    best=max(solutions,key=lambda x:x[0])[1]
    for role,segment in best.items():
        if segment is None:
            continue
        rivals=[s for s in options[role] if s is not segment and set(s['frames']).intersection(segment['frames'])]
        if any(segment['similarities'][role]-s['similarities'][role]<cfg['competition_margin'] for s in rivals):
            continue
        segment.update(status='assigned',reason='appearance_and_exclusivity_gates_passed',person=role)
        occupied[role].update(segment['frames'])
    for segment in candidates:
        if segment['status']=='pending':
            segment.update(status='needs_review',reason='concurrent_candidate_competition')


def associate(segments, items, vectors, cfg):
    pair=anchor_pair(segments,items,vectors,cfg)
    if pair is None:
        for segment in segments:
            if segment['status']=='pending':
                segment.update(status='needs_review',reason='no_separable_anchor_pair')
        return None
    prototypes={role:unit(np.mean([vectors[k] for k in s['sample_keys']],axis=0))
                for role,s in zip(('A','B'),pair)}
    occupied={'A':set(),'B':set()}
    anchors={role:segment['segment_id'] for role,segment in zip(('A','B'),pair)}
    for segment in segments:
        if segment['status']!='pending':
            continue
        prototype=unit(np.mean([vectors[k] for k in segment['sample_keys']],axis=0))
        similarities={role:float(prototype@p) for role,p in prototypes.items()}
        role=max(similarities,key=similarities.get);other='B' if role=='A' else 'A'
        margin=similarities[role]-similarities[other]
        segment.update(similarities=similarities,margin=margin,candidate_role=role)
        if similarities[role]<cfg['T_sim']:
            segment.update(status='rejected',reason='appearance_below_absolute_threshold')
        elif margin<cfg['T_margin']:
            segment.update(status='needs_review',reason='appearance_margin_ambiguous')
    for role,segment in zip(('A','B'),pair):
        require(segment['status']=='pending', 'Anchor does not pass its own appearance gates')
        segment.update(status='assigned',reason='clear_pair_anchor',person=role)
        occupied[role].update(segment['frames'])
    groups=collections.defaultdict(list)
    for segment in segments:
        if segment['status']=='pending':
            groups[segment['start_frame']].append(segment)
    for _,batch in sorted(groups.items()):
        choose_batch(batch,occupied,cfg)
    return anchors


def build_outputs(rows, items, segments):
    lookup={s['segment_id']:s for s in segments}
    masks={role:[False]*len(rows) for role in ('A','B')}
    provenance=[dict(frame=i,A=None,B=None) for i in range(len(rows))]
    history=[[] for _ in rows];assigned=set()
    for item in items:
        segment=lookup[item['segment_id']];role=segment.get('person')
        if role is None:
            continue
        f=item['frame']
        require(not masks[role][f], f'Same-person frame conflict: {role}, {f}')
        require(item['key'] not in assigned and not item['duplicate'], 'Duplicate observation assigned')
        masks[role][f]=True;assigned.add(item['key'])
        provenance[f][role]=dict(source_track_id=item['source_track_id'],segment_id=segment['segment_id'],
            source_observation_index=item['source_observation_index'],xyxy=item['xyxy'])
        history[f].append(dict(person=role,source_track_id=item['source_track_id'],xyxy=item['xyxy']))
    return masks,provenance,history


def render(case,video,rows,items,segments,out):
    import cv2
    review=out/'review';review.mkdir()
    cap=cv2.VideoCapture(str(video));w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5)
    lookup={s['segment_id']:s for s in segments};byframe=collections.defaultdict(list)
    for item in items:
        byframe[item['frame']].append(item)
    windows=WINDOWS[case];writers=[];tiles=[];wanted=set(SAMPLES[case])
    for lo,hi in windows:
        require(0<=lo<=hi<len(rows), f'Review window outside clip: {case}')
        writer=cv2.VideoWriter(str(review/f'AB_f{lo:03d}-{hi:03d}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        require(writer.isOpened(), 'Cannot create review video')
        writers.append((lo,hi,writer))
    counts=[0]*len(writers)
    for f in range(len(rows)):
        ok,img=cap.read();require(ok,'Video decode failed while rendering')
        if f not in wanted and not any(lo<=f<=hi for lo,hi in windows):
            continue
        cv2.putText(img,f'f{f} A orange | B blue | R gray',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
        for item in byframe[f]:
            s=lookup[item['segment_id']];role=s.get('person')
            color={'A':(0,150,255),'B':(255,160,0)}.get(role,(180,180,180))
            x1,y1,x2,y2=np.round(item['xyxy']).astype(int)
            cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
            label=f"{role or 'R'} {s['segment_id']}"
            cv2.putText(img,label,(max(0,x1),max(38,y1)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,2)
        for index,(lo,hi,writer) in enumerate(writers):
            if lo<=f<=hi:
                writer.write(img);counts[index]+=1
        if f in wanted:
            # pathlib byte writer handles non-ASCII Windows paths too.
            okay,encoded=cv2.imencode('.jpg',img)
            require(okay,'JPG encoding failed');(review/f'f{f:03d}.jpg').write_bytes(encoded.tobytes())
            tiles.append((f,cv2.resize(img,(480,round(h*480/w)))))
    cap.release()
    for index,(lo,hi,writer) in enumerate(writers):
        writer.release();require(counts[index]==hi-lo+1,'Review video frame count differs')
    # Split sheets to keep each image readable and avoid enormous contact sheets.
    for sheet_number,offset in enumerate(range(0,len(tiles),9)):
        block=tiles[offset:offset+9];th=block[0][1].shape[0]
        sheet=np.zeros((math.ceil(len(block)/3)*th,1440,3),np.uint8)
        for index,(_,tile) in enumerate(block):
            sheet[(index//3)*th:(index//3+1)*th,(index%3)*480:(index%3+1)*480]=tile
        okay,encoded=cv2.imencode('.jpg',sheet)
        require(okay,'JPG encoding failed');(review/f'review_{sheet_number:02d}.jpg').write_bytes(encoded.tobytes())


def config_check(cache_dir):
    config=read(cache_dir/'run_config.json')
    actual=config.get('actual',config.get('requested',{}))
    for key,value in DETECTOR.items():
        require(actual.get(key)==value,f'{cache_dir}: detection setting {key} differs')
    tracker=config.get('tracker_values',actual.get('tracker_values',{}))
    for key,value in TRACKER.items():
        require(tracker.get(key)==value,f'{cache_dir}: tracker setting {key} differs')
    require(config.get('ultralytics_version')=='8.2.42','Baseline Ultralytics version differs')
    return config


def process(case,cache_dir,video,out,cfg,encoder,args):
    require(not out.exists(),f'Refusing overwrite: {out}')
    source_config=config_check(cache_dir);rows=read_rows(cache_dir/'tracking_frames.jsonl')
    import cv2
    cap=cv2.VideoCapture(str(video));w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5);cap.release()
    require(w>0 and h>0 and abs(fps-30)<0.01,'Expected readable 30 FPS input video')
    items,byframe,byid=observations(rows,w,h,cfg)
    segments,events=split_tracks(items,byframe,byid,cfg)
    print('AUTO_START',case,'segments',len(segments),'eligible',sum(s['status']=='pending' for s in segments),flush=True)
    vectors,signature,proof=features(video,rows,items,segments,encoder,Path(args.out)/'feature_cache',args.weights)
    anchors=associate(segments,items,vectors,cfg)
    masks,provenance,history=build_outputs(rows,items,segments)
    out.mkdir(parents=True)
    area=collections.defaultdict(float)
    for item in items:area[item['source_track_id']]+=item['area']
    oldids=sorted(area,key=lambda tid:(-area[tid],tid))[:2]
    summary=dict(case=case,frames=len(rows),anchors=anchors,segments=len(segments),split_events=len(events),
        status_counts=dict(collections.Counter(s['status'] for s in segments)),
        reason_counts=dict(collections.Counter(s['reason'] for s in segments)),
        baseline_area_selected_ids=oldids,
        baseline_observed_frames={role:len(byid[tid]) for role,tid in zip(('A','B'),oldids)},
        baseline_coverage={role:len(byid[tid])/len(rows) for role,tid in zip(('A','B'),oldids)},
        auto_observed_frames={role:sum(mask) for role,mask in masks.items()},
        auto_coverage={role:sum(mask)/len(rows) for role,mask in masks.items()},
        visual_verdict='pending independent review',development_pass=False,
        note='A/B labels follow anchor ordering; compare actual people before interpreting coverage changes')
    save(out/'auto_link_plan.json',dict(anchors=anchors,split_events=events,segments=segments))
    save(out/'observation_masks.json',masks);save(out/'track_provenance.json',provenance)
    save(out/'linked_history.json',history);save(out/'tracking_summary.json',summary)
    assigned_keys={k for s in segments if s['status']=='assigned' for k in s['observation_keys']}
    segment_lookup={s['segment_id']:s for s in segments}
    with (out/'tracking_frames.jsonl').open('x',encoding='utf-8') as handle:
        for f,row in enumerate(rows):
            record=dict(frame=f,post_nms_detections=row['post_nms_detections'],
                decoded_bgr_sha256=row.get('decoded_bgr_sha256'),auto_output=history[f],
                unassigned=[dict(source_track_id=o['source_track_id'],xyxy=o['xyxy'],
                    segment_id=o['segment_id'],reason=segment_lookup[o['segment_id']]['reason'])
                    for o in byframe[f] if o['key'] not in assigned_keys])
            handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    save(out/'run_config.json',dict(parameters=cfg,parameters_sha256=canonical_hash(cfg),script_sha256=digest(__file__),
        source_cache=str(cache_dir/'tracking_frames.jsonl'),source_cache_sha256=digest(cache_dir/'tracking_frames.jsonl'),
        source_config=source_config,source_video=str(video),video_sha256=digest(video),
        weights=str(args.weights),weights_sha256=digest(args.weights),feature_cache_signature=signature,
        reid_source_hashes=encoder.source_hashes,
        feature_verification=proof,python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
        boxmot=importlib.metadata.version('boxmot'),torch=importlib.metadata.version('torch'),
        project_commit=source_config.get('project_commit'),device=encoder.device,half=False,
        different_detection_count_frames=0,different_detection_content_frames=0,
        clean_crop_limitation='Geometry proxy; no full-body visibility or keypoint completeness classifier'))
    render(case,video,rows,items,segments,out)
    save(out/'completed.json',dict(tracking_summary_sha256=digest(out/'tracking_summary.json'),
                                 plan_sha256=digest(out/'auto_link_plan.json')))
    print('AUTO_DONE',case,json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def make_review_template(run, summaries):
    template=dict(run_directory=str(run.resolve()),parameters_sha256=canonical_hash(read(run/'draft_config.json')),
        note='Fill only after inspecting real-person correspondence. Algorithm must not read this as identity input.',
        cases={case:dict(passed=False,zero_false_links=False,required_principal_segments_recovered=False,
            regression_acceptable=False,reviewed_frames=[],reviewed_video_windows=[],
            missed_or_wrong_links=[],comments='',
            source_summary_sha256=digest(run/case/'tracking_summary.json'),
            source_plan_sha256=digest(run/case/'auto_link_plan.json')) for case in DEVELOPMENT})
    save(run/'development_review.template.json',template)


def dev(args):
    base=Path(args.base);diag=base/'diagnostics/HHI-P01-AT007'
    cfg=read(args.config) if args.config else dict(PARAMETERS)
    validate_parameters(cfg)
    sources={case:diag/'T2_conf01'/case for case in DEVELOPMENT}
    for source in sources.values():config_check(source)
    require(not (Path(args.out)/'frozen_config.json').exists(), 'Already frozen: do not retune this version')
    encoder=Encoder(args.weights,args.device)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run=Path(args.out)/'dev'/('run_'+stamp);run.mkdir(parents=True)
    save(run/'draft_config.json',cfg)
    save(run/'run_status.json',dict(status='started',real_data=True,development_only=True))
    summaries=[]
    for case,source in sources.items():
        video=Path(read(source/'run_config.json')['video'])
        require(video.is_file(),f'Baseline source video missing: {video}')
        summaries.append(process(case,source,video,run/case,cfg,encoder,args))
    save(run/'summary.json',summaries);make_review_template(run,summaries)
    print('DEV_RUN_COMPLETE',run,flush=True)
    print('NOT_FROZEN: inspect development identity correspondence before freezing.',flush=True)


def validate_parameters(cfg):
    require(set(cfg)==set(PARAMETERS),'Unexpected/missing parameter keys; parameter schema must be explicit')
    require(cfg['G_min']>=1 and cfg['K']>=cfg['min_feature_samples']>=1,'Invalid sample/gap settings')
    require(0<=cfg['feature_max_iou']<cfg['IOU_split']<=1,'Clean IoU must be below hazard IoU')
    require(0<cfg['T_margin']<1 and 0<cfg['T_sim']<=1,'Invalid appearance gates')
    require(cfg['prototype_policy']==PARAMETERS['prototype_policy'] and
            cfg['unresolved_policy']==PARAMETERS['unresolved_policy'],'Unsupported association policy')


def freeze(args):
    run=Path(args.dev_run).resolve();review=read(args.review);cfg=read(run/'draft_config.json')
    validate_parameters(cfg)
    require(Path(review['run_directory']).resolve()==run,'Review refers to another development run')
    require(review['parameters_sha256']==canonical_hash(cfg),'Review parameters differ')
    require(set(review['cases'])==set(DEVELOPMENT),'Review must cover exactly three development cases')
    runtime=None
    for case,verdict in review['cases'].items():
        require(all(verdict.get(k) is True for k in ['passed','zero_false_links',
            'required_principal_segments_recovered','regression_acceptable']),f'Development not passed: {case}')
        require(bool(verdict.get('reviewed_frames')) and bool(verdict.get('reviewed_video_windows')),
                f'Missing visual review evidence: {case}')
        require(not verdict.get('missed_or_wrong_links'),f'Unresolved identity links in {case}')
        require(verdict['source_summary_sha256']==digest(run/case/'tracking_summary.json') and
                verdict['source_plan_sha256']==digest(run/case/'auto_link_plan.json'),'Reviewed result changed')
        conf=read(run/case/'run_config.json')
        current_runtime={key:conf[key] for key in ['python','numpy','opencv','boxmot','torch','device','half',
                                                   'reid_source_hashes','project_commit']}
        if runtime is None:runtime=current_runtime
        require(runtime==current_runtime,'Development cases used different runtime configurations')
        require(conf['parameters_sha256']==canonical_hash(cfg) and conf['script_sha256']==digest(__file__),
                'Code/parameters changed after development run')
        require((run/case/'completed.json').is_file(),'Incomplete development case')
    yolo=Path(args.base)/'projects/GVHMR/inputs/checkpoints/yolo/yolov8x.pt'
    require(yolo.is_file(),'Cannot pin YOLOv8x weight at freeze')
    pinned_inputs={}
    for case in GENERALIZATION:
        cache=Path(args.out)/'tracks'/case
        if cache.exists():
            config_check(cache)
            pinned_inputs[case]=digest(cache/'tracking_frames.jsonl')
    frozen=dict(schema='p01_phase2a_v01_r03',parameters=cfg,parameters_sha256=canonical_hash(cfg),
        uniform_detection_policy=dict(detector=DETECTOR,tracker=TRACKER,yolo_sha256=digest(yolo)),
        prepared_holdout_cache_hashes=pinned_inputs,
        runtime=runtime,
        script_sha256=digest(__file__),weights_sha256=REID_SHA,development_run=str(run),
        development_review_sha256=digest(args.review),development_review=review,
        development_inputs={case:read(run/case/'run_config.json')['source_cache_sha256'] for case in DEVELOPMENT},
        frozen_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        generalization_cases=list(GENERALIZATION),
        holdout_note='Case identities/failure windows were known before freeze; frozen holdout validation, not strictly unseen blind evaluation')
    Path(args.out).mkdir(parents=True,exist_ok=True)
    save(Path(args.out)/'frozen_config.json',frozen)
    print('FROZEN',Path(args.out)/'frozen_config.json',flush=True)


def find_jobs(base):
    project=base/'projects/GVHMR';root=project/'outputs/batch_hhi_new55_pilot/clips20-40/jobs'
    paths={case:root/case for case in GENERALIZATION}
    for path in paths.values():
        require((path/'input_30fps.mp4').is_file(),f'Generalization source missing: {path}')
    return paths


def track_one(case,job,out,args):
    """Runs ONLY the original gvhmr Python. Captures pre-tracker post-NMS boxes."""
    import cv2
    import ultralytics
    from ultralytics import YOLO
    require(ultralytics.__version__=='8.2.42','Tracking must use original Ultralytics8.2.42')
    require(not out.exists(),f'Refusing overwrite: {out}')
    video=job/'input_30fps.mp4';weight=Path(args.base)/'projects/GVHMR/inputs/checkpoints/yolo/yolov8x.pt'
    require(weight.is_file(),'YOLOv8x weight missing; no auto-download allowed')
    model=YOLO(str(weight));pending=[];actual_tracker=None
    def capture(predictor):
        nonlocal actual_tracker
        require(len(predictor.results)==1,'Expected single stream')
        tracker=predictor.trackers[0]
        require(type(tracker).__name__=='BYTETracker','Tracker must be BYTETracker')
        actual_tracker={key:getattr(tracker.args,key) for key in TRACKER}
        require(actual_tracker==TRACKER,'Effective ByteTrack parameters differ')
        for key,value in DETECTOR.items():
            require(getattr(predictor.args,key)==value,f'Effective detector setting differs: {key}')
        result=predictor.results[0];image=result.orig_img
        detections=[dict(xyxy=[round(float(v),3) for v in box.xyxy[0].cpu().numpy()],
                         confidence=round(float(box.conf[0]),6),track_id=None) for box in result.boxes]
        pending.append(dict(frame=len(pending),time_s=len(pending)/30,
            post_nms_detections=detections,decoded_bgr_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
    # In 8.2.42 model.track appends the tracking callback after this capture.
    model.add_callback('on_predict_postprocess_end',capture)
    rows=[]
    for frame_number,result in enumerate(model.track(str(video),tracker='bytetrack.yaml',
            stream=True,persist=False,device=0,verbose=False,**DETECTOR)):
        require(len(pending)==frame_number+1,'Capture callback ordering differs')
        row=pending[-1];tracked=[]
        if result.boxes is not None and result.boxes.is_track:
            for box in result.boxes:
                tracked.append(dict(xyxy=[round(float(v),3) for v in box.xyxy[0].cpu().numpy()],
                    confidence=round(float(box.conf[0]),6),track_id=int(box.id[0])))
        row['tracker_output']=tracked;rows.append(row)
        if (frame_number+1)%100==0:print('TRACK_PROGRESS',case,frame_number+1,flush=True)
    cap=cv2.VideoCapture(str(video));count=0
    while True:
        ok,_=cap.read()
        if not ok:break
        count+=1
    fps=cap.get(5);cap.release()
    require(count==len(rows) and abs(fps-30)<.01,'Tracking frame count/FPS mismatch')
    project=Path(args.base)/'projects/GVHMR'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()
    out.mkdir(parents=True)
    with (out/'tracking_frames.jsonl').open('x',encoding='utf-8') as handle:
        for row in rows:handle.write(json.dumps(row,allow_nan=False)+'\n')
    save(out/'run_config.json',dict(case=case,video=str(video),weight=str(weight),weight_sha256=digest(weight),
        video_sha256=digest(video),project_commit=commit,ultralytics_version=ultralytics.__version__,
        requested=DETECTOR,tracker_values=actual_tracker,frames=len(rows),python=sys.executable,
        numpy=np.__version__,opencv=cv2.__version__,torch=importlib.metadata.version('torch'),
        detection_cache_source='YOLOv8x on original input_30fps.mp4; single generation, no old BoT-SORT reuse',
        different_detection_count_frames=0,different_detection_content_frames=0))
    save(out/'tracking_summary.json',dict(case=case,frames=len(rows)))
    print('TRACK_DONE',case,len(rows),flush=True)


def generalize(args):
    root=Path(args.out);frozen=read(root/'frozen_config.json')
    require(frozen['script_sha256']==digest(__file__),'Script changed after freeze; do not run holdout')
    cfg=frozen['parameters'];require(canonical_hash(cfg)==frozen['parameters_sha256'],'Frozen parameters changed')
    validate_parameters(cfg)
    require(not (root/'generalization_attempt.json').exists(),'Generalization already attempted: no rerun or per-case tuning')
    jobs=find_jobs(Path(args.base))
    require(all(not (root/'holdout'/case).exists() for case in GENERALIZATION),'Holdout association output already exists')
    yolo=Path(args.base)/'projects/GVHMR/inputs/checkpoints/yolo/yolov8x.pt'
    require(digest(yolo)==frozen['uniform_detection_policy']['yolo_sha256'],'YOLO weight changed after freeze')
    existing_inputs={}
    for case,job in jobs.items():
        cache=root/'tracks'/case
        if not cache.exists():continue
        conf=config_check(cache)
        require(conf.get('video_sha256')==digest(job/'input_30fps.mp4'),'Prepared input video differs')
        require(conf.get('weight_sha256')==digest(yolo),'Prepared detection weight differs')
        cached=read_rows(cache/'tracking_frames.jsonl')
        require(len(cached)==conf['frames'],'Prepared detection cache incomplete')
        cached_hash=digest(cache/'tracking_frames.jsonl')
        pinned=frozen.get('prepared_holdout_cache_hashes',{}).get(case)
        require(pinned is None or pinned==cached_hash,'Prepared cache changed after freeze')
        existing_inputs[case]=cached_hash
    encoder=Encoder(args.weights,args.device)
    import cv2
    actual_runtime=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
        boxmot=importlib.metadata.version('boxmot'),torch=importlib.metadata.version('torch'),
        device=encoder.device,half=False,reid_source_hashes=encoder.source_hashes,
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],
            cwd=Path(args.base)/'projects/GVHMR',text=True).strip())
    require(actual_runtime==frozen['runtime'],'Runtime/device/source code/project commit differs from development freeze')
    save(root/'generalization_attempt.json',dict(status='attempt_started',frozen_config_sha256=digest(root/'frozen_config.json'),
        cases=list(GENERALIZATION),reused_uniform_input_caches=existing_inputs,
        note='On failure retain this lock and evidence; no silent rerun'))
    gv=Path(args.base)/'envs/gvhmr/bin/python'
    require(gv.is_file(),'Original gvhmr Python missing')
    summaries=[]
    for case,job in jobs.items():
        command=[str(gv),str(Path(__file__).resolve()),'_track','--base',args.base,'--out',args.out,
                 '--case',case,'--job',str(job)]
        if case not in existing_inputs:
            subprocess.run(command,check=True,cwd=Path(args.base)/'projects/GVHMR')
        summaries.append(process(case,root/'tracks'/case,job/'input_30fps.mp4',
                                 root/'holdout'/case,cfg,encoder,args))
    save(root/'holdout_summary.json',summaries)
    print('GENERALIZATION_COMPLETE: visual audit pending; no 3D reconstruction executed.',flush=True)


class InvariantTests(unittest.TestCase):
    def make_rows(self, frames):
        return [dict(frame=i,tracker_output=[dict(track_id=tid,xyxy=box,confidence=.9) for tid,box in frame])
                for i,frame in enumerate(frames)]

    def test_iou(self):
        self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1)
        self.assertEqual(iou([0,0,10,10],[20,20,30,30]),0)

    def test_gap_counts_missing_frames_not_frame_distance(self):
        rows=self.make_rows([[(1,[0,0,20,80])]]+[[]]*5+[[(1,[0,0,20,80])]])
        items,bf,bi=observations(rows,100,100,PARAMETERS)
        seg,events=split_tracks(items,bf,bi,PARAMETERS)
        self.assertEqual(len(seg),2);self.assertIn('missing_gap',events[0]['reasons'])

    def test_overlap_event_splits_continuous_raw_id(self):
        frames=[]
        for i in range(12):
            frames.append([(1,[0,0,25,90]),(2,[2 if 4<=i<=7 else 60,0,27 if 4<=i<=7 else 85,90])])
        items,bf,bi=observations(self.make_rows(frames),100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        self.assertEqual(len([s for s in segments if s['source_track_id']==1]),3)

    def test_background_scale_rejected(self):
        frames=[[(3,[10,10,20,20])]]*10
        items,bf,bi=observations(self.make_rows(frames),100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        self.assertEqual(segments[0]['reason'],'small_background_scale')

    def candidate(self,name,role,score,frames):
        return dict(segment_id=name,status='pending',candidate_role=role,frames=frames,
                    similarities={role:score,'B' if role=='A' else 'A':.1})

    def test_other_person_time_overlap_is_valid(self):
        a=self.candidate('1:0','A',.9,[0,1]);b=self.candidate('2:0','B',.9,[0,1])
        choose_batch([a,b],{'A':set(),'B':set()},PARAMETERS)
        self.assertEqual(a.get('person'),'A');self.assertEqual(b.get('person'),'B')

    def test_same_person_time_overlap_rejected(self):
        candidate=self.candidate('1:0','A',.9,[0,1])
        choose_batch([candidate],{'A':{1},'B':set()},PARAMETERS)
        self.assertEqual(candidate['reason'],'same_person_observation_time_conflict')

    def test_close_competitors_both_unassigned(self):
        a=self.candidate('1:0','A',.9,[0,1]);b=self.candidate('2:0','A',.88,[0,1])
        choose_batch([a,b],{'A':set(),'B':set()},PARAMETERS)
        self.assertNotIn('person',a);self.assertNotIn('person',b)

    def test_no_features_never_inherits_same_id(self):
        items,bf,bi=observations(self.make_rows([[(1,[0,0,30,90])]]*6),100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        result=associate(segments,items,{k:np.array([1.,0.]) for s in segments for k in s['sample_keys']},PARAMETERS)
        self.assertIsNone(result)
        self.assertTrue(all('person' not in s for s in segments))

    def test_finite_normalized_features(self):
        self.assertAlmostEqual(float(np.linalg.norm(unit([3,4]))),1)
        with self.assertRaises(RuntimeError):unit([0,0])

    def test_transient_pair_count_loss_preserves_surviving_segment(self):
        frames=[]
        for f in range(18):
            frame=[(1,[0,0,25,90])]
            if not 6<=f<=9:frame.append((2,[60,0,85,90]))
            frames.append(frame)
        rows=self.make_rows(frames);items,bf,bi=observations(rows,100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        self.assertEqual(len([s for s in segments if s['source_track_id']==1]),1)

    def test_long_collapse_splits_but_allows_clean_survivor_features(self):
        frames=[]
        for f in range(30):
            frame=[(1,[0,0,25,90])]
            if not 10<=f<=19:frame.append((2,[60,0,85,90]))
            frames.append(frame)
        rows=self.make_rows(frames);items,bf,bi=observations(rows,100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        middle=next(s for s in segments if s['source_track_id']==1 and s['start_frame']==10)
        self.assertEqual(middle['end_frame'],19)
        self.assertEqual(middle['status'],'pending')
        self.assertGreaterEqual(len(middle['sample_keys']),2)

    def test_end_to_end_same_raw_ids_swap_after_overlap(self):
        frames=[]
        for f in range(18):
            frames.append([(1,[0,0,25,90]),(2,[2 if 6<=f<=9 else 60,0,27 if 6<=f<=9 else 85,90])])
        rows=self.make_rows(frames)
        items,bf,bi=observations(rows,100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        vectors={}
        for segment in segments:
            # Synthetic ground truth: people switch source IDs after the overlap.
            actor=segment['source_track_id']-1
            if segment['start_frame']>=10:actor=1-actor
            for key in segment['sample_keys']:
                vectors[key]=np.eye(2)[actor]
        anchors=associate(segments,items,vectors,PARAMETERS)
        self.assertIsNotNone(anchors)
        masks,provenance,_=build_outputs(rows,items,segments)
        self.assertEqual(provenance[0]['A']['source_track_id'],1)
        self.assertEqual(provenance[17]['A']['source_track_id'],2)
        self.assertEqual(provenance[17]['B']['source_track_id'],1)
        self.assertTrue(all(not masks['A'][f] and not masks['B'][f] for f in range(6,10)))

    def test_end_to_end_new_id_reconnect_and_background_exclusion(self):
        frames=[]
        for f in range(18):
            frames.append([(1,[0,0,25,90]),(2 if f<8 else 4,[60,0,85,90]),(3,[40,40,45,45])])
        rows=self.make_rows(frames);items,bf,bi=observations(rows,100,100,PARAMETERS)
        segments,_=split_tracks(items,bf,bi,PARAMETERS)
        vectors={key:np.array([1.,0.]) if segment['source_track_id']==1 else np.array([0.,1.])
                 for segment in segments for key in segment['sample_keys']}
        associate(segments,items,vectors,PARAMETERS)
        masks,provenance,_=build_outputs(rows,items,segments)
        self.assertEqual(sum(masks['A']),18);self.assertEqual(sum(masks['B']),18)
        self.assertEqual(provenance[17]['B']['source_track_id'],4)
        self.assertTrue(all(s['status']=='rejected' for s in segments if s['source_track_id']==3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['selftest','dev','freeze','generalize','_track'])
    parser.add_argument('--base',default=str(Path.home()/'chenhao_hhi'))
    parser.add_argument('--out');parser.add_argument('--weights');parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--config');parser.add_argument('--dev-run');parser.add_argument('--review')
    parser.add_argument('--case');parser.add_argument('--job')
    args=parser.parse_args()
    args.out=args.out or str(Path(args.base)/'work/AB_auto_v01')
    args.weights=args.weights or str(Path(args.base)/'diagnostics/HHI-P01-AT007/weights/osnet_x0_25_msmt17.pt')
    if args.command=='selftest':
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(InvariantTests)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.command=='dev':dev(args)
    elif args.command=='freeze':
        require(bool(args.dev_run and args.review),'freeze needs --dev-run and --review');freeze(args)
    elif args.command=='generalize':generalize(args)
    elif args.command=='_track':
        require(args.case in GENERALIZATION and bool(args.job),'Internal tracking arguments invalid')
        track_one(args.case,Path(args.job),Path(args.out)/'tracks'/args.case,args)


if __name__=='__main__':
    main()
