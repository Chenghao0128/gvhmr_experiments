"""Render the existing A/B COCO17 observations as a standard H.264 review video."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
COLORS = {"A":(40,140,255),"B":(255,170,30)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",required=True)
    parser.add_argument("--project",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--threshold",type=float,default=.2)
    args = parser.parse_args()
    video,project_path,output = map(Path,(args.video,args.project,args.output))
    if output.resolve() in (video.resolve(),project_path.resolve()):
        raise ValueError("Output must not overwrite input")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    data = json.loads(project_path.read_text(encoding="utf-8-sig"))
    if data.get("schema")!="hhi.keypoints.coco17.v1":
        raise ValueError("Unsupported keypoint project schema")
    meta = data["video"]
    if sha256(video)!=meta["sha256"]:
        raise ValueError("Video and keypoint project are different versions")
    points = copy.deepcopy(data["originals"])
    for person,frames in data.get("edits",{}).items():
        for frame,joints in frames.items():
            for joint,row in joints.items():
                points[person][int(frame)][int(joint)] = row["point"]
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    n,w,h = int(capture.get(7)),int(capture.get(3)),int(capture.get(4))
    fps = capture.get(5)
    if (n,w,h)!=(meta["frame_count"],meta["width"],meta["height"]) or abs(fps-meta["fps"])>.0001:
        raise ValueError("Video metadata mismatch")
    for person in ("A","B"):
        if len(points[person])!=n:
            raise ValueError("Keypoint frame count mismatch")
        for frame in points[person]:
            if len(frame)!=17 or any(len(p)!=3 or not all(math.isfinite(float(v)) for v in p) for p in frame):
                raise ValueError("Expected finite COCO17 [x,y,score] observations")

    scale = min(2.,800/h)
    pw,ph = max(2,round(w*scale)//2*2),max(2,round(h*scale)//2*2)
    sx,sy = pw/w,ph/h
    header = 48
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_name(output.stem+".rendering.mp4")
    log = output.with_suffix(".ffmpeg.log")
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error",
               "-f","rawvideo","-pix_fmt","bgr24","-s",f"{pw*3}x{ph+header}",
               "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264",
               "-preset","fast","-crf","20","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(temporary)]

    def draw(image,person,index):
        frame = points[person][index]
        color = COLORS[person]
        screen = [(round(p[0]*sx),round(p[1]*sy)) for p in frame]
        for a,b in EDGES:
            if frame[a][2]>args.threshold and frame[b][2]>args.threshold:
                cv2.line(image,screen[a],screen[b],color,2,cv2.LINE_AA)
        for joint,(p,xy) in enumerate(zip(frame,screen)):
            if p[2]<=args.threshold:
                continue
            cv2.circle(image,xy,4,color,-1,cv2.LINE_AA)
            label=f"{person}{joint}"
            cv2.putText(image,label,(xy[0]+5,xy[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(image,label,(xy[0]+5,xy[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)

    written = 0
    success = False
    try:
        with log.open("wb") as errors:
            process = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=errors)
            try:
                for index in range(n):
                    ok,image = capture.read()
                    if not ok:
                        raise RuntimeError(f"Failed decoding frame {index}")
                    base = cv2.resize(image,(pw,ph))
                    panels = []
                    for title,people in [("A / orange",("A",)),("B / blue",("B",)),("A + B",("A","B"))]:
                        canvas = np.zeros((ph+header,pw,3),dtype=np.uint8)
                        canvas[header:] = base
                        for person in people:
                            draw(canvas[header:],person,index)
                        cv2.putText(canvas,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                        cv2.putText(canvas,f"frame {index} | {index/fps:.2f}s",(8,38),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
                        panels.append(canvas)
                    process.stdin.write(np.hstack(panels).tobytes())
                    written+=1
            finally:
                process.stdin.close()
                code=process.wait()
            if code:
                raise RuntimeError(f"H.264 encoder failed; see {log}")
        temporary.replace(output)
        success = True
    finally:
        capture.release()
        if not success and temporary.exists():
            temporary.unlink()
    print(f"Saved: {output.resolve()}")
    print(f"Frames: {written}; FPS: {fps}; codec: H.264")
    print("COCO17 wrists: 9=left wrist, 10=right wrist; elbows: 7=left, 8=right")


if __name__=="__main__":
    main()
