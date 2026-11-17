"""Side-video estimate in the image plane; coordinates refer to an 800x450 frame."""
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("video", type=Path)
args = parser.parse_args()
out = Path(__file__).resolve().parent
cap = cv2.VideoCapture(str(args.video))
fps = cap.get(cv2.CAP_PROP_FPS)
# Endpoints manually selected along the long edges, away from the hinge caps.
# Track those directions with Euclidean patch registration, including camera roll.
parts = {
    "base": ((328,302), (469,302), (308,264,183,51)),
    "arm": ((326,263), (389,122), (319,121,76,145)),
    "tray": ((390,66), (470,173), (391,65,82,109)),
}
def frame(index):
    cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,img = cap.read()
    if not ok:
        raise RuntimeError(f"Missing frame {index}")
    return cv2.resize(img,(800,450))
first = round(14.6*fps)
initial = frame(first)
def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
rows = []
for k in range(round(fps)+1):
    img = frame(first+k)
    angles = {}
    scores = {}
    overlay = img.copy()
    for part,(p0,p1,(x,y,w,h)) in parts.items():
        crop = np.s_[y:y+h,x:x+w]
        start,end = (np.array(p,dtype=float)-[x,y] for p in (p0,p1))
        mask = np.zeros((h,w),np.uint8)
        cv2.line(mask,tuple(start.astype(int)),tuple(end.astype(int)),255,17)
        score,warp = cv2.findTransformECC(gray(initial)[crop],gray(img)[crop],
                        np.eye(2,3,dtype=np.float32),cv2.MOTION_EUCLIDEAN,
                        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,120,1e-7),mask)
        a,b = (warp[:,:2]@p + warp[:,2] + [x,y] for p in (start,end))
        cv2.line(overlay,tuple(a.round().astype(int)),tuple(b.round().astype(int)),(20,170,255),2)
        angles[part]=math.degrees(math.atan2(a[1]-b[1],b[0]-a[0]))
        scores[part]=float(score)
    rows.append({"video_s":(first+k)/fps,"lower_deg":angles["arm"]-angles["base"],
                 "upper_deg":180+angles["tray"]-angles["arm"],"patch_correlation":scores})
    if k in (0,round(fps)):
        cv2.imwrite(str(out/("real_start.jpg" if k==0 else "real_end.jpg")),overlay)
(out/"real_release.json").write_text(json.dumps({"video":args.video.name,"method":"2D side projection; manual initial lines and ECC patch rotation; first clearly unobstructed window, not exact release instant","samples":rows},indent=2))
print(rows[0],rows[-1])
