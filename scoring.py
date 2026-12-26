"""Measure photos and pick the best shots of a series. What matters most is how the people look.

Series and moment grouping, face measurements and sharpness are based on BurstBuster (MIT, see LICENSE-burstbuster).
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

# --- what a good photo is; each group of weights adds up to 1 ---
FACE = {"eyes": 0.50, "smile": 0.35, "gaze": 0.15}                 # one face
PEOPLE = {"average": 0.70, "worst": 0.30}                          # everyone in the photo
PHOTO = {"people": 0.75, "sharp": 0.15, "light": 0.10}             # photo with people
SCENERY = {"sharp": 0.70, "light": 0.30}                           # photo without people
EYES_OPEN, EYES_CLOSED = 0.35, 0.65  # blink value: up to the first is fully open, from the second fully closed
FULL_SMILE = 0.60       # smile value that gets full points
GAZE_OK, GAZE_AWAY = 15, 45  # degrees turned to the side: up to the first full points, from the second none
UNREADABLE = 0.35       # points for a face that is there but turned away or too small to read
SHARP_ENOUGH = 0.50     # a face this sharp compared with the sharpest one gets full points
UNUSABLE = 0.20         # below this it is a blurred photo and loses half of its points
LIGHT_ENOUGH = 0.80     # same for brightness
MAIN_FACE = 0.40        # smaller faces, compared with the biggest one, are bystanders
TIE = 0.02              # totals this close are equal and the sharper photo wins
OTHER_MOMENT = 0.25     # a different moment is kept unless it is this much worse than the best shot

SAME_SERIES = 2.0       # seconds: always the same series
SERIES_GAP = 30.0       # seconds: same series only if the photos also look alike
SERIES_SIMILARITY = 0.85
MOMENT_DISTANCE = 0.10  # photos that differ more are different moments

_models = {}


def init_models(paths):
    import mediapipe as mp
    import onnxruntime as ort
    from mediapipe.tasks.python import BaseOptions, vision
    _models["mp"] = mp
    _models["face"] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=paths["face_landmarker.task"]), num_faces=3,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, min_face_detection_confidence=0.3))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    _models["dino"] = ort.InferenceSession(paths["dinov2_small.onnx"], options, providers=["CPUExecutionProvider"])


def embed(rgb, long=322):
    """What the photo looks like (DINOv2), to compare photos with each other."""
    h, w = rgb.shape[:2]
    k = long / max(h, w)
    size = max(14, round(w * k / 14) * 14), max(14, round(h * k / 14) * 14)
    a = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    a = (a - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    v = np.asarray(_models["dino"].run(None, {"pixel_values": a.transpose(2, 0, 1)[None]})[0])[0, 0]
    return v / np.linalg.norm(v)


def sharpness(gray, box):
    """Variance of the Laplacian at a fixed size and divided by brightness, so distance and exposure do not matter."""
    x0, y0, x1, y1 = (max(int(v), 0) for v in box)
    crop = gray[y0:y1, x0:x1]
    if crop.size < 64:
        return 0.0
    k = 384 / max(crop.shape)
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var() / max(crop.mean() / 255, 0.05))


def read_face(img, box):
    """Expression of the face in the box, or None when it cannot be read."""
    x0, y0, x1, y1 = box
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    left, top = int(max(cx - half, 0)), int(max(cy - half, 0))
    crop = img[top:int(cy + half), left:int(cx + half)]
    if min(crop.shape[:2]) < 16:
        return None
    k = 512 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    mp = _models["mp"]
    found = _models["face"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
    best, best_distance = None, half / 2  # further away it is somebody else's face
    for points, shapes, matrix in zip(found.face_landmarks, found.face_blendshapes,
                                      found.facial_transformation_matrixes):
        xs, ys = [p.x for p in points], [p.y for p in points]
        distance = math.hypot((min(xs) + max(xs)) / 2 * crop.shape[1] / k + left - cx,
                              (min(ys) + max(ys)) / 2 * crop.shape[0] / k + top - cy)
        if distance < best_distance:
            v, r = {s.category_name: s.score for s in shapes}, np.asarray(matrix)
            best_distance, best = distance, {
                "blink": max(v["eyeBlinkLeft"], v["eyeBlinkRight"]),
                "smile": (v["mouthSmileLeft"] + v["mouthSmileRight"]) / 2,
                "yaw": math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))}
    return best


def measure(source, boxes):
    """`boxes`: faces as fractions of the photo's width and height, (x0, y0, x1, y1)."""
    img = np.asarray(ImageOps.exif_transpose(Image.open(source)).convert("RGB"))
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    biggest = max((b[2] - b[0] for b in boxes), default=0)
    faces = []
    for b in boxes:
        if b[2] - b[0] >= MAIN_FACE * biggest:
            box = b[0] * w, b[1] * h, b[2] * w, b[3] * h
            faces.append({"size": b[2] - b[0], "sharp": sharpness(gray, box), "read": read_face(img, box)})
    return {"faces": faces, "sharp": sharpness(gray, (w * .2, h * .2, w * .8, h * .8)),
            "light": float(gray.mean() / 255), "emb": embed(img)}


def series(shots, feats):
    """Split time-ordered shots of one camera into series that also look alike."""
    out = []
    for s in shots:
        if out:
            p = out[-1][-1]
            gap = s.time - p.time
            if gap <= SAME_SERIES or (gap <= SERIES_GAP and feats[s.id]["emb"] @ feats[p.id]["emb"] >= SERIES_SIMILARITY):
                out[-1].append(s)
                continue
        out.append([s])
    return out


def moments(shots, feats):
    """Split a series into groups of nearly the same picture (average linkage)."""
    groups = [[s] for s in shots]
    e = {s.id: feats[s.id]["emb"] for s in shots}
    while len(groups) > 1:
        distance, i, j = min((np.mean([1 - e[a.id] @ e[b.id] for a in g for b in groups[j]]), i, j)
                             for i, g in enumerate(groups) for j in range(i + 1, len(groups)))
        if distance > MOMENT_DISTANCE:
            break
        groups[i] += groups.pop(j)
    return groups


def _ramp(value, zero, full):
    return min(1.0, max(0.0, (value - zero) / (full - zero)))


def face_points(read):
    if read is None:
        return {"face": UNREADABLE}
    p = {"eyes": _ramp(read["blink"], EYES_CLOSED, EYES_OPEN), "smile": _ramp(read["smile"], 0, FULL_SMILE),
         "gaze": _ramp(abs(read["yaw"]), GAZE_AWAY, GAZE_OK)}
    return {**p, "face": sum(FACE[k] * p[k] for k in FACE)}


def score(shots, feats):
    """{id: points} for shots compared with each other. "total" is 0 to 1."""
    biggest = max((f["size"] for s in shots for f in feats[s.id]["faces"]), default=0)
    faces = {s.id: [f for f in feats[s.id]["faces"] if f["size"] >= MAIN_FACE * biggest] for s in shots}
    counts = sorted(len(f) for f in faces.values())
    expected = counts[len(counts) // 2]  # people in a typical shot of the group; a missing one counts as unreadable
    people = expected > 0
    sharp = {s.id: float(np.mean([f["sharp"] for f in faces[s.id]])) if faces[s.id] else 0.0 for s in shots} \
        if people else {s.id: feats[s.id]["sharp"] for s in shots}
    top_sharp, top_light = max(sharp.values()) or 1, max(feats[s.id]["light"] for s in shots) or 1
    out = {}
    for s in shots:
        relative = sharp[s.id] / top_sharp
        p = {"light": min(1.0, feats[s.id]["light"] / top_light / LIGHT_ENOUGH)}
        if people:
            each = [face_points(f["read"]) for f in faces[s.id]]
            each += [{"face": UNREADABLE}] * (expected - len(each))
            values = [f["face"] for f in each]
            p |= {"people": PEOPLE["average"] * float(np.mean(values)) + PEOPLE["worst"] * min(values),
                  "sharp": min(1.0, relative / SHARP_ENOUGH), "count": len(each),
                  "closed": sum(f.get("eyes", 1) == 0 for f in each), "unreadable": sum("eyes" not in f for f in each),
                  "smile": float(np.mean([f.get("smile", 0) for f in each]))}
        else:
            p["sharp"] = relative
        weights = PHOTO if people else SCENERY
        p["total"] = sum(weights[k] * p[k] for k in weights) * (0.5 if relative < UNUSABLE else 1)
        p["relative"] = relative
        out[s.id] = p
    return out


def describe(p):
    if "people" not in p:
        return f"{p['total']:.2f}: sharp {p['sharp']:.0%}, light {p['light']:.0%}"
    text = f"{p['total']:.2f}: people {p['people']:.0%}, smile {p['smile']:.0%}, sharp {p['relative']:.0%}"
    if p["closed"]:
        text += f", eyes closed {p['closed']} of {p['count']}"
    if p["unreadable"]:
        text += f", face not readable {p['unreadable']} of {p['count']}"
    return text


def pick(shots, feats, one=False):
    """{id: {"keep", "moment", "reason"}} for one series: the best shot of every moment that is good enough."""
    whole = score(shots, feats)
    groups = [shots] if one else moments(shots, feats)
    out, best = {}, []
    for number, g in enumerate(groups):
        points = score(g, feats)
        best.append(max(g, key=lambda s: (round(points[s.id]["total"] / TIE), points[s.id]["relative"])))
        out |= {s.id: {"keep": False, "moment": number, "reason": describe(points[s.id])} for s in g}
    top = max(whole[s.id]["total"] for s in best)
    for s in best:
        out[s.id]["keep"] = whole[s.id]["total"] >= top - OTHER_MOMENT
    return out
