"""Find photo series in Immich, pick the best shots and offer the rest in Immich's own duplicates dialog.

Writes only the duplicate group and a verdict per photo (asset metadata "best-shot"). Never deletes anything.
"""
import argparse
import io
import json
import os
import resource
import signal
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pillow_heif

import models
import scoring

KEY = "best-shot"
SETTLE = timedelta(days=1)  # newer uploads wait: the rest of the series or Immich's own detection may still be on the way


class ImmichError(Exception):
    pass


def api(method, path, body=None):
    request = urllib.request.Request(
        os.environ["IMMICH_URL"].rstrip("/") + "/api" + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"x-api-key": os.environ["IMMICH_API_KEY"], "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
            return json.loads(data) if "json" in response.headers.get("Content-Type", "") else data
    except urllib.error.HTTPError as e:
        raise ImmichError(f"{method} {path} -> {e.code} {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        raise ImmichError(f"Immich is not reachable: {e.reason}")


def to_shot(asset):
    exif = asset.get("exifInfo") or {}
    return SimpleNamespace(
        id=asset["id"], name=asset["originalFileName"], favorite=asset["isFavorite"],
        camera=f"{exif.get('make')} {exif.get('model')}" if exif.get("model") else None,
        time=datetime.fromisoformat(asset["localDateTime"]).timestamp(),
        created=datetime.fromisoformat(asset["createdAt"]))


def load_shots():
    me, cursor, shots = api("GET", "/users/me")["id"], None, []
    while True:
        page = api("POST", "/search/metadata", {
            "filter": {"type": {"eq": "IMAGE"}, "visibility": {"eq": "timeline"}, "trashedAt": {"eq": None}},
            "withExif": True, "withStacked": False, "size": 1000, **({"cursor": cursor} if cursor else {})})["assets"]
        shots += [to_shot(a) for a in page["items"] if a["ownerId"] == me]
        cursor = page.get("nextCursor")
        if not cursor:
            return shots


def candidates(shots, now):
    """Runs of photos from one camera with short gaps. Runs with a fresh upload are left for the next time."""
    runs, last = [], None
    # exactly midnight means a date without a time of day
    for s in sorted((s for s in shots if s.camera and s.time % 86400), key=lambda s: (s.camera, s.time, s.id)):
        if last and s.camera == last.camera and s.time - last.time <= scoring.SERIES_GAP:
            runs[-1].append(s)
        else:
            runs.append([s])
        last = s
    return [r for r in runs if len(r) > 1 and all(now - s.created >= SETTLE for s in r)]


def judged(shot):
    return any(m["key"] == KEY for m in api("GET", f"/assets/{shot.id}/metadata"))


def judge(run, feats, one=False):
    """[(photos, {id: verdict})]; photos is None when there is nothing to offer in the dialog."""
    out = []
    for shots in scoring.series([s for s in run if s.id in feats], feats):
        series, picked = str(uuid.uuid4()), scoring.pick(shots, feats, one)
        verdicts = {s.id: {"series": series, "keep": s.favorite or picked[s.id]["keep"],
                           "reason": picked[s.id]["reason"]} for s in shots}
        out.append((None if all(v["keep"] for v in verdicts.values()) else shots, verdicts))
    return out


def save(burst, verdicts):
    # the group goes first: if the second call fails, the series has no verdicts and is judged again next time
    if burst:
        api("PUT", "/assets", {"ids": [s.id for s in burst], "duplicateId": str(uuid.uuid4())})
    api("PUT", "/assets/metadata", {"items": [{"assetId": i, "key": KEY, "value": v} for i, v in verdicts.items()]})


def init_worker(paths):
    pillow_heif.register_heif_opener()
    scoring.init_models(paths)


def measure(asset_id):
    boxes = [(f["boundingBoxX1"] / f["imageWidth"], f["boundingBoxY1"] / f["imageHeight"],
              f["boundingBoxX2"] / f["imageWidth"], f["boundingBoxY2"] / f["imageHeight"])
             for f in api("GET", f"/faces?id={asset_id}") if f["imageWidth"] and f["imageHeight"]]
    # the original, not the preview: small faces are hard to read in the preview
    data = api("GET", f"/assets/{asset_id}/original")
    try:
        return scoring.measure(io.BytesIO(data), boxes), None
    except Exception as e:  # one unreadable photo must not stop the rest
        return None, f"{type(e).__name__}: {e}"


def run_once(args):
    shots = load_shots()
    runs = [r for r in candidates(shots, datetime.now(timezone.utc)) if args.redo or not all(map(judged, r))]
    runs = runs[:args.limit]
    print(f"{len(shots)} photos, {len(runs)} possible series to judge ({sum(map(len, runs))} photos)", flush=True)
    if not runs:
        return

    count = Counter()
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(models.ensure_models(),)) as pool:
        measured = pool.map(measure, [s.id for r in runs for s in r])
        for run in runs:
            feats = {}
            for s in run:
                f, error = next(measured)
                if f:
                    feats[s.id] = f
                else:
                    count["unreadable"] += 1
                    print(f"! {s.name}: {error}", file=sys.stderr)
            for photos, verdicts in judge(run, feats, args.one):
                if photos:
                    count["series"] += 1
                    print(f"\n{datetime.fromtimestamp(photos[0].time, timezone.utc):%Y-%m-%d %H:%M:%S}")
                    for s in photos:
                        v = verdicts[s.id]
                        count["keep" if v["keep"] else "offer"] += 1
                        print(f"  {'keep  ' if v['keep'] else 'delete'} {s.name}  {v['reason']}")
                if args.apply:
                    save(photos, verdicts)
            sys.stdout.flush()
    print(f"\n{count['series']} series: keep {count['keep']}, offer to delete {count['offer']}"
          + (f", {count['unreadable']} unreadable" if count["unreadable"] else "")
          + ("" if args.apply else " (dry run, nothing written)"), flush=True)


def selftest():
    """Everything that depends on the processor: both models on one bundled photo."""
    init_worker(models.ensure_models())
    photo = Path(__file__).with_name("selftest.png")
    scoring.measure(photo, [(0.34, 0.14, 0.53, 0.39)])
    start = time.time()
    face = scoring.measure(photo, [(0.34, 0.14, 0.53, 0.39)])["faces"][0]["read"]
    assert face and face["smile"] > 0.5 and face["blink"] < scoring.EYES_OPEN, face
    print(f"OK: {time.time() - start:.1f} s per photo, "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB of memory per worker", flush=True)
    scoring._models["face"].close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true", help="write the result to Immich (default: only print it)")
    p.add_argument("--every", type=float, metavar="DAYS", help="keep running and look for new series every DAYS days")
    p.add_argument("--one", action="store_true", help="suggest a single photo per series, not one per moment")
    p.add_argument("--redo", action="store_true", help="judge everything again, including series you already resolved")
    p.add_argument("--limit", type=int, help="process at most this many series")
    p.add_argument("--workers", type=int, default=max(1, min((os.cpu_count() or 2) // 2, 6)))
    p.add_argument("--selftest", action="store_true", help="check that the models run on this machine, without Immich")
    args = p.parse_args()
    if args.selftest:
        return selftest()
    if missing := [v for v in ("IMMICH_URL", "IMMICH_API_KEY") if not os.environ.get(v)]:
        p.error(f"set {' and '.join(missing)}")
    if args.every and args.redo:
        p.error("--redo would bring back resolved series on every run, use it without --every")
    signal.signal(signal.SIGTERM, lambda *_: os._exit(143))  # the first process in a container ignores it by default
    while True:
        try:
            run_once(args)
            wait = (args.every or 0) * 86400
        except ImmichError as e:
            if not args.every:
                raise SystemExit(str(e))
            print(f"{e}; next try in 10 minutes", file=sys.stderr, flush=True)
            wait = 600
        if not args.every:
            return
        time.sleep(wait)


if __name__ == "__main__":
    main()
