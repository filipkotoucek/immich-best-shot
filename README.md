# immich-best-shot

Finds series of similar photos in [Immich](https://immich.app), picks the best shots and offers the rest in Immich's own
*Utilities > Review duplicates*. What matters most is how the people look: open eyes and smiles beat sharpness.

- Never deletes anything. It writes only the duplicate group and a verdict per photo (asset metadata `best-shot`).
- Runs on the CPU, also on a Raspberry Pi 4 (arm64). Photos are processed locally.
- Skips locked, archived, trashed and stacked photos, and uploads younger than a day. Favorites are never offered.
- Every series is judged once. Resolved series do not come back.

Not affiliated with Immich.

## Immich

Groups show up in any Immich 3.2 or newer, but the official server always preselects the biggest file. Preselecting by the
verdict needs a [small server change](https://github.com/filipkotoucek/immich/blob/locked-folder/v3.4.3/LOCKED_FOLDER.md).

Turn off *Administration > Settings > Machine Learning > Duplicate Detection*. Running Immich's own detection on all
assets clears the groups it did not find itself.

Create an API key with `user.read`, `asset.read`, `asset.update`, `asset.download` and `face.read`.
Face detection has to be enabled in Immich, its results are used here.

## Run

Check first that the image runs on your machine:

```bash
docker run --rm --network none ghcr.io/filipkotoucek/immich-best-shot:v0.1.1 --selftest
```

Add it to the Immich `docker-compose.yml`:

```yaml
services:
  immich-server:
    networks: [default, best-shot]

  immich-best-shot:
    image: ghcr.io/filipkotoucek/immich-best-shot:v0.1.1
    command: --apply --every 1   # days
    environment:
      IMMICH_URL: http://immich-server:2283
      IMMICH_API_KEY: ${BEST_SHOT_API_KEY}
    networks: [best-shot]
    depends_on:
      immich-server:
        condition: service_healthy
    restart: unless-stopped

networks:
  best-shot:
    internal: true
```

In the `internal` network the container reaches Immich and nothing else. It needs no internet, the models are in the image.
Do not upgrade MediaPipe: newer versions do not run on a Raspberry Pi 4 and send usage statistics to Google.

| Option | |
| --- | --- |
| `--apply` | write to Immich, without it the result is only printed |
| `--every DAYS` | keep running and repeat |
| `--one` | keep one photo per series instead of the best one of every moment |
| `--limit N` | process at most N series |
| `--redo` | judge everything again, including series you already resolved |
| `--workers N` | photos measured at once, about 0.5 GB of memory each |

## How it picks

1. Photos from one camera at most 30 s apart that look alike form a series. Nearly the same pictures in it form a moment.
2. Every photo gets points compared with the others in its moment. The best one of every moment is kept, unless it is much
   worse than the best shot of the series.

| Part | Weight | Full points |
| --- | --- | --- |
| People | 75 % | 70 % average of all main faces + 30 % the worst one |
| Sharpness of faces | 15 % | at least half as sharp as the sharpest one |
| Light | 10 % | at least 80 % of the brightest one |

One face: eyes 50 %, smile 35 %, looking at the camera 15 %. Photos without people are judged by sharpness (70 %) and
light (30 %). All numbers are at the top of [`scoring.py`](scoring.py).

## Development

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest
```

A `v*` tag builds the image. `scoring.py` and `models.py` are based on
[BurstBuster](https://github.com/EnragedAntelope/burstbuster) (MIT). `selftest.png` is a public domain NASA portrait of
Eileen Collins.
