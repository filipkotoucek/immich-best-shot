FROM python:3.13-slim-bookworm
# needed by MediaPipe and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# models are part of the image, the container needs no internet
COPY models.py .
RUN python models.py
COPY best_shot.py scoring.py selftest.png LICENSE-burstbuster ./
USER 65534:65534
ENV PYTHONUNBUFFERED=1 HOME=/tmp MPLCONFIGDIR=/tmp
ENTRYPOINT ["nice", "-n", "15", "python", "best_shot.py"]
