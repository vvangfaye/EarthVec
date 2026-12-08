# EarthVec inference image (CPU by default; build with --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 for GPU)
#
#   docker build -f earthvec/deploy/Dockerfile -t earthvec:latest .
#   docker run -p 8000:8000 -v $PWD/weights:/weights \
#       -e EARTHVEC_CONFIG=/app/configs/polygon/hisup_crowdai.yaml \
#       -e EARTHVEC_WEIGHTS=/weights/hisup_crowdai.pth earthvec:latest
#   curl -F file=@tile.tif "http://localhost:8000/predict?format=geojson" > buildings.geojson
FROM python:3.10-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX}
COPY pyproject.toml README.md ./
COPY earthvec ./earthvec
COPY configs ./configs
RUN pip install --no-cache-dir ".[geo,deploy]"

EXPOSE 8000
CMD ["uvicorn", "earthvec.deploy.server:app", "--host", "0.0.0.0", "--port", "8000"]
