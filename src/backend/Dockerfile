FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# LightGBM's Linux wheel needs the OpenMP runtime library.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Use the same pinned project dependencies as local Windows development.
# The manifest includes the CUDA-enabled PyTorch wheel used by Compose inference.
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

# Source code is copied into the image. Large datasets, scorecards and weights
# are mounted read-only by compose so they stay local and are not duplicated.
COPY src /app/src
COPY notebooks /app/notebooks
COPY README.md /app/README.md
COPY project_overview_and_findings.md /app/project_overview_and_findings.md
COPY chatbot_guide_for_the_user.md /app/chatbot_guide_for_the_user.md

EXPOSE 8000
CMD ["uvicorn", "src.backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
