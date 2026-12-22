FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib
COPY requirements.txt requirements-stage4.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-stage4.txt \
    && python -m pip check
COPY src/ ./src/
COPY service/ ./service/
CMD ["uvicorn", "service.api:app", "--host", "0.0.0.0", "--port", "8000"]
