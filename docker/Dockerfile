ARG BASE_IMAGE=pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN python -m pip install --index-url "$PIP_INDEX_URL" \
    diffusers==0.35.2 transformers==4.57.1 huggingface-hub==0.36.0 \
    pillow==12.1.0 scipy==1.16.3 scikit-image==0.25.2 trimesh==4.10.1 \
    einops==0.8.1 opencv-python-headless==4.12.0.88 numpy==2.2.6 \
    prometheus-client==0.23.1 pytest==8.4.2 aiohttp==3.13.3 \
    fastapi==0.165.0 uvicorn==0.55.0
RUN python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 torchvision==0.26.0
WORKDIR /project
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
HEALTHCHECK NONE
ENTRYPOINT ["python", "-m"]
CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
