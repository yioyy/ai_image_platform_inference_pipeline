# aneurysm_lora: g5+g9 LoRA judge service for inference_aneurysm's r3b pipeline (Qwen3.5-9B NF4 + 4 fold adapters).
# Package set = ws2040 conda env "vlm" (pip freeze), the environment the adapters were trained and scored in; the panels
# and scores were checked identical to the 2026-11-19 evaluation with these exact versions.
# python:3.11 full image: triton compiles its launcher with gcc at run time.
# Model files are mounted, not baked: /models (base model folder, adapters, font).
FROM python:3.11-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/tmp MPLCONFIGDIR=/tmp/mpl TORCHINDUCTOR_CACHE_DIR=/tmp/inductor MALLOC_ARENA_MAX=2
COPY requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r /tmp/requirements.txt \
 && python -c "import torch, transformers, peft, bitsandbytes, fla, matplotlib; print(torch.__version__, transformers.__version__)" \
 && groupadd -g 1000 radai && useradd -u 1000 -g 1000 -M -d /tmp radai
COPY server.py judge.py panel.py /app/aneurysm_lora/
WORKDIR /app/aneurysm_lora
USER 1000:1000
CMD ["python", "server.py"]
