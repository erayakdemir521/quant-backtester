# Streamlit dashboard image.
#   docker build -t quant-backtester .
#   docker run --rm -p 8501:8501 quant-backtester
# then open http://localhost:8501
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BACKTESTER_CACHE_DIR=/home/app/data_cache

# Run as an unprivileged user: never run web apps as root inside containers.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/quant-backtester

# Install dependencies first (separate layer => faster rebuilds when only code changes).
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY app ./app
COPY .streamlit ./.streamlit
RUN chown -R app:app /home/app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
