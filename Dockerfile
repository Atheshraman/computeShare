FROM python:3.11-slim
WORKDIR /srv/computeshare
COPY requirements.txt requirements-base.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --system --create-home computeshare
COPY app app
USER computeshare
ENV COMPUTESHARE_HOST=0.0.0.0
ENV COMPUTESHARE_DATA_DIR=/home/computeshare/state
CMD ["python", "-m", "app.main"]
