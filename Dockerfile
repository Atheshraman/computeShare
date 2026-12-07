FROM python:3.11-slim
WORKDIR /srv/computeshare
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --system --no-create-home computeshare
COPY app app
USER computeshare
ENV COMPUTESHARE_HOST=0.0.0.0
CMD ["python", "-m", "app.main"]
