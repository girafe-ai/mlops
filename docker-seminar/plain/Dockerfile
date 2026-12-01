FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 SCIKIT_LEARN_DATA=/data

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .

CMD ["python", "train.py"]
