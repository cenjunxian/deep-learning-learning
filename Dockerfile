FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY models ./models
COPY examples ./examples
COPY pytorch-basics ./pytorch-basics

RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -e .

CMD ["python", "examples/quickstart.py"]
