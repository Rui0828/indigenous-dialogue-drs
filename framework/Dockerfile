FROM python:3.10.13

RUN apt-get update && apt-get install -y \
    default-jre \
    default-jdk \
    && apt-get clean

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

CMD ["tail", "-f", "/dev/null"]