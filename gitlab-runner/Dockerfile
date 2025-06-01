FROM gitlab/gitlab-runner:latest

USER root

RUN apt-get update && apt-get install -y python3 python3-pip

# RUN apk add --no-cache python3 py3-pip

WORKDIR /app

COPY requirements.txt .

RUN pip3 install -r requirements.txt

COPY . .