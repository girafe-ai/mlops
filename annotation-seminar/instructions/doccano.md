# Doccano for named entities

Use Docker and Bash. The command starts the existing container or creates it and prompts for an instructor password on the first run.

```bash
if docker container inspect mlops-annotation-doccano >/dev/null 2>&1; then
  docker start mlops-annotation-doccano
else
  printf 'Password for the local Doccano instructor account: '
  IFS= read -r -s doccano_password
  printf '\n'
  docker run -d --name mlops-annotation-doccano \
    -p 127.0.0.1:8001:8000 -v mlops-annotation-doccano-seminar-data:/data \
    -e ADMIN_USERNAME=instructor -e ADMIN_EMAIL=instructor@example.test \
    -e ADMIN_PASSWORD="$doccano_password" doccano/doccano:1.8.5
  unset doccano_password
fi
```

When the service is ready, open [Doccano](http://localhost:8001/) and sign in as `instructor`. Create a **Sequence Labeling** project named `Support NER`. Open the label set and add `DATE`, `PERSON`, and `PRODUCT`. In the dataset view use **Import Dataset** with JSONL and load `assets/texts/support_ner.jsonl`. In the first ticket select the three spans described in [the presenter script](../SEMINAR.md). Use **Export Dataset → JSONL** to inspect the saved spans. [Official Docker setup](https://github.com/doccano/doccano/tree/v1.8.5#docker)

## Stop

Run `docker stop mlops-annotation-doccano`.
