# Argilla for response preferences and rationale

Start the official quickstart image. The digest identifies the multi-architecture image. Choose a password for the local owner account.

```bash
printf 'Password for the local Argilla owner account: '
IFS= read -r -s argilla_password
printf '\n'
docker run -d --name mlops-annotation-argilla \
  -p 127.0.0.1:6900:6900 \
  -e OWNER_PASSWORD="$argilla_password" -e LOAD_DATASETS=none \
  argilla/argilla-quickstart@sha256:6abc07634d8764a096465e5ec6fbf82b7bf471b2e1bb463c950d28d26a93066e
unset argilla_password
```

On later runs use `docker start mlops-annotation-argilla`. After either start command, wait for the HTTP health endpoint while Argilla and Elasticsearch initialize.

```bash
curl --fail --silent --show-error --output /dev/null \
  --retry 20 --retry-all-errors --retry-delay 2 --retry-max-time 60 --max-time 5 \
  http://127.0.0.1:6900/health && printf 'Argilla is ready\n'
```

Open [Argilla](http://localhost:6900/), sign in as `owner`, and copy its API key from **My Settings**. From the course repository, run the following in Bash and paste the key into the prompt. The script prepares `argilla/mlops-support-preferences` with the same three pairs as Label Studio.

```bash
seminar_dir="$(cd annotation-seminar && pwd)"
export UV_CACHE_DIR="$seminar_dir/.runtime/uv-cache"
printf 'Local Argilla API key: '
IFS= read -r -s argilla_api_key
printf '\n'
ARGILLA_API_KEY="$argilla_api_key" uv run --script "$seminar_dir/scripts/seed_argilla.py"
unset argilla_api_key
```

Open the dataset. Choose A on the app-crash example, write a short rationale in **Why?**, and submit. [Argilla Docker Quickstart](https://github.com/argilla-io/argilla/blob/v2.8.0/docs/_source/getting_started/installation/deployments/docker-quickstart.md)

## Export results

After submitting the answer in Argilla, run this block from the course repository. Paste the owner API key at the prompt.

```bash
export UV_CACHE_DIR="$PWD/annotation-seminar/.runtime/uv-cache"
printf 'Local Argilla API key: '
IFS= read -r -s argilla_api_key
printf '\n'
ARGILLA_API_KEY="$argilla_api_key" uv run --no-project \
  --with 'argilla==2.8.0' --with 'requests>=2.32,<3' python - <<'PYTHON'
import os
from pathlib import Path

import argilla as rg

client = rg.Argilla(api_url="http://127.0.0.1:6900", api_key=os.environ["ARGILLA_API_KEY"])
dataset = client.datasets(name="mlops-support-preferences", workspace="argilla")
if dataset is None:
    raise SystemExit("Dataset missing. Run the import command above first.")

output = Path("annotation-seminar/argilla/argilla-results.json")
if output.exists():
    raise SystemExit(f"Choose a new export filename to keep the existing copy at {output}.")
output.parent.mkdir(parents=True, exist_ok=True)
dataset.records.to_json(path=output)
print(f"Saved {output.resolve()}")
PYTHON
unset argilla_api_key
```

In `argilla-results.json`, find the record with `id: "app-profile"`. Show `responses.winner[].value` for the chosen answer and `responses.reason[].value` for the rationale. Records without a submitted answer have an empty `responses` object.

## Stop

Run `docker stop mlops-annotation-argilla`.
