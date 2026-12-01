# Docker seminar: containerized ML experiments

Train a CatBoost regressor on California Housing and use the same workload to
explore images, container lifecycle, persistent artifacts, build caching,
multi-stage builds, and Docker Compose. No GPU or Cityscapes data is required.

Restored from `origin/26s-mipt` (seminar commit `c74a072`). The original training
example and three Dockerfile variants are retained; the walkthrough and dataset
cache setup were added for classroom use. Reference notes were restored from
`cityscapes-segmentation/notes/` and corrected where needed.

## Before the seminar

Use a local Docker Engine or Docker Desktop with the Compose plugin. The commands
below assume Bash or Zsh on Linux/macOS, run from `docker-seminar/`. On Windows,
use WSL2. Docker Desktop runs Linux containers inside a VM; containers on Linux
share the Linux host kernel. The core walkthrough needs no local Python; optional
archive-inspection exercises in the layer notes use `python3` on the host.

Allow several GB of free disk space and enough RAM for three concurrent training
jobs. Build times and image sizes depend on the machine and CPU architecture.
Keep all builds on the same architecture when comparing their sizes.

```bash
cd docker-seminar
docker version
docker compose version

docker build -t catboost-train:single -f plain/Dockerfile .
docker build -t catboost-train:multi -f plain/Dockerfile.multistage .
docker build -t layers-demo -f layers/Dockerfile .
docker compose -f compose/docker-compose.yaml config --quiet
```

`docker version` must show both the client and server. Start Docker Desktop or the
Docker daemon if the server is unavailable. Builds need internet access for base
images, Python packages, and (in the layers example) Debian packages.

**Download the dataset to the host before class.** All training images set
`SCIKIT_LEARN_DATA=/data`. Bind-mount a local directory to keep a portable copy
outside Docker-managed storage:

```bash
mkdir -p data/california_housing
docker run --rm \
  --mount "type=bind,src=$PWD/data/california_housing,dst=/data" \
  catboost-train:single \
  python -c 'from sklearn.datasets import fetch_california_housing; data = fetch_california_housing(); print(data.data.shape)'
# Expected: (20640, 8)
ls -lh data/california_housing/cal_housing_py3.pkz
```

The local file `data/california_housing/cal_housing_py3.pkz` is scikit-learn's
prepared dataset cache. Keep it for repopulating the volume without downloading
again. The `data/` directory is excluded from Git and the Docker build context.

**Copy the local dataset into the named Docker volume.** A volume is persistent
storage managed by Docker; the bind mount above points to an ordinary host
folder. The helper container below mounts both and copies the cache between
them. Its source mount is read-only. Docker may download the small `alpine:3.22`
helper image on first use; perform this step before class as well.

```bash
docker volume create docker-seminar-data
docker run --rm --network none \
  --mount "type=bind,src=$PWD/data/california_housing,dst=/source,readonly" \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  alpine:3.22 cp /source/cal_housing_py3.pkz /data/cal_housing_py3.pkz
```

Copying again replaces only that cache file in the volume. The local copy stays
on the host even if the Docker volume is removed. Check the volume's dataset
without allowing a download:

```bash
docker run --rm --network none \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  catboost-train:single \
  python -c 'from sklearn.datasets import fetch_california_housing; data = fetch_california_housing(download_if_missing=False); print(data.data.shape)'
# Expected: (20640, 8)
```

Verify a complete run without network access:

```bash
mkdir -p outputs/preflight
docker run --rm --network none -e ITERATIONS=20 \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  --mount "type=bind,src=$PWD/outputs/preflight,dst=/outputs" \
  catboost-train:single
cat outputs/preflight/metrics.json
ls outputs/preflight/
```

Expected artifacts: `model.cbm`, `metrics.json`, `predictions_vs_actual.png`,
`feature_importance.png`, and `residuals.png`. Metrics contain `rmse`, `mae`, and
`r2`; their exact values depend on hyperparameters and dependency versions.
The warm cache is also mounted by Compose as an external volume; create and warm
it before starting Compose. Rebuild demonstrations still need
internet if a dependency-installation layer misses its cache; show those builds
before class if classroom connectivity is unreliable.

## 1. Build and train

Read `plain/Dockerfile` from top to bottom, then build:

```bash
docker build --progress=plain -t catboost-train:single -f plain/Dockerfile .
mkdir -p outputs/default outputs/custom
docker run --rm \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  --mount "type=bind,src=$PWD/outputs/default,dst=/outputs" \
  catboost-train:single
cat outputs/default/metrics.json
```

The build context is `docker-seminar/`, so `COPY requirements.txt .` and
`COPY train.py .` resolve from there. `.dockerignore` excludes generated outputs,
local environments, and credential-file patterns from that context.

Change runtime configuration without rebuilding the image:

```bash
docker run --rm --cpus 1 --memory 2g \
  -e LEARNING_RATE=0.05 -e DEPTH=8 -e ITERATIONS=200 \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  --mount "type=bind,src=$PWD/outputs/custom,dst=/outputs" \
  catboost-train:single
cat outputs/custom/metrics.json
```

Compare the two metrics files and plots. Use a separate output directory for each
experiment: reusing a directory overwrites its previous artifacts.

| Variable            | Default                 | Purpose                                 |
| ------------------- | ----------------------- | --------------------------------------- |
| `LEARNING_RATE`     | `0.1`                   | CatBoost learning rate                  |
| `DEPTH`             | `6`                     | Tree depth                              |
| `ITERATIONS`        | `500`                   | Number of boosting iterations           |
| `RANDOM_SEED`       | `42`                    | Data split and model seed               |
| `OUTPUT_DIR`        | `/outputs`              | Artifact directory inside the container |
| `SCIKIT_LEARN_DATA` | `/data` in these images | scikit-learn dataset cache              |

`OUTPUT_DIR` is a container path: changing it also requires changing the mount
destination to keep artifacts on the host. `PYTHONUNBUFFERED=1` in the images
makes Python logs visible promptly.

## 2. Lifecycle, CMD, and persistent files

Use a sleeping container so it stays alive while the instructor explains
`logs`, `exec`, and `inspect`. Arguments after the image override its `CMD`:

```bash
docker run -d --name docker-seminar-shell catboost-train:single \
  sh -c 'echo "Container ready"; sleep 600'
docker ps
docker logs docker-seminar-shell
docker exec -it docker-seminar-shell sh
# Inside: pwd; ls /app; exit
docker inspect docker-seminar-shell
docker stats --no-stream docker-seminar-shell
docker stop docker-seminar-shell
docker ps -a
docker rm docker-seminar-shell
```

The container's writable filesystem disappears when it is removed. A bind mount
such as `outputs/default:/outputs` keeps artifacts in a host directory, and a
named volume such as `docker-seminar-data:/data` keeps data in Docker-managed
storage. Both survive container removal.

To demonstrate `docker cp`, keep a completed container instead of using `--rm`:

```bash
docker run --name docker-seminar-copy -e ITERATIONS=20 \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  catboost-train:single
docker cp docker-seminar-copy:/outputs/metrics.json outputs/copied-metrics.json
docker rm docker-seminar-copy
```

## 3. Layers and cache

```bash
docker history layers-demo
docker image inspect layers-demo --format '{{json .RootFS.Layers}}'
docker build --progress=plain -t layers-demo -f layers/Dockerfile .
```

Find the dependency-installation layer and the 10 MiB dummy file. The dummy file
and `curl` are teaching aids in `layers/Dockerfile`, not training requirements.
Repeat the build to see cached steps. Then follow
[the cache exercises](notes/docker-layers.md#exercise-4-observe-cache-invalidation)
in a temporary build context: modify file **contents**, not just modification
times. Docker ignores modification time when calculating the `COPY` cache key.

Ask why deleting a large file in a later `RUN` does not remove its bytes from a
lower layer. Install temporary build tools and remove them in the same `RUN`, or
keep them in a separate builder stage.

## 4. Multi-stage builds

```bash
docker build -t catboost-train:multi -f plain/Dockerfile.multistage .
docker image ls catboost-train
docker run --rm --network none -e ITERATIONS=20 \
  --mount type=volume,src=docker-seminar-data,dst=/data \
  catboost-train:multi
```

The full Python image is used in the builder; only `/opt/venv` is copied into the
slim runtime image. Here most dependencies normally install as binary wheels,
so there may be little or no size benefit over the single-stage slim image.
Measure rather than promise a smaller image. Copying a virtual environment
requires compatible Python versions, architecture, and system libraries across
stages. Native libraries needed at runtime must also exist in the final image.

## 5. Compose: three experiments

Run these commands from `docker-seminar/`. Relative paths inside the Compose file
resolve from `compose/`, so artifacts land in `compose/outputs/`:

```bash
docker compose -f compose/docker-compose.yaml config --quiet
docker compose -f compose/docker-compose.yaml up --build
docker compose -f compose/docker-compose.yaml ps -a
docker compose -f compose/docker-compose.yaml logs train-fast
cat compose/outputs/default/metrics.json
cat compose/outputs/deep/metrics.json
cat compose/outputs/fast/metrics.json
docker compose -f compose/docker-compose.yaml down
```

The services use the same image tag and separate hyperparameters/output mounts.
These are finite training jobs: `Exited (0)` means a job completed successfully.
`up` does not imply every job succeeded; inspect all three exit statuses.
For a smaller machine, run one service at a time, for example:

```bash
docker compose -f compose/docker-compose.yaml up --build train-fast
```

The three jobs are independent, so they need neither `depends_on` nor published
ports. A future serving service would listen on `0.0.0.0` inside its container;
`EXPOSE` alone would not publish its port to the host. Publish local demos with
`-p 127.0.0.1:8000:8000` and use Compose service names for container-to-container
connections.

## Troubleshooting and cleanup

- **Dataset download fails:** download the local cache on a working connection
  before class, then copy it into `docker-seminar-data` using the command above.
  If the local file already exists, copying it into a new volume needs no dataset
  download. Repeat the `--network none` preflight; a missing volume mount starts
  with an empty cache.
- **Bind mount path is missing:** create the host directory with `mkdir -p`.
  Keep the mount argument quoted, especially when the repository path has spaces.
- **Permission denied on Linux:** check host directory ownership. These teaching
  images run as root and may create root-owned artifacts. For a non-root version,
  make `/outputs`, `/data`, and the application's working directory writable;
  CatBoost also writes its training log directory in the working directory.
- **No compatible package wheel:** check the build's Python version and target
  architecture. Do not force `linux/amd64` on ARM unless accepting emulation
  overhead. Rehearse on the machine used in class.
- **A container name is in use:** inspect the existing demo container and remove
  it after saving any artifacts you need, or choose a new name.
- **Concurrent runs are slow:** run Compose services individually or lower
  `ITERATIONS` for a shorter demonstration:

  ```bash
  docker compose -f compose/docker-compose.yaml run --rm -e ITERATIONS=20 train-fast
  ```

`docker compose ... down` removes this project's containers and network and keeps
the dataset volume and output directories. To remove the dataset cache after all
seminar containers have stopped, explicitly run
`docker volume rm docker-seminar-data`. Avoid global prune commands during class.

## What to add next

The restored material plus this walkthrough covers an introductory Docker
seminar. Good follow-ups for a longer or later session are:

1. **Reproducible builds:** validate pinned Python dependencies and their
   transitive lock, then pin the base image by digest. The restored
   `requirements.txt` and Python image tags currently resolve moving versions.
   A fixed random seed alone does not reproduce an environment.
2. **Non-root execution:** add a dedicated user and demonstrate writable mounts,
   Linux UID/GID ownership, and resource limits on the actual classroom host.
3. **Model serving and networking:** add a small prediction API and demonstrate
   port publishing, service DNS, and readiness checks. Training jobs alone do not
   demonstrate service networking.
4. **Registry and CI:** build, tag, scan, and publish an image in CI; deploy the
   same digest. Keep credentials out of `COPY`, `ARG`, and `ENV`; use build-time
   secret mounts when access is required.

GPU passthrough and Kubernetes fit better in separate sessions after these
basics. Do not add them to the core 80-minute walkthrough.
