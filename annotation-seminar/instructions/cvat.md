# CVAT with YOLOv7 on the server

Use Docker Compose 2.24.4 or later with port 8080 available. On Linux, use an x86-64 host. Run the commands from the course repository in the same Bash shell. For a remote host, copy the seminar folder there and set `seminar_dir` to the path of that copy in the first command. Open an SSH port forward from the presenting machine with `ssh -N -L 8080:127.0.0.1:8080 your-user@your-host`, then browse to `http://localhost:8080`.

## Start CVAT

```bash
seminar_dir="$(cd annotation-seminar && pwd)"
cvat_dir="$seminar_dir/.runtime/cvat-v2.84.0"
mkdir -p "$seminar_dir/.runtime"
if [[ ! -d "$cvat_dir/.git" ]]; then
  git clone --depth 1 --branch v2.84.0 https://github.com/cvat-ai/cvat.git "$cvat_dir"
fi

COMPOSE_DISABLE_ENV_FILE=1 DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose -p cvat \
  -f "$cvat_dir/docker-compose.yml" \
  -f "$cvat_dir/components/serverless/docker-compose.serverless.yml" \
  -f "$seminar_dir/cvat/loopback.yml" up -d

docker ps --filter label=com.docker.compose.project=cvat
```

When CVAT is running, create the local administrator account on the first run.

```bash
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

Reuse the existing checkout and account on subsequent runs. For the function, install the Nuclio client matching the dashboard in the pinned Compose file (1.16.3). The deployment uses CVAT's YOLOv7 function and mirrors the CPU deployment helper's Redis and network settings.

```bash
cvat_bin="$cvat_dir/demo-bin"
mkdir -p "$cvat_bin"
if [[ ! -x "$cvat_bin/nuctl" ]]; then
  curl -fL https://github.com/nuclio/nuclio/releases/download/1.16.3/nuctl-1.16.3-linux-amd64 \
    -o "$cvat_bin/nuctl.part" && mv "$cvat_bin/nuctl.part" "$cvat_bin/nuctl" && chmod +x "$cvat_bin/nuctl"
fi
```

On Linux x86-64, run the client directly. On Apple Silicon, use the next section.

```bash
"$cvat_bin/nuctl" create project cvat --platform local
function_dir="$cvat_dir/serverless/onnx/WongKinYiu/yolov7/nuclio"
"$cvat_bin/nuctl" deploy --project-name cvat --platform local \
  --path "$function_dir" --file "$function_dir/function.yaml" \
  --env CVAT_FUNCTIONS_REDIS_HOST=cvat_redis_ondisk \
  --env CVAT_FUNCTIONS_REDIS_PORT=6666 \
  --platform-config '{"attributes":{"network":"cvat_cvat"}}'
"$cvat_bin/nuctl" get function --platform local
```

## Apple Silicon deployment

Use Linux containers in Docker Desktop. The setup above starts CVAT under AMD64 emulation. Run the downloaded Linux AMD64 client inside the Nuclio dashboard container.

```bash
docker cp "$cvat_bin/nuctl" nuclio:/tmp/annotation-demo-nuctl
docker cp "$cvat_dir/serverless/onnx/WongKinYiu/yolov7/nuclio" nuclio:/tmp/annotation-demo-yolov7
docker exec nuclio /tmp/annotation-demo-nuctl create project cvat --platform local
docker exec -e DOCKER_DEFAULT_PLATFORM=linux/amd64 nuclio /tmp/annotation-demo-nuctl deploy \
  --project-name cvat --platform local --path /tmp/annotation-demo-yolov7 \
  --file /tmp/annotation-demo-yolov7/function.yaml \
  --env CVAT_FUNCTIONS_REDIS_HOST=cvat_redis_ondisk \
  --env CVAT_FUNCTIONS_REDIS_PORT=6666 \
  --platform-config '{"attributes":{"network":"cvat_cvat"}}'
docker exec nuclio /tmp/annotation-demo-nuctl get function --platform local
```

## Check automatic annotation and export

The function image downloads the YOLOv7 weights during its build. Wait for `onnx-wongkinyiu-yolov7` to report `ready`. Log in, create a project with the `dog` label, upload the six JPEGs to a new task, and run **Actions → Automatic annotation** with class mapping `dog → dog` and threshold `0.25`. Export the task as **COCO 1.0** to check the full path. If the model does not appear, inspect the logs with `docker logs nuclio`, `docker logs cvat_server`, and `docker logs cvat_worker_annotation`.

## Inference outside the server

The included, native CPU script runs the same ONNX model without Nuclio. To replay its predictions, first create a clean task with the six JPEGs and a label named `dog`. Use **Upload annotations**, choose **COCO 1.0**, and pass `examples/instances_default.json`. The `file_name` references match the original upload. On Apple Silicon, use the remote host above or [start CVAT](#start-cvat) in Docker Desktop and use the supplied predictions.

[CVAT v2.84.0 server-side installation](https://github.com/cvat-ai/cvat/blob/v2.84.0/site/content/en/docs/administration/community/advanced/installation_automatic_annotation.md) · [Function definition](https://github.com/cvat-ai/cvat/blob/v2.84.0/serverless/onnx/WongKinYiu/yolov7/nuclio/function.yaml) · [COCO import/export](https://github.com/cvat-ai/cvat/blob/v2.84.0/site/content/en/docs/dataset_management/formats/format-coco.md)

## Stop

Run this block from the course repository in any terminal. Stopping the containers preserves the projects and annotations.

```bash
seminar_dir="$(cd annotation-seminar && pwd)"
cvat_dir="$seminar_dir/.runtime/cvat-v2.84.0"

if docker container inspect nuclio-nuclio-onnx-wongkinyiu-yolov7 >/dev/null 2>&1; then
  docker stop nuclio-nuclio-onnx-wongkinyiu-yolov7
fi

COMPOSE_DISABLE_ENV_FILE=1 DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose -p cvat \
  -f "$cvat_dir/docker-compose.yml" \
  -f "$cvat_dir/components/serverless/docker-compose.serverless.yml" \
  -f "$seminar_dir/cvat/loopback.yml" stop
```
