# Docker

## Core concepts

**Image** -- a read-only template with a filesystem snapshot and metadata
(base OS, installed packages, application code, default command).
Images are built from a `Dockerfile` and stored in registries (Docker Hub, GHCR, etc.).

**Container** -- a running (or stopped) instance of an image.
Containers share the host kernel but have their own isolated filesystem,
process tree, and network stack.

**Volume** -- a persistent storage mechanism managed by Docker.
Unlike bind mounts, volumes are independent of the host directory layout
and survive container removal.

**Network** -- a virtual network that lets containers communicate.
By default every container gets its own network namespace;
user-defined networks enable DNS-based service discovery between containers.

### Architecture

```text
┌────────────────────────────────────────────┐
│               Docker CLI                   │
│            (docker build/run/…)            │
└──────────────────┬─────────────────────────┘
                   │  REST API
┌──────────────────▼─────────────────────────┐
│            Docker Daemon (dockerd)         │
│  ┌──────────┐ ┌──────────┐ ┌────────────┐  │
│  │  Images  │ │Containers│ │  Volumes   │  │
│  └──────────┘ └──────────┘ └────────────┘  │
│  ┌──────────────────────────────────────┐  │
│  │            containerd / runc         │  │
│  └──────────────────────────────────────┘  │
└────────────────────────────────────────────┘
```

---

## CLI commands reference

### Image management

| Command          | Description                        | Example                            |
| ---------------- | ---------------------------------- | ---------------------------------- |
| `docker build`   | Build image from Dockerfile        | `docker build -t myapp .`          |
| `docker pull`    | Download image from registry       | `docker pull python:3.10-slim`     |
| `docker push`    | Upload image to registry           | `docker push myuser/myapp:v1`      |
| `docker images`  | List local images                  | `docker images`                    |
| `docker rmi`     | Remove image                       | `docker rmi myapp:latest`          |
| `docker tag`     | Create an alias for an image       | `docker tag myapp:latest myapp:v1` |
| `docker history` | Show layers of an image            | `docker history python:3.10-slim`  |
| `docker inspect` | Show detailed image/container JSON | `docker inspect myapp:latest`      |

### Container lifecycle

| Command          | Description                           | Example                 |
| ---------------- | ------------------------------------- | ----------------------- |
| `docker run`     | Create and start a container          | `docker run --rm myapp` |
| `docker start`   | Start a stopped container             | `docker start my_ctr`   |
| `docker stop`    | Gracefully stop a container (SIGTERM) | `docker stop my_ctr`    |
| `docker kill`    | Force stop (SIGKILL)                  | `docker kill my_ctr`    |
| `docker restart` | Stop then start                       | `docker restart my_ctr` |
| `docker rm`      | Remove a stopped container            | `docker rm my_ctr`      |
| `docker ps`      | List running containers               | `docker ps -a`          |
| `docker logs`    | Show container stdout/stderr          | `docker logs -f my_ctr` |
| `docker stats`   | Live resource usage                   | `docker stats`          |

### Interaction

| Command         | Description                              | Example                           |
| --------------- | ---------------------------------------- | --------------------------------- |
| `docker exec`   | Run a command inside a running container | `docker exec -it my_ctr bash`     |
| `docker attach` | Attach to the main process stdin/stdout  | `docker attach my_ctr`            |
| `docker cp`     | Copy files between host and container    | `docker cp my_ctr:/app/out.txt .` |

### Volumes

| Command                 | Description               |
| ----------------------- | ------------------------- |
| `docker volume create`  | Create a named volume     |
| `docker volume ls`      | List volumes              |
| `docker volume inspect` | Show volume details       |
| `docker volume rm`      | Remove a volume           |
| `docker volume prune`   | Remove all unused volumes |

### Networks

| Command                     | Description                           |
| --------------------------- | ------------------------------------- |
| `docker network create`     | Create a user-defined network         |
| `docker network ls`         | List networks                         |
| `docker network inspect`    | Show network details                  |
| `docker network connect`    | Connect a container to a network      |
| `docker network disconnect` | Disconnect a container from a network |
| `docker network rm`         | Remove a network                      |

### System

| Command                  | Description                                                     |
| ------------------------ | --------------------------------------------------------------- |
| `docker system df`       | Show disk usage by images, containers, volumes                  |
| `docker system prune`    | Remove all stopped containers, unused networks, dangling images |
| `docker system prune -a` | Same as above plus all unused images                            |
| `docker info`            | System-wide Docker information                                  |

---

## `docker run` flags

`docker run` is the most flag-rich command. Here are the essential flags:

| Flag            | Short | Description                                                        | Example                                                     |
| --------------- | ----- | ------------------------------------------------------------------ | ----------------------------------------------------------- |
| `--name`        |       | Assign a name to the container                                     | `docker run --name train myapp`                             |
| `--rm`          |       | Automatically remove container on exit                             | `docker run --rm myapp`                                     |
| `--detach`      | `-d`  | Run in background                                                  | `docker run -d myapp`                                       |
| `--interactive` | `-i`  | Keep STDIN open                                                    | `docker run -i myapp`                                       |
| `--tty`         | `-t`  | Allocate a pseudo-terminal                                         | `docker run -it myapp bash`                                 |
| `--env`         | `-e`  | Set environment variable                                           | `docker run -e LR=0.01 myapp`                               |
| `--env-file`    |       | Load env vars from file                                            | `docker run --env-file .env myapp`                          |
| `--volume`      | `-v`  | Bind mount or named volume                                         | `docker run -v "$PWD/out:/outputs" myapp`                   |
| `--mount`       |       | More explicit mount syntax                                         | `docker run --mount type=bind,src=./out,dst=/outputs myapp` |
| `--publish`     | `-p`  | Map host port to container port                                    | `docker run -p 8080:80 nginx`                               |
| `--network`     |       | Connect to a Docker network                                        | `docker run --network my_net myapp`                         |
| `--workdir`     | `-w`  | Override working directory                                         | `docker run -w /src myapp`                                  |
| `--user`        | `-u`  | Run as specific UID:GID                                            | `docker run -u 1000:1000 myapp`                             |
| `--gpus`        |       | GPU access (requires NVIDIA Container Toolkit on a supported host) | `docker run --gpus all nvidia/cuda`                         |
| `--memory`      | `-m`  | Memory limit                                                       | `docker run -m 2g myapp`                                    |
| `--cpus`        |       | CPU limit                                                          | `docker run --cpus 2.0 myapp`                               |
| `--entrypoint`  |       | Override ENTRYPOINT                                                | `docker run --entrypoint bash myapp`                        |
| `--platform`    |       | Target platform (cross-arch)                                       | `docker run --platform linux/amd64 myapp`                   |
| `--restart`     |       | Restart policy                                                     | `docker run --restart unless-stopped myapp`                 |
| `--hostname`    | `-h`  | Set container hostname                                             | `docker run -h train-box myapp`                             |
| `--read-only`   |       | Mount root FS as read-only                                         | `docker run --read-only myapp`                              |
| `--tmpfs`       |       | Mount a tmpfs                                                      | `docker run --tmpfs /tmp myapp`                             |
| `--init`        |       | Run tini as PID 1                                                  | `docker run --init myapp`                                   |
| `--privileged`  |       | Full host capabilities                                             | `docker run --privileged myapp`                             |

---

## `docker exec` flags

| Flag            | Short | Description                            | Example                                                |
| --------------- | ----- | -------------------------------------- | ------------------------------------------------------ |
| `--interactive` | `-i`  | Keep STDIN open even if not attached   | `docker exec -i my_ctr python script.py < input.txt`   |
| `--tty`         | `-t`  | Allocate a pseudo-TTY                  | `docker exec -t my_ctr ls --color`                     |
| `--detach`      | `-d`  | Run command in background              | `docker exec -d my_ctr python long_job.py`             |
| `--env`         | `-e`  | Set an environment variable            | `docker exec -e DEBUG=1 my_ctr python app.py`          |
| `--env-file`    |       | Read env vars from a file              | `docker exec --env-file .env my_ctr python app.py`     |
| `--workdir`     | `-w`  | Working directory inside container     | `docker exec -w /app/src my_ctr python main.py`        |
| `--user`        | `-u`  | Run as specific user (name or UID:GID) | `docker exec -u nobody my_ctr whoami`                  |
| `--privileged`  |       | Give extended Linux capabilities       | `docker exec --privileged my_ctr mount /dev/sda1 /mnt` |
| `--detach-keys` |       | Override the key sequence to detach    | `docker exec --detach-keys="ctrl-x" -it my_ctr bash`   |

### Common `docker exec` patterns

```bash
# open an interactive shell inside a running container
docker exec -it my_ctr bash

# run a one-off command and see the output
docker exec my_ctr cat /app/metrics.json

# run a background process inside the container
docker exec -d my_ctr python /app/evaluate.py

# run as root even if the container runs as non-root user
docker exec -u 0 my_ctr apt-get update

# pipe data into a container process
echo '{"key": "value"}' | docker exec -i my_ctr python -c "import sys, json; print(json.load(sys.stdin))"

# set working directory for the command
docker exec -w /app/data my_ctr ls -la
```

---

## Dockerfile instructions

| Instruction   | Description                                       | Example                                     |
| ------------- | ------------------------------------------------- | ------------------------------------------- |
| `FROM`        | Base image                                        | `FROM python:3.10-slim`                     |
| `RUN`         | Execute command during build                      | `RUN pip install -r requirements.txt`       |
| `COPY`        | Copy files from build context                     | `COPY train.py .`                           |
| `ADD`         | Like COPY but supports URLs and auto-extract tar  | `ADD data.tar.gz /data`                     |
| `WORKDIR`     | Set working directory for subsequent instructions | `WORKDIR /app`                              |
| `ENV`         | Set environment variable (persists at runtime)    | `ENV PYTHONUNBUFFERED=1`                    |
| `ARG`         | Build-time variable (not available at runtime)    | `ARG PYTHON_VERSION=3.10`                   |
| `EXPOSE`      | Document which port the app listens on            | `EXPOSE 8080`                               |
| `CMD`         | Default command (overridden by `docker run` args) | `CMD ["python", "train.py"]`                |
| `ENTRYPOINT`  | Fixed command prefix (args appended)              | `ENTRYPOINT ["python"]`                     |
| `VOLUME`      | Create a mount point                              | `VOLUME /data`                              |
| `USER`        | Switch to non-root user                           | `USER appuser`                              |
| `LABEL`       | Add metadata                                      | `LABEL version="1.0"`                       |
| `HEALTHCHECK` | Container health probe                            | `HEALTHCHECK CMD curl -f http://localhost/` |
| `SHELL`       | Override default shell                            | `SHELL ["/bin/bash", "-c"]`                 |

### `CMD` vs `ENTRYPOINT`

- **`CMD`** -- provides a default command and arguments. Entirely replaced
  when you pass arguments to `docker run`.
- **`ENTRYPOINT`** -- sets the fixed executable. Arguments from `docker run`
  are appended to it.
- Common pattern: use both together:

```dockerfile
ENTRYPOINT ["python"]
CMD ["train.py"]
```

Then `docker run myapp` runs `python train.py`, and
`docker run myapp evaluate.py` runs `python evaluate.py`.

---

## `.dockerignore`

Works like `.gitignore` -- excludes files from the build context sent to the
Docker daemon. Reduces build time and prevents leaking secrets.

Example:

```text
__pycache__/
*.pyc
.git/
.venv/
outputs/
*.egg-info/
.env
```

---

## Hands-on seminar

See [the classroom walkthrough](../README.md) for the restored CatBoost example,
preflight dataset caching, commands for all three Dockerfiles, Compose jobs,
artifact persistence, and cleanup. Run its commands from `docker-seminar/`.
The [layer exercises](docker-layers.md) cover cache invalidation and archive
inspection in more detail.
