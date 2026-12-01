# Docker Layers

## What is a layer

A Docker image is not a single file -- it is a stack of **layers**. Each layer
is a read-only filesystem diff: it records what files were added, modified, or
deleted compared to the layer below it.

Layers are created by specific Dockerfile instructions:

| Creates a layer | Metadata only (no layer) |
| --------------- | ------------------------ |
| `RUN`           | `ENV`                    |
| `COPY`          | `ARG`                    |
| `ADD`           | `CMD`                    |
|                 | `ENTRYPOINT`             |
|                 | `EXPOSE`                 |
|                 | `LABEL`                  |
|                 | `USER`                   |
|                 | `SHELL`                  |
|                 | `HEALTHCHECK`            |

`FROM` selects the base image and its existing layers. `WORKDIR` updates the
working directory and can also create a directory if it does not exist.

Metadata-only instructions update the image configuration (default command,
environment variables, working directory, etc.) but do not add a filesystem
layer. They show up as 0 B in `docker history`.

When you run a container, Docker adds a thin **writable layer** on top of the
image layers. Writes to the root filesystem go to this layer; writes to mounted
volumes, bind mounts, and tmpfs go to those mounts instead. When the
container is removed, the writable layer is deleted -- the image layers remain
untouched.

---

## Layer stack

Consider this Dockerfile (from `docker-seminar/plain/Dockerfile`):

```dockerfile
FROM python:3.10-slim          # layer 1 (base image, multiple sub-layers)
WORKDIR /app                   # set (and create) working directory
COPY requirements.txt .        # layer 2
RUN pip install ... -r req...  # layer 3
COPY train.py .                # layer 4
CMD ["python", "train.py"]     # metadata only
```

The resulting image looks like this:

```text
┌──────────────────────────────────────────┐
│         Writable container layer         │  ← exists only at runtime
├──────────────────────────────────────────┤
│  Layer 4: COPY train.py           ~4 KB  │
├──────────────────────────────────────────┤
│  Layer 3: RUN pip install       ~1.1 GB  │
├──────────────────────────────────────────┤
│  Layer 2: COPY requirements.txt   ~30 B  │
├──────────────────────────────────────────┤
│                                          │
│  Layer 1: FROM python:3.10-slim          │
│  (base image -- multiple sub-layers:     │
│   Debian slim + Python interpreter)      │
│                                       │
│                                ~150 MB   │
└──────────────────────────────────────────┘
```

Docker uses a **union filesystem** (typically overlay2 on Linux) to merge all
these read-only layers into a single coherent filesystem view. When a file
exists in multiple layers, the topmost version wins.

---

## Layer caching

When you run `docker build`, Docker checks each instruction from top to bottom:

1. If the instruction and its inputs have not changed since the last build,
   Docker reuses the cached layer (`CACHED` or `Using cache` in the output).
2. A changed instruction invalidates subsequent dependent build steps. In this
   linear Dockerfile, later steps are rebuilt; independent stages can still use
   their own caches.

This is why instruction order in a Dockerfile matters:

```dockerfile
# GOOD: requirements.txt changes rarely, train.py changes often
COPY requirements.txt .
RUN pip install -r requirements.txt   # cached most of the time
COPY train.py .                       # only this layer rebuilds

# BAD: copying everything first invalidates pip cache on any code change
COPY . .
RUN pip install -r requirements.txt   # rebuilds every time train.py changes
```

### What invalidates the cache

| Instruction    | Cache invalidated when...                                          |
| -------------- | ------------------------------------------------------------------ |
| `RUN`          | The command, parent state, or relevant build inputs change         |
| `COPY` / `ADD` | Source contents or relevant metadata change (mtime is ignored)     |
| `FROM`         | A different base digest is selected; use `--pull` to refresh a tag |

---

## Inspecting layers with CLI

### `docker history`

Shows each layer, the instruction that created it, and its size:

```bash
docker history catboost-train:single
```

Example output:

```text
IMAGE          CREATED        CREATED BY                                      SIZE
14879dde1e76   2 hours ago    CMD ["python" "train.py"]                       0B
<missing>      2 hours ago    COPY train.py . # buildkit                      4.1kB
<missing>      2 hours ago    RUN pip install --no-cache-dir -r requi...       1.1GB
<missing>      2 hours ago    COPY requirements.txt . # buildkit              30B
<missing>      2 hours ago    WORKDIR /app                                    0B
<missing>      3 weeks ago    ...python:3.10-slim base layers...              150MB
```

To see full (untruncated) commands:

```bash
docker history --no-trunc catboost-train:single
```

### `docker inspect`

Shows the layer digests (SHA256 hashes) that make up the image:

```bash
docker image inspect catboost-train:single --format '{{json .RootFS}}'
```

Example output:

```json
{
  "Type": "layers",
  "Layers": [
    "sha256:aabb1122...",
    "sha256:ccdd3344...",
    "sha256:eeff5566...",
    "sha256:00112233..."
  ]
}
```

Use `RootFS.Layers` to count filesystem layers. History also includes
configuration entries, so its row count is not a reliable filesystem-layer count.

### `docker save` + tar extraction

You can export the image to a tar archive and look at the raw layer files:

```bash
docker save catboost-train:single -o image.tar
mkdir image-contents
tar -xf image.tar -C image-contents
ls image-contents/
```

The archive layout depends on the Docker version and image store. An OCI-style
export can look like this; older exports may use per-layer directories instead:

```text
image-contents/
├── blobs/
│   └── sha256/
│       ├── <hash1>     ← layer tar (possibly compressed)
│       ├── <hash2>     ← JSON metadata (config, manifest, index)
│       ├── ...
│       └── <hashN>     ← layer tar (possibly compressed)
├── index.json          ← entry point, points to the manifest
├── manifest.json       ← lists config blob + layer blobs in order
└── oci-layout          ← format version marker
```

**Important:** not every blob is a layer. The `blobs/sha256/` directory is a
content-addressed store that mixes layer tarballs, the image config JSON, and
OCI index/manifest JSON files. Only the blobs listed in the `"Layers"` array
of `manifest.json` are actual layers. The rest are JSON metadata. If you try
to `tar -tf` a JSON blob, you'll get `Unrecognized archive format`.

Read `manifest.json` to see which blobs are layers and which is the config:

```bash
cat image-contents/manifest.json | python3 -m json.tool
```

The output has two key fields:

- `"Config"` -- path to the image config JSON blob
- `"Layers"` -- ordered list of layer blobs (bottom to top)

Layer tarballs may be uncompressed or compressed. Use auto-detection with
`tar -tf` on GNU/BSD tar rather than assuming every layer uses gzip:

```bash
LAYER_PATH=$(python3 -c "import json; print(json.load(open('image-contents/manifest.json'))[0]['Layers'][0])")
tar -tf "image-contents/$LAYER_PATH" | head -20
```

Clean up when done:

```bash
rm -rf image.tar image-contents
```

### `dive` (third-party tool)

[dive](https://github.com/wagoodman/dive) is an interactive TUI that lets you
browse layers, see which files each layer added/modified/deleted, and spot
wasted space.

```bash
# install (macOS)
brew install dive

# run
dive catboost-train:single
```

---

## Hands-on exercises

These exercises use the existing `catboost-train:single` image and a
purpose-built `layers/Dockerfile` from `docker-seminar/`.

### Exercise 1 -- Inspect layers of the training image

```bash
docker history catboost-train:single
```

Questions:

- Which layer is the largest? What instruction created it?
- Which layers are 0 B? Why?
- How many filesystem layers does the image have?

Verify the count with:

```bash
docker image inspect catboost-train:single --format '{{len .RootFS.Layers}}'
```

### Exercise 2 -- Build the layers demo image

The `docker-seminar/layers/Dockerfile` is designed to create easily
identifiable layers with varying sizes.

```bash
cd docker-seminar
docker build -t layers-demo -f layers/Dockerfile .
```

Then inspect:

```bash
docker history layers-demo
```

Identify:

- The layer created by `apt-get install curl`
- The layer created by `pip install`
- The 10 MiB dummy layer created by `dd`
- The configuration entries such as `CMD`; `WORKDIR` may also create a directory

### Exercise 3 -- Look inside the layers

Export the image and extract the archive:

```bash
docker save layers-demo -o layers-demo.tar
mkdir layers-unpacked
tar -xf layers-demo.tar -C layers-unpacked
ls layers-unpacked/
```

Depending on the Docker version, the export can contain OCI blobs or per-layer
directories. Read `manifest.json` to find the actual ordered layer paths:

```bash
cat layers-unpacked/manifest.json | python3 -m json.tool
```

The `"Layers"` array lists blob paths from bottom (base image) to top (last
instruction). Layer tarballs can be compressed or uncompressed.

List the size and contents of each layer blob:

```bash
python3 -c "
import json
m = json.load(open('layers-unpacked/manifest.json'))
for layer in m[0]['Layers']:
    print(layer)
" | while read blob; do
  size=$(ls -lh "layers-unpacked/$blob" | awk '{print $5}')
  echo "=== $size  $blob ==="
  tar -tf "layers-unpacked/$blob" | head -5
  echo "..."
done
```

Find the layer that contains the 10 MiB dummy file:

```bash
python3 -c "
import json
m = json.load(open('layers-unpacked/manifest.json'))
for layer in m[0]['Layers']:
    print(layer)
" | while read blob; do
  if tar -tf "layers-unpacked/$blob" 2>/dev/null | grep -q "dummy.bin"; then
    echo "Found dummy.bin in: $blob"
    tar -tf "layers-unpacked/$blob"
  fi
done
```

Clean up:

```bash
rm -rf layers-demo.tar layers-unpacked
```

### Exercise 4: Observe cache invalidation

Run from `docker-seminar/`. Use a temporary context so the exercise does not
modify the seminar sources:

```bash
DEMO_CONTEXT=$(mktemp -d)
cp train.py requirements.txt .dockerignore "$DEMO_CONTEXT/"
mkdir "$DEMO_CONTEXT/layers"
cp layers/Dockerfile "$DEMO_CONTEXT/layers/"
docker build --progress=plain -t layers-cache-demo -f "$DEMO_CONTEXT/layers/Dockerfile" "$DEMO_CONTEXT"
docker build --progress=plain -t layers-cache-demo -f "$DEMO_CONTEXT/layers/Dockerfile" "$DEMO_CONTEXT"
```

On the second build, the unchanged install and copy steps should be cached.
Change only modification time:

```bash
touch "$DEMO_CONTEXT/train.py"
docker build --progress=plain -t layers-cache-demo -f "$DEMO_CONTEXT/layers/Dockerfile" "$DEMO_CONTEXT"
```

`touch` alone does **not** invalidate the `COPY` cache: mtime is ignored.
Now change the file contents:

```bash
printf '\n# Cache demonstration\n' >> "$DEMO_CONTEXT/train.py"
docker build --progress=plain -t layers-cache-demo -f "$DEMO_CONTEXT/layers/Dockerfile" "$DEMO_CONTEXT"
```

`COPY train.py .` is rebuilt; the earlier dependency-installation layer remains
cached. Then change the requirements file:

```bash
printf '\n# Cache demonstration\n' >> "$DEMO_CONTEXT/requirements.txt"
docker build --progress=plain -t layers-cache-demo -f "$DEMO_CONTEXT/layers/Dockerfile" "$DEMO_CONTEXT"
```

Even a comment changes the `COPY requirements.txt .` cache key and causes the
following `pip install` step to rerun. This step may require internet access.
Keep the same terminal open for Exercise 5, which reuses `DEMO_CONTEXT`.

### Exercise 5 -- Why instruction order matters

Create a Dockerfile in that temporary context which copies everything first:

```bash
cat > "$DEMO_CONTEXT/Dockerfile.bad" <<'EOF'
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python", "train.py"]
EOF
docker build --progress=plain -t bad-order -f "$DEMO_CONTEXT/Dockerfile.bad" "$DEMO_CONTEXT"
printf '\n# Another code change\n' >> "$DEMO_CONTEXT/train.py"
docker build --progress=plain -t bad-order -f "$DEMO_CONTEXT/Dockerfile.bad" "$DEMO_CONTEXT"
```

Now `pip install` reruns even though only application code changed. Compare it
with Exercise 4. This is why dependency installation should precede copying
frequently edited code.

Clean up the temporary context and these exercise images:

```bash
docker image rm bad-order layers-cache-demo
rm -r "$DEMO_CONTEXT"
unset DEMO_CONTEXT
```
