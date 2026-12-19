# Container image

The root `Dockerfile` builds the `caliche_server` binary into an image that sets `CALICHE_ENV=production`. In that profile, the process refuses to start until `JWT_ENABLED`, `CALICHE_REQUIRE_AUTH`, `JWT_AUDIENCE`, and `JWT_ISSUER` are set, and it also requires `PLUGIN_HTTP_ALLOWLIST`. The full list of settings is in the [production authentication checklist](production-auth-checklist.md).

Inside the container, the server listens on `0.0.0.0` so that Docker can publish the port. Publish the port on the loopback interface of the host unless the host is meant to be reachable from other machines:

```bash
docker build -t caliche-server .
docker run --rm -p 127.0.0.1:3000:3000 \
  -v caliche-data:/app/data \
  -e JWT_ENABLED=true \
  -e JWT_PUBLIC_KEY="<pem>" \
  -e JWT_AUDIENCE="<audience>" \
  -e JWT_ISSUER="<issuer>" \
  -e CALICHE_REQUIRE_AUTH=true \
  -e PLUGIN_HTTP_ALLOWLIST="<hosts>" \
  caliche-server
```

The image sets `CALICHE_CONFIG_DIR=/app/data`, a directory owned by the unprivileged `appuser`. The server keeps its task ledger (`tasks.db`), `plugins.db`, `mcp.json`, and `server.lock` there. `/app/data` is a volume: mount a named volume or a host directory on it to keep that state when the container is replaced. A host directory must be writable by the container's `appuser`.

Setting `CALICHE_ALLOW_INSECURE_PRODUCTION=1` starts the image without these authentication settings. Use it only for a local test.

`docker-compose.yml` publishes the ports of its development services on `127.0.0.1` only. The development passwords for those services are in `.env.example`, under the `STACK_*` variables. Prometheus reads its basic auth user from `deploy/prometheus-web.yml`, which is not committed: write it with `./caliche stack prometheus-web` before `docker compose up prometheus`. That command needs `htpasswd`.

The `milvus-minio` and `minio` services run as the MinIO image's non-root user, 65532. Earlier versions of this file ran MinIO as root, so the files on existing `milvus-minio-data` and `minio-data` volumes belong to root, and the non-root user cannot write them. Before the first `up` on this file, or after an `up` that left either service unhealthy, give those volumes to that user once. The step finds both volumes by their compose labels, so it also works after `docker compose down`. It changes only file ownership, and it stops on the first error, including when either volume is missing:

```bash
(
  set -e
  project=$(docker compose config | sed -n 's/^name: //p')
  [ -n "$project" ]
  docker compose stop milvus milvus-minio minio
  for name in milvus-minio-data minio-data; do
    volume=$(docker volume ls -q --filter "label=com.docker.compose.project=$project" \
      --filter "label=com.docker.compose.volume=$name")
    if [ -z "$volume" ]; then
      echo "no $name volume for compose project $project" >&2
      exit 1
    fi
    docker run --rm -v "$volume":/data alpine chown -R 65532:65532 /data
  done
  docker compose up -d --wait milvus-minio minio
)
```

Start Milvus again afterwards with `docker compose up -d --wait milvus`. A new stack with empty volumes needs no step.

Milvus supports moving to 2.6 only from 2.5.16 or later. If the Milvus volumes of a stack hold data from an older 2.5 release (the earlier pins were `v2.5.0` here and `v2.5.10` in `dripstone/docker-compose.example.yml`), back up the `milvus-etcd-data`, `milvus-minio-data` and `milvus-data` volumes, then run `v2.5.27` on them once and wait until Milvus is healthy, before the first start of the pinned image:

```bash
printf 'services:\n  milvus:\n    image: milvusdb/milvus:v2.5.27\n' | docker compose -f docker-compose.yml -f - up -d --wait milvus
docker compose up -d --wait milvus
```

Both compose files set `MQ_TYPE: rocksmq`, the message queue that 2.5 standalone uses, because Milvus does not support changing the queue during an upgrade. A new stack with empty volumes can start the pinned image directly.

Starting `v2.6.28` first is a one-way step. In a test on `v2.5.0` data, `v2.6.28` started without an error and read the data, but afterwards `v2.5.27` could no longer load it (`failed to load field data: not supported`). If `v2.6.28` has already run on older data, do not run the `v2.5.27` step: keep `v2.6.28`, or restore the backup and take the step above.
