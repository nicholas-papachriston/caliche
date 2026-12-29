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

Redis keeps its keys on the `redis-data` named volume, so they outlive `down`. Earlier versions of this file ran it as `redis`, with its keys on an unnamed volume that `down` leaves behind. The service is now `redis-db`, so a plain `up` on this file leaves the old `redis` container in place as an orphan, with its keys. Until the move, that `up` cannot start `redis-db`, because the old container still holds port 6379 (`port is already allocated`), and the old container keeps serving its keys.

**If you need the existing keys, you must move them once.** If not, remove the old container with `docker rm -fv` and its ID.

**Before the move, do not run any of these: each deletes the old container, and its keys then stay only on an unnamed volume that `docker volume prune` deletes.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests `--remove-orphans` when it sees the old container; ignore that until the move is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move stops the old Redis, which saves its keys, copies the saved file to `redis-dump.rdb`, which is also the backup, and puts it on the new volume while the new Redis is stopped. If the new volume already holds keys, it copies nothing and leaves the new Redis stopped. The old container keeps the old keys in every case. If the move fails, run it again before any `up`. `docker start` with the old container brings the old service back ([connect it first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose "$@"; }
  compose up --no-start redis-db
  new=$(compose ps -aq redis-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=redis)
  [ -n "$old" ] || { echo "no old redis container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  compose stop redis-db
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c '
    [ ! -e /data/dump.rdb ] ||
      redis-check-rdb /data/dump.rdb | grep -qxF "[info] 0 keys read"' || {
    echo "the new volume holds keys or cannot be read, so this run moved nothing" >&2; exit 1; }
  docker stop -t 120 "$old"
  [ "$(docker inspect -f '{{.State.ExitCode}}' "$old")" = 0 ] || {
    echo "the old Redis did not save at its last stop: docker start $old, then run this again" >&2
    exit 1; }
  docker cp "$old":/data/dump.rdb redis-dump.rdb
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c '
    set -e
    cat > /data/restore.rdb
    redis-check-rdb /data/restore.rdb
    mv /data/restore.rdb /data/dump.rdb' < redis-dump.rdb
  compose up -d --wait --force-recreate redis-db
  echo "When Redis serves the old keys, remove the old container: docker rm -v $old"
)
```

Once Redis serves the old keys again, remove the old container with the `docker rm` command that the move prints. `--remove-orphans` would also delete the old container of any other service that is not moved yet.

**If the move says that the new volume holds keys**, an earlier run may have finished, or the new Redis was already in use. The old container still has all the old keys. Start the new Redis and look (`docker ps -a` shows the ID of the old container):

```bash
docker stop OLD_CONTAINER
COMPOSE_REMOVE_ORPHANS=0 docker compose up -d --wait --force-recreate redis-db
```

If the old keys are there, the move is done. Otherwise decide which keys to keep. To go on with the new ones, leave it as it is. To read the old ones, run `docker compose stop redis-db` and `docker start` with the old container: it serves them on the same port. **Do not remove the old container until you have copied what you need.**

Valkey, Jaeger and the Redis Sentinel and Cluster services have no named volume, so they start empty after `down`. Do not keep anything there that you cannot make again, such as durable event streams; use `redis-db` for that. The three `redis-sentinel-1` to `-3` services do not work yet: Sentinel waits for a newer Redis release. They are behind the `sentinel` profile, so a plain `up` no longer starts them. If an earlier `up` did, remove them with `docker compose --profile sentinel rm -sf redis-sentinel-1 redis-sentinel-2 redis-sentinel-3`.

PostgreSQL, Apache AGE and Neo4j keep their data on the `postgres-data`, `age-data` and `neo4j-data` named volumes. Earlier versions of this file ran them as `postgres`, `age` and `neo4j`, each on an unnamed volume. The services are now `postgres-db`, `age-db` and `neo4j-db`, so a plain `up` on this file leaves the old containers in place as orphans, with their data. Until the move, that `up` cannot start the new services, because the old containers still hold their ports (`port is already allocated`).

**Your data may look lost after an earlier `down`. It is not:** `down` keeps the unnamed volume, but the next `up` starts with a new, empty one.

**Until you have your data, do not delete volumes.** These commands delete unnamed ones: `docker volume prune`, `docker system prune --volumes`, `down -v`, and `docker rm -v`.

**You must move existing data once**, one service at a time. Set `service` at the top of the block to `postgres`, `age` or `neo4j`, and leave `source` empty to take the data of the old container. The move saves the data to a tar file, which is also the backup, and puts it on the new volume while the service is stopped. It only reads the old volume. If the new volume already holds data, it stops and changes nothing. If the move fails, run it again before any `up`. If you started the new service after a failed move, copy the data that it stored since before you run the move again: the move deletes it.

```bash
(
  set -e
  service=postgres
  source=
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose "$@"; }
  case $service in
    postgres | age) data=/var/lib/postgresql/data main=PG_VERSION ;;
    neo4j) data=/data main=databases/system ;;
    *) echo "unknown service $service" >&2; exit 1 ;;
  esac
  volume_at() {
    docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$data\"}}{{.Name}}{{end}}{{end}}" "$1"
  }
  compose up --no-start "$service-db"
  new=$(compose ps -aq "$service-db")
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter "label=com.docker.compose.service=$service")
  if [ -z "$source" ]; then
    [ -n "$old" ] || { echo "no old $service container in project $project" >&2; exit 1; }
    source=$(volume_at "$old")
  fi
  docker volume inspect "$source" > /dev/null
  volume=$(volume_at "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ -e /new/.moving ] || [ ! -e "/new/$1" ] || {
      echo "the new volume already holds data, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/new --entrypoint sh "$image" -c "$check" sh "$main"
  docker run --rm -v "$source":/old:ro --entrypoint sh "$image" -c '
    [ -e "/old/$1" ] || { echo "the old volume holds no data of this service" >&2; exit 1; }
    [ "$1" != PG_VERSION ] || [ "$(cat /old/PG_VERSION)" = "$PG_MAJOR" ] || {
      echo "the old volume is of PostgreSQL $(cat /old/PG_VERSION), not $PG_MAJOR" >&2; exit 1; }
  ' sh "$main"
  compose stop "$service-db"
  [ -z "$old" ] || docker stop -t 120 "$old"
  [ -z "$(docker ps -q --filter "volume=$source")" ] || {
    echo "a running container still uses $source" >&2; exit 1; }
  docker run --rm -v "$source":/old:ro --entrypoint tar "$image" -C /old -c . > "$service-data.tar"
  docker run --rm -i -v "$volume":/new --entrypoint sh "$image" -c "$check"'
    set -e
    cd /new
    touch .moving
    find . -mindepth 1 -maxdepth 1 ! -name .moving -exec rm -rf {} +
    tar -x -p
    rm .moving' sh "$main" < "$service-data.tar"
  compose up -d --wait --force-recreate "$service-db"
  echo "The old data is still on the volume $source"
  [ -z "$old" ] || echo "When $service serves the old data, remove the old container: docker rm $old"
)
```

Once the service has your data, remove the old container with the `docker rm` command that the move prints. Without `-v` it keeps the old volume, which you can delete later by its name. The tar file holds everything in the database, so delete it when you no longer need it as a backup.

**To find data that an earlier `down` left behind**, list the volumes that no container uses and that hold a PostgreSQL or Neo4j database. The command only reads them, and it also lists volumes of other projects:

```bash
for volume in $(docker volume ls -q --filter dangling=true); do
  docker run --rm -v "$volume":/old:ro alpine sh -c '
    if [ -e /old/global/pg_control ]; then
      kind="PostgreSQL $(cat /old/PG_VERSION)"
      for name in embeddings age; do
        if grep -qa "$name" /old/global/1262; then kind="$kind, database $name"; fi
      done
    elif [ -e /old/databases/system ]; then
      kind=Neo4j
    else
      exit 0
    fi
    last=$(find /old -type f -exec stat -c %Y {} + | sort -n | tail -1)
    echo "$1  $kind, $(du -sh /old | cut -f1), last written $(date -d "@$last" "+%F %R")"
  ' sh "$volume"
done
```

`embeddings` is the database of `postgres`, and `age` is the database of `age`. The size and the time of the last write help to tell your data from a new, empty database. To take one over, run the move with `source` set to its name. If the wrong data appears, or if the move says that the new volume already holds data that you do not need, delete the new volume and run the move with another `source`: `docker compose rm -sf postgres-db`, then `docker volume rm` with the name of the `postgres-data` volume from `docker volume ls`.

If you need both the old and the new data, keep both volumes and start a second PostgreSQL on the old one. It listens on port 5499, and `pg_dump` can copy from it. Use the image of the service that wrote the volume:

```bash
docker run -d --name old-postgres -p 127.0.0.1:5499:5432 \
  -v OLD_VOLUME:/var/lib/postgresql/data IMAGE
```

Qdrant keeps its collections on the `qdrant-data` named volume. Earlier versions of this file ran it as `qdrant`, with its collections in `/qdrant/storage` inside the container and no volume. The service is now `qdrant-db`, so a plain `up` on this file leaves the old `qdrant` container in place as an orphan, with its collections. Until the move, that `up` cannot start `qdrant-db`, because the old container still holds port 6333 (`port is already allocated`), and the old container keeps serving its collections.

**You must move existing collections once.**

**Before the move, do not run any of these: each deletes the old container and its collections.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests `--remove-orphans` when it sees the old container; ignore that until the move is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move saves the old collections to a tar file, which is also the backup, and restores them into the new volume while Qdrant is stopped. If the new volume already holds collections, it stops and changes nothing. The old container keeps the old collections in every case. If the move fails, run it again before any `up`. `docker start` with the old container brings the old service back ([connect it first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose "$@"; }
  compose up --no-start qdrant-db
  new=$(compose ps -aq qdrant-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=qdrant)
  [ -n "$old" ] || { echo "no old qdrant container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ -z "$(ls -A /data/collections 2>/dev/null)" ] || {
      echo "the new volume already holds collections, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c "$check"
  compose stop qdrant-db
  docker stop "$old"
  docker cp "$old":/qdrant/storage - > qdrant-data.tar
  tar -tf qdrant-data.tar | grep -qv '/$'
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c "$check"'
    set -e
    cd /data
    rm -rf .restore
    mkdir .restore
    tar -x -C .restore --strip-components=1
    find . -mindepth 1 -maxdepth 1 ! -name .restore -exec rm -rf {} +
    find .restore -mindepth 1 -maxdepth 1 ! -name collections -exec mv {} . \;
    mv .restore/collections .
    rmdir .restore' < qdrant-data.tar
  compose up -d --wait --force-recreate qdrant-db
  echo "When Qdrant serves the old collections, remove the old container: docker rm $old"
)
```

Once Qdrant serves the old collections again, remove the old container with the `docker rm` command that the move prints. `--remove-orphans` would also delete the old container of any other service that is not moved yet.

Snapshots that you made yourself are not moved. The old container keeps them in `/qdrant/snapshots`, and `docker rm` deletes them; copy them out first with `docker cp` if you need them. Caliche makes none.

**If the move says that the new volume already holds collections**, the old container still has all the old ones. Stop it with `docker stop`, start the new service with the first command below, and list its collections. The move puts all collections in place in one step, so if an earlier run was interrupted after that step, they are all there and the move is done. Otherwise the volume was already in use: serve the old collections on another port from a copy of the old container (`docker ps -a` shows its ID), and copy each one as a snapshot. `KEY` is the API key from the compose file, and the first `curl` prints the snapshot's name.

**The upload replaces a collection with the same name.** If the new service does not have the collection, use its old name as `NEW_NAME`. If both have it, for example because Caliche created it again, use a name that is not taken, and then decide which points to keep. **Do not remove the old container until every collection is copied and checked, and you have decided about each name that both have.**

```bash
COMPOSE_REMOVE_ORPHANS=0 docker compose up -d --wait --force-recreate qdrant-db
docker commit OLD_CONTAINER old-qdrant
docker run -d --name old-qdrant --label com.docker.compose.project=old-copy \
  -p 127.0.0.1:6343:6333 old-qdrant

# for each collection:
curl --fail-with-body -H "api-key: $KEY" -X POST \
  http://127.0.0.1:6343/collections/NAME/snapshots
curl --fail-with-body -H "api-key: $KEY" -o NAME.snapshot \
  http://127.0.0.1:6343/collections/NAME/snapshots/SNAPSHOT
curl --fail-with-body -H "api-key: $KEY" -F snapshot=@NAME.snapshot \
  "http://127.0.0.1:6333/collections/NEW_NAME/snapshots/upload?priority=snapshot"

# both counts must be the same:
curl --fail-with-body -H "api-key: $KEY" --json '{"exact": true}' \
  http://127.0.0.1:6343/collections/NAME/points/count
curl --fail-with-body -H "api-key: $KEY" --json '{"exact": true}' \
  http://127.0.0.1:6333/collections/NEW_NAME/points/count

# when every copy is checked:
docker rm -f old-qdrant
docker rmi old-qdrant
```

Qdrant 1.21 opens collections that 1.20.4 wrote and does not rebuild their indexes when it starts. 1.20.4 also opens collections that 1.21 created or changed. An index that 1.21 builds later uses its new default method for segments of 30,000 points or more. To keep the earlier method for a collection, set `hnsw_config.indexing_algorithm` to `hnsw` on it.

**Chroma: copy your store before the first start of Chroma 1.5. There is no way back.** Chroma 1.5 changes a store that 1.0.15 wrote when it opens it, and 1.0.15 does not start on the changed store. The move below makes that copy first, as `chroma-data.tar`. If you keep the store on a volume of your own, copy it while Chroma is stopped. The vectors stay as they are, so nothing is embedded again.

Chroma keeps its collections on the `chroma-data` named volume. Earlier versions of this file ran it as `chroma`, with its collections in `/data` inside the container and no volume. The service is now `chroma-db`, so a plain `up` on this file leaves the old `chroma` container in place as an orphan, with its collections. Until the move, that `up` cannot start `chroma-db`, because the old container still holds port 8000 (`port is already allocated`), and the old container keeps serving its collections.

**You must move existing collections once.**

**Before the move, do not run any of these: each deletes the old container and its collections.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests `--remove-orphans` when it sees the old container; ignore that until the move is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move saves the old store to `chroma-data.tar`, which is also the backup, and puts it on the new volume while Chroma is stopped. If the new volume already holds a store, it stops and changes nothing. The old container keeps the old collections in every case. If the move fails, run it again before any `up`. `docker start` with the old container brings the old service back ([connect it first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose "$@"; }
  compose up --no-start chroma-db
  new=$(compose ps -aq chroma-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=chroma)
  [ -n "$old" ] || { echo "no old chroma container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ ! -e /data/chroma.sqlite3 ] || {
      echo "the new volume already holds a store, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c "$check"
  compose stop chroma-db
  docker stop "$old"
  docker cp "$old":/data - > chroma-data.tar
  tar -tf chroma-data.tar | grep -qxF data/chroma.sqlite3
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c "$check"'
    set -e
    cd /data
    rm -rf .restore
    mkdir .restore
    tar -x -C .restore --strip-components=1
    find . -mindepth 1 -maxdepth 1 ! -name .restore -exec rm -rf {} +
    find .restore -mindepth 1 -maxdepth 1 ! -name chroma.sqlite3 -exec mv {} . \;
    mv .restore/chroma.sqlite3 .
    rmdir .restore' < chroma-data.tar
  compose up -d --wait --force-recreate chroma-db
  echo "When Chroma serves the old collections, remove the old container: docker rm $old"
)
```

Once Chroma serves the old collections again, remove the old container with the `docker rm` command that the move prints. `--remove-orphans` would also delete the old container of any other service that is not moved yet.

**If the move says that the new volume already holds a store**, an earlier run may have finished, or the new Chroma was already in use. The old container still has all the old collections. Start the new Chroma and list its collections (`docker ps -a` shows the ID of the old container):

```bash
docker stop OLD_CONTAINER
COMPOSE_REMOVE_ORPHANS=0 docker compose up -d --wait --force-recreate chroma-db
curl --fail-with-body http://127.0.0.1:8000/api/v2/tenants/default_tenant/databases/default_database/collections
```

If the old collections are there, the move is done. If the list is empty (`[]`), delete the new, empty volume and run the move again: `docker compose rm -sf chroma-db`, then `docker volume rm` with the name of the `chroma-data` volume from `docker volume ls`. Otherwise both hold collections: keep both, and ingest the documents that are missing in the new one again. **Do not remove the old container until you have everything you need from it.**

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

## Old containers after a `down`

`down` deletes the network of the project. After it, `docker start` with an old container fails with `network ... not found`. The data is still in the container. These commands make the network again and start the old container in place of the new service. Set `old` to the ID of the old container, from `docker ps -a`, and `service` to the new service, for example `qdrant-db`:

```bash
old=
service=
docker compose up --no-start "$service"
docker compose stop "$service"
for network in $(docker inspect -f '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}' "$old"); do
  docker network connect "$network" "$old"
done
docker start "$old"
```
