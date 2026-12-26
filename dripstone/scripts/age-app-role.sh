#!/usr/bin/env bash
# Create or update the login role the application uses for Apache AGE.
#
# The role is not a superuser. It may use AGE, read the graph and label lists,
# create graphs in the database and own the graphs it works on, and nothing
# else on the server.
#
# The AGE image runs this file once, from /docker-entrypoint-initdb.d, when it
# creates a new data directory. For a data directory that already exists, run
# it by hand; name each existing graph to hand it to the role:
#
#   docker compose exec age-db bash /docker-entrypoint-initdb.d/10-age-app-role.sh <graph>...
#
# It is safe to run again: each step leaves the same end state.
#
# Environment (set by the compose file):
#   POSTGRES_USER, POSTGRES_DB  the superuser and database of the AGE image
#   AGE_APP_USER                the role to create (default caliche_graph)
#   AGE_APP_PASSWORD            its password (required)
set -euo pipefail

app_user="${AGE_APP_USER:-caliche_graph}"
: "${AGE_APP_PASSWORD:?set AGE_APP_PASSWORD to the password for ${app_user}}"

run_psql() {
	psql -v ON_ERROR_STOP=1 --no-psqlrc --username "${POSTGRES_USER}" --dbname "${POSTGRES_DB}" "$@"
}

run_psql -v app_user="${app_user}" -v app_password="${AGE_APP_PASSWORD}" <<'SQL'
CREATE EXTENSION IF NOT EXISTS age;
SELECT format('CREATE ROLE %I LOGIN', :'app_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'app_user')
\gexec
SELECT format(
  'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS PASSWORD %L',
  :'app_user', :'app_password')
\gexec
SELECT format('GRANT CONNECT, CREATE ON DATABASE %I TO %I', current_database(), :'app_user')
\gexec
SELECT format('GRANT USAGE ON SCHEMA ag_catalog TO %I', :'app_user')
\gexec
-- The backend looks up its graph and lists labels for the schema.
SELECT format('GRANT SELECT ON ag_catalog.ag_graph, ag_catalog.ag_label TO %I', :'app_user')
\gexec
SQL

for graph in "$@"; do
	run_psql -v app_user="${app_user}" -v graph="${graph}" <<'SQL'
SELECT format('ALTER SCHEMA %I OWNER TO %I', n.nspname, :'app_user')
FROM ag_catalog.ag_graph g JOIN pg_namespace n ON n.oid = g.namespace
WHERE g.name = :'graph'
\gexec
SELECT format('ALTER TABLE %I.%I OWNER TO %I', n.nspname, c.relname, :'app_user')
FROM ag_catalog.ag_graph g
JOIN pg_namespace n ON n.oid = g.namespace
JOIN pg_class c ON c.relnamespace = n.oid
WHERE g.name = :'graph' AND c.relkind IN ('r', 'p')
\gexec
-- A sequence that a table owns moved with it; hand over the others.
SELECT format('ALTER SEQUENCE %I.%I OWNER TO %I', n.nspname, c.relname, :'app_user')
FROM ag_catalog.ag_graph g
JOIN pg_namespace n ON n.oid = g.namespace
JOIN pg_class c ON c.relnamespace = n.oid
WHERE g.name = :'graph' AND c.relkind = 'S'
  AND c.relowner <> (SELECT oid FROM pg_roles WHERE rolname = :'app_user')
\gexec
SELECT CASE WHEN EXISTS (SELECT 1 FROM ag_catalog.ag_graph WHERE name = :'graph')
  THEN format('graph %s now belongs to %s', :'graph', :'app_user')
  ELSE format('no graph named %s; nothing changed for it', :'graph') END AS result
SQL
done
