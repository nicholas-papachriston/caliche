// Run a build tool in the version that bun.lock names. Nothing is downloaded:
// `bunx` fetches the newest version when a package is not installed, and a
// bare command can find another version on the PATH.
//
//   node scripts/run-installed.mjs PACKAGE COMMAND [ARGUMENT...]
//
// Runs in the directory with package.json, bun.lock and node_modules.

import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const [name, command, ...args] = process.argv.slice(2);
if (!name || !command) {
  stop("Usage: node scripts/run-installed.mjs PACKAGE COMMAND [ARGUMENT...]");
}

const locked = lockedVersion(readFileSync("bun.lock", "utf8"));
if (!locked) {
  stop(`bun.lock names no version of ${name}.`);
}

const directory = resolve("node_modules", name);
const manifest = join(directory, "package.json");
const installed = existsSync(manifest) ? JSON.parse(readFileSync(manifest, "utf8")) : undefined;
if (installed?.version !== locked) {
  const found = installed ? `version ${installed.version} is` : "it is not";
  stop(
    `The build needs ${name} ${locked} from bun.lock, but ${found} installed. ` +
      "Run `bun install --frozen-lockfile` in caliche_js."
  );
}

const file = typeof installed.bin === "string" ? installed.bin : installed.bin?.[command];
if (!file) {
  stop(`${name} ${locked} has no command ${command}.`);
}

const run = spawnSync(process.execPath, [join(directory, file), ...args], { stdio: "inherit" });
if (run.error) {
  throw run.error;
}
process.exit(run.status ?? 1);

function lockedVersion(lock) {
  const start = `    "${name}": ["${name}@`;
  const line = lock.split("\n").find((entry) => entry.startsWith(start));
  return line?.slice(start.length).split('"', 1)[0];
}

function stop(message) {
  console.error(message);
  process.exit(1);
}
