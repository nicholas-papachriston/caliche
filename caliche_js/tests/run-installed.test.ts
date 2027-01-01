import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";

const packageDir = resolve(import.meta.dir, "..");

/** The npm registry is a closed port, so nothing can be downloaded here. */
const NO_REGISTRY = "http://127.0.0.1:9";

/** Prints its arguments and ends with code 7. */
const STAND_IN = "console.log(JSON.stringify(process.argv.slice(2)));\nprocess.exit(7);\n";

let checkout: string;

beforeEach(() => {
  checkout = mkdtempSync(join(tmpdir(), "caliche-js-tools-"));
  mkdirSync(join(checkout, "scripts"));
  for (const file of ["package.json", "bun.lock", "scripts/run-installed.mjs"]) {
    copyFileSync(join(packageDir, file), join(checkout, file));
  }
});

afterEach(() => {
  rmSync(checkout, { recursive: true, force: true });
});

function write(file: string, text: string): void {
  mkdirSync(dirname(join(checkout, file)), { recursive: true });
  writeFileSync(join(checkout, file), text);
}

function installCompiler(version: string): void {
  const bin = { tsc: "./bin/tsc" };
  write("node_modules/typescript/package.json", JSON.stringify({ version, bin }));
  write("node_modules/typescript/bin/tsc", STAND_IN);
}

function runScript(script: string) {
  const run = Bun.spawnSync([process.execPath, "run", script], {
    cwd: checkout,
    env: {
      ...process.env,
      BUN_CONFIG_REGISTRY: NO_REGISTRY,
      BUN_INSTALL_CACHE_DIR: join(checkout, "empty-cache"),
    },
  });
  return { code: run.exitCode, out: run.stdout.toString(), err: run.stderr.toString() };
}

describe("a build script without the installed packages", () => {
  test.each([
    ["build:debug", "@napi-rs/cli 3.5.1"],
    ["build:release", "@napi-rs/cli 3.5.1"],
    ["build:ts", "typescript 5.9.3"],
    ["typecheck", "typescript 5.9.3"],
    ["watch", "typescript 5.9.3"],
    ["test:types", "tsd 0.33.0"],
  ])("%s stops and names %s", (script, tool) => {
    const { code, err } = runScript(script);
    expect(err).toContain(
      `The build needs ${tool} from bun.lock, but it is not installed. ` +
        "Run `bun install --frozen-lockfile` in caliche_js."
    );
    expect(code).toBe(1);
  });
});

test("another installed version is not used", () => {
  installCompiler("6.0.2");
  const { code, out, err } = runScript("build:ts");
  expect(err).toContain(
    "The build needs typescript 5.9.3 from bun.lock, but version 6.0.2 is installed."
  );
  expect(out).toBe("");
  expect(code).toBe(1);
});

test("the locked version gets the arguments, and its exit code is kept", () => {
  installCompiler("5.9.3");
  const { code, out } = runScript("typecheck");
  expect(out).toBe('["--noEmit","-p","tsconfig.build.json"]\n');
  expect(code).toBe(7);
});
