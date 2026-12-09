import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { spawnSync } from "node:child_process";

const root = resolve(dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "..");

function findPython() {
  if (process.env.MULENET_PYTHON) return process.env.MULENET_PYTHON;
  for (let dir = root; ; dir = dirname(dir)) {
    for (const rel of [".venv/Scripts/python.exe", ".venv/bin/python"]) {
      if (existsSync(join(dir, rel))) return join(dir, rel);
    }
    if (dirname(dir) === dir) return "python";
  }
}

function run(label, cmd, args, cwd = root) {
  console.log(`\n== ${label}: ${cmd} ${args.join(" ")}`);
  const r = spawnSync(cmd, args, { cwd, stdio: "inherit", shell: process.platform === "win32" });
  if (r.status !== 0) {
    console.error(`FAILED: ${label}`);
    process.exit(1);
  }
}

const py = findPython();
const testDirs = ["ml/post/tests", "ml/early/tests", "app/backend/tests"].filter((d) => existsSync(join(root, d)));
run("python tests", py, ["-m", "pytest", "-q", ...testDirs]);

const fe = join(root, "app/frontend");
if (existsSync(join(fe, "package.json"))) {
  const scripts = JSON.parse(readFileSync(join(fe, "package.json"), "utf8")).scripts ?? {};
  run("npm install", "npm", [existsSync(join(fe, "package-lock.json")) ? "ci" : "install", "--no-audit", "--no-fund"], fe);
  for (const s of ["lint", "typecheck", "test", "build"]) {
    if (scripts[s]) run(`npm ${s}`, "npm", ["run", s], fe);
  }
}
console.log("\nverify: all checks passed");
