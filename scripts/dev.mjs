import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const frontend = join(root, "app", "frontend");
const next = join(frontend, "node_modules", "next", "dist", "bin", "next");
const windows = process.platform === "win32";
const venvPython = windows ? "Scripts/python.exe" : "bin/python";
const localPython = [join(root, ".venv", venvPython), join(root, "..", "MuleNet", ".venv", venvPython)];
const python = process.env.MULENET_PYTHON || localPython.find(existsSync) || (windows ? "python" : "python3");

if (!existsSync(next)) {
  console.error("Install frontend dependencies with npm ci --prefix app/frontend.");
  process.exit(1);
}

const children = new Set();
let stopping = false;

function stop(code) {
  if (stopping) return;
  stopping = true;
  process.exitCode = code;
  for (const child of children) {
    if (!child.pid) continue;
    if (windows) {
      spawnSync("taskkill.exe", ["/pid", String(child.pid), "/t", "/f"], { windowsHide: true });
    } else {
      child.kill("SIGTERM");
    }
  }
}

function start(name, command, args, cwd, env) {
  const child = spawn(command, args, { cwd, env, stdio: "inherit" });
  children.add(child);
  child.once("error", (error) => {
    children.delete(child);
    console.error(`${name} failed to start: ${error.message}`);
    stop(1);
  });
  child.once("exit", (code, signal) => {
    children.delete(child);
    if (stopping) return;
    console.error(`${name} exited (${signal ?? code}). Stopping both servers.`);
    stop(code || 1);
  });
}

process.once("SIGINT", () => stop(0));
process.once("SIGTERM", () => stop(0));

const env = { ...process.env, NEXT_PUBLIC_API_BASE: "http://127.0.0.1:8000" };
start("Backend", python, ["-m", "uvicorn", "app.backend.main:app", "--port", "8000"], root, env);
start("Frontend", process.execPath, [next, "dev", "-H", "localhost", "-p", "3000"], frontend, env);
