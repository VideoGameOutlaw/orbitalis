// Compiles the TypeScript modules and assembles dist/ with the static files. No bundler.
import { cpSync, mkdirSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const require = createRequire(import.meta.url);
const tsc = join(dirname(require.resolve("typescript/package.json")), "bin", "tsc");
rmSync("dist", { recursive: true, force: true });
mkdirSync("dist");
const r = spawnSync(process.execPath, [tsc, "-p", "tsconfig.json"], { stdio: "inherit" });
if (r.status !== 0) process.exit(1);
for (const f of ["index.html", "style.css", "favicon.svg"]) cpSync(f, join("dist", f));
