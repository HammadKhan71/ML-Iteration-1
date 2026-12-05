import { copyFile, mkdir, readFile, writeFile, unlink } from "node:fs/promises";
const result = await Bun.build({
  entrypoints: ["./src/main.jsx"],
  outdir: "./dist",
  target: "browser",
  minify: true,
  define: { "process.env.NODE_ENV": '"production"' },
  naming: { entry: "main.[ext]", asset: "[name].[ext]" },
});
if (!result.success) {
  console.error(result.logs);
  process.exit(1);
}
await mkdir("dist", { recursive: true });
// Remove known stale debug maps; runtime assets are rebuilt below.
for (const name of ["main.js.map", "main.css.map"]) {
  try { await unlink("dist/" + name); } catch (error) { if (error.code !== "ENOENT") throw error; }
}
await copyFile("index.html", "dist/index.html");
let notices = "";
for (const name of ["react", "react-dom", "scheduler", "three"])
  notices +=
    "\n" +
    name +
    "\n" +
    (await readFile("node_modules/" + name + "/LICENSE", "utf8"));
const output = await readFile("dist/main.js", "utf8");
await writeFile(
  "dist/main.js",
  "/*! Third-party MIT notices\n" +
    notices.replaceAll("*/", "* /") +
    "\n*/\n" +
    output,
);
console.log("Built React + Three.js assets locally.");
