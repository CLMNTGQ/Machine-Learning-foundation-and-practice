import { execFileSync } from "node:child_process";
import { rmSync } from "node:fs";
const zip = "dist/ML-Arena-classroom.zip";
rmSync(zip, { force: true });
try {
  execFileSync("zip", [
    "-qr",
    zip,
    "ARENA.md",
    "scripts/arena-build.mjs",
    "scripts/arena-server.mjs",
    "src/workshop/arena",
    "src/workshop/machine-learning-slides-v2.md",
    "images/ml/workshop",
    "images/ml/workshop-sequence.svg",
    "images/generic/transitions-chapitre",
    "images/course-access-flight-deck.jpg",
    "dist/machine-learning-v2.html",
  ]);
} catch (error) {
  if (process.env.CI || error.code !== "ENOENT") throw error;
  console.warn("Install zip to export the offline classroom kit.");
}
