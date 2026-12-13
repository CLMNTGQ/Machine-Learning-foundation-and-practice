import { createHash } from "node:crypto";
import { readFileSync, writeFileSync, cpSync } from "node:fs";
const slides = readFileSync(
  "src/workshop/machine-learning-slides-v2.md",
  "utf8",
)
  .split(/^---\s*$/m)
  .slice(2);
const rounds = slides.flatMap((slide, i) => {
  if (!slide.includes("/   CHALLENGE ")) return [];
  const [, num, time] = slide.match(/\*\*(\d+) +\/ +CHALLENGE +· +(\d+) min/);
  const [, prompt] = slide.match(/## [^\n]+\n\n([^\n]+)/);
  const [, lab] = slide.match(/\[Lab \d+\]\(([^)]+)\)/);
  if (!slide.includes("arena/?chapter=" + Number(num) + ")"))
    throw Error("Arena mismatch " + num);
  const activity = (name) =>
    slides.findIndex((s) => s.includes(num + "   /   " + name + " "));
  const predict = activity("PREDICT"),
    debrief = activity("DEBRIEF");
  const question = (index) =>
    slides[index].match(/## [^\n]+\n\n([^\n]+)/)[1].replaceAll("`", "");
  if (!(predict >= 0 && predict < i && debrief > i))
    throw Error("Invalid sequence " + num);
  return [
    {
      id: Number(num),
      chapter: slides
        .slice(0, i + 1)
        .reverse()
        .find((s) => s.includes("header: '[" + Number(num) + "]"))
        .match(/header: '\[\d+\] — ([^']+)'/)[1],
      seconds: 60 * Number(time),
      prompt: prompt.replaceAll("`", ""),
      lab,
      slide: i + 1,
      predict: question(predict),
      debrief: question(debrief),
      predictSlide: predict + 1,
      debriefSlide: debrief + 1,
    },
  ];
});
if (rounds.length !== 12 || rounds.some((r, i) => r.id !== i + 1))
  throw Error("Expected 12 ordered challenges");
cpSync("src/workshop/arena", "dist/arena", { recursive: true });
writeFileSync(
  "dist/arena/rounds.js",
  "globalThis.rounds=" + JSON.stringify(rounds, null, 2) + ";\n",
);

// Prevent a cached classroom client or stylesheet from mixing two UI versions.
const page = "dist/arena/index.html";
const html = readFileSync(page, "utf8").replace(
  /(src|href)="([a-z0-9.-]+\.(?:js|css))"/g,
  (_, attr, file) => {
    const digest = createHash("sha256")
      .update(readFileSync("dist/arena/" + file))
      .digest("hex")
      .slice(0, 12);
    return `${attr}="${file}?v=${digest}"`;
  },
);
writeFileSync(page, html);
