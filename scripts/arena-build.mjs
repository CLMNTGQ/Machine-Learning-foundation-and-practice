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
  return [
    {
      id: Number(num),
      seconds: 60 * Number(time),
      prompt: prompt.replaceAll("`", ""),
      lab,
      slide: i + 1,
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
