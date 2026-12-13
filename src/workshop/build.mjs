import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';

const read = path => readFileSync(path, 'utf8');
const source = 'src/workshop/machine-learning-slides-v2.md';
const output = 'dist/machine-learning-v2.html';
mkdirSync('dist', { recursive: true });

// Use the same Marp version, theme and default player as the original deck.
execFileSync('npx', ['--yes', '@marp-team/marp-cli@4.4.0', '--html',
  '--theme-set', 'deftech3.css', '--output', output, '--', source],
  { stdio: 'inherit' });

const html = read(output);
const durations = read(source).split(/^---\s*$/m).slice(2).map(slide => {
  if (/_class: (transition-chapitre|full-width)\s*-->/.test(slide)) return 0;
  const minutes = slide.match(/·\s+(\d+) min/);
  if (!minutes) throw Error('Missing activity duration: ' + slide.slice(0, 120));
  return Number(minutes[1]) * 60;
});
if ((html.match(/<svg data-marpit-svg=/g) || []).length !== durations.length ||
    !html.includes('bespoke-marp-osc') || !html.includes('</body>')) {
  throw Error('Unexpected Marp player markup or slide count');
}
const timer = read('src/workshop/template.html').replace('{{seconds}}', JSON.stringify(durations));
writeFileSync(output, html.replace('</body>', () => timer + '</body>'));
console.log('Workshop slides including chapter covers:', durations.length);
await import("../../scripts/arena-build.mjs");
await import('../../scripts/arena-kit.mjs');
