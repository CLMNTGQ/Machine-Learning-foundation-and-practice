import { readFileSync, writeFileSync, accessSync, mkdirSync } from 'node:fs';

const read = path => readFileSync(path, 'utf8');
const escape = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const [, front, ...slides] = read('src/workshop/machine-learning-slides-v2.md').split(/^---\s*$/m);
const theme = read('deftech3.css') + '\n' + front.split('style: |')[1];
const options = [];

// Render the workshop's fixed Markdown layout with a chapter menu and timer.
const content = slides.map((slide, index) => {
  const n = index + 1;
  const [, picture, badge, heading, body, prompt, link] = slide.trim().split(/\n\s*\n/);
  const image = picture.match(/^!\[.*?\]\((images\/[^)]+)\)$/)?.[1];
  const timing = badge.match(/^\*\*(\d+)\s+\/\s+([A-Z ]+?)\s+·\s+(\d+) min/);
  if (!image || !timing || !heading.startsWith('## ') || !prompt.startsWith('> ')) {
    throw Error('Invalid workshop slide ' + n);
  }
  accessSync(image);
  const [, chapter, activity, minutes] = timing;
  const title = escape(heading.slice(3));
  if (['WORKSHOP', 'RESTART', 'PREDICT', 'EXIT TICKET'].includes(activity)) {
    options.push(`<option value="${n}">${chapter} · ${title}</option>`);
  }
  let action = '';
  if (link) {
    const [, label, href] = link.match(/^\[(.+?)\]\((https:\/\/.+)\)$/);
    action = `<a target="_blank" rel="noopener" href="${escape(href)}">${escape(label)} ↗</a>`;
  }
  return `<section hidden class="concept image-right" data-time="${minutes}"
    data-marpit-pagination="${n}" data-marpit-pagination-total="${slides.length}">
    <header>Machine Learning — Foundations and Practice</header>
    <p><img alt="" src="${escape(image)}"></p>
    <aside>${escape(badge.slice(2,-2))}</aside>
    <h2>${title}</h2><article>${escape(body)}</article>
    <div>${escape(prompt.slice(2))}</div>${action}
    <footer>43.1240° N · 5.9280° E</footer>
  </section>`;
});
const output = read('src/workshop/template.html')
  .replace('{{theme}}', () => theme)
  .replace('{{slides}}', () => content.join('\n'))
  .replace('{{options}}', () => options.join('\n'));
mkdirSync('dist', { recursive: true });
writeFileSync('dist/machine-learning-v2.html', output);
console.log('Generated workshop slides:', slides.length);
