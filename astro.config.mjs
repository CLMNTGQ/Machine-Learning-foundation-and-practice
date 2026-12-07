import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import mermaid from 'astro-mermaid';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://clmntgq.github.io',
  base: '/Machine-Learning-foundation-and-practice',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    mermaid({ theme: 'forest', autoTheme: true, enableLog: false }),
    starlight({
      title: "Machine Learning: Foundations and Practice",
      customCss: [
        'katex/dist/katex.min.css',
        '@fontsource/inter/latin-400.css',
        '@fontsource/inter/latin-600.css',
        '@fontsource/inter/latin-700.css',
        '@fontsource/ibm-plex-mono/latin-400.css',
        './src/styles/deftech-starlight.css',
      ],
      components: {
        Footer: './src/components/DeftechFooter.astro',
        PageTitle: './src/components/CoursePageTitle.astro',
      },
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/CLMNTGQ/Machine-Learning-foundation-and-practice' },
      ],
      sidebar: [
        { label: 'Overview', slug: '' },
        { label: 'Full course', slug: 'course' },
        { label: 'Hands-on Labs', slug: 'labs' },
        { label: 'Presentation', link: 'https://clmntgq.github.io/Machine-Learning-foundation-and-practice/machine-learning.html' },
      ],
    }),
  ],
});
