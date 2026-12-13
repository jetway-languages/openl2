import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

const siteUrl = (process.env.SITE_URL || 'https://jetway-languages.github.io').replace(/\/+$/, '');
const siteBase = (process.env.SITE_BASE ?? '/openl2').replace(/\/+$/, '');
const ogImageUrl = `${siteUrl}${siteBase}/og-image.png`;

export default defineConfig({
  site: siteUrl,
  base: siteBase || '/',
  integrations: [
    starlight({
      title: 'OpenL2',
      logo: {
        light: './src/assets/openl2-logo-light.svg',
        dark: './src/assets/openl2-logo-dark.svg',
        replacesTitle: true,
      },
      favicon: '/favicon.svg',
      description: 'An open model for language knowledge and curricula — typed language libraries, forkable curricula, and a compiler for second-language learning.',
      head: [
        {
          tag: 'meta',
          attrs: { property: 'og:image', content: ogImageUrl },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:type', content: 'image/png' },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:width', content: '1200' },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:height', content: '630' },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:image:alt',
            content: 'OpenL2 — An open model for language knowledge and curricula',
          },
        },
        {
          tag: 'meta',
          attrs: { name: 'twitter:image', content: ogImageUrl },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'twitter:image:alt',
            content: 'OpenL2 — An open model for language knowledge and curricula',
          },
        },
      ],
      customCss: ['./src/styles/custom.css'],
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/jetway-languages/openl2' },
        { icon: 'discord', label: 'Discord', href: 'https://discord.gg/34jKdMJzcC' },
      ],
      sidebar: [
        {
          label: 'Start Here',
          items: [
            { label: 'Getting Started', slug: 'guides/getting-started' },
            { label: 'Key Concepts', link: '/guides/key-concepts/' },
            { label: 'Design Goals', slug: 'guides/design-goals' },
            { label: 'About & Community', slug: 'about' },
          ],
        },
        {
          label: 'Guides',
          items: [
            { label: 'Adapt a Course', slug: 'guides/adapt-a-course' },
            { label: 'Build Your First Course', slug: 'guides/first-course' },
            { label: 'Analyze Text & Difficulty', slug: 'guides/text-analysis' },
            { label: 'Export & Publish', slug: 'guides/export-and-publish' },
          ],
        },
        {
          label: 'Open Curricula',
          items: [
            { label: 'Curriculum Catalog', link: '/courses/' },
            { label: 'CEFR (6 Languages)', link: '/courses/#cefr' },
            { label: 'HSK (Mandarin)', link: '/sites/courses/hsk/' },
            { label: 'JLPT (Japanese)', link: '/sites/courses/jlpt/' },
            { label: 'Lingua Latina', link: '/sites/courses/latin/' },
          ],
        },
        {
          label: 'Language Libraries',
          collapsed: true,
          items: [
            { label: 'All Libraries', link: '/libraries/' },
            { label: 'English (en)', link: '/sites/libraries/en/' },
            { label: 'German (de)', link: '/sites/libraries/de/' },
            { label: 'Mexican Spanish (es-mx)', link: '/sites/libraries/es-mx/' },
            { label: 'French (fr)', link: '/sites/libraries/fr/' },
            { label: 'Italian (it)', link: '/sites/libraries/it/' },
            { label: 'Dutch (nl-nl)', link: '/sites/libraries/nl-nl/' },
            { label: 'Mandarin Chinese (zh-cn)', link: '/sites/libraries/zh-cn/' },
            { label: 'Japanese (ja-jp)', link: '/sites/libraries/ja-jp/' },
            { label: 'Classical Latin (la)', link: '/sites/libraries/la/' },
          ],
        },
        {
          label: 'Authoring & Quality',
          items: [
            { label: 'Authoring a Course', slug: 'guides/authoring-a-course' },
            { label: 'Choosing Integrative Lessons', slug: 'guides/choosing-integrative-lessons' },
            { label: 'Quality & Review', slug: 'guides/quality-and-review' },
          ],
        },
        {
          label: 'Developers',
          items: [
            { label: 'Integrating OpenL2', slug: 'guides/integrating' },
            { label: 'Learner Modeling & SRS', slug: 'guides/learner-modeling' },
            { label: 'Building Plugins', slug: 'guides/plugins' },
            { label: 'Level Predictor Training', slug: 'guides/level-predictor-training' },
          ],
        },
        {
          label: 'Format Specification',
          items: [
            { label: 'Specification Overview', slug: 'spec/overview' },
            { label: 'Concepts, Skills & Annotations', slug: 'spec/concepts-and-skills' },
            { label: 'Language Library Format', slug: 'spec/library-format' },
            { label: 'Course Format', slug: 'spec/course-format' },
            { label: 'Tasks, Lessons & Exercises', slug: 'spec/tasks-and-lessons' },
            { label: 'Study Interchange Format', slug: 'spec/study-interchange-format' },
          ],
        },
      ],
    }),
  ],
});
