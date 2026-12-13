import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const websiteRoot = path.resolve(__dirname, '..');
const openl2Root = path.resolve(websiteRoot, '..');
const contentRoot = path.join(websiteRoot, 'src', 'content', 'docs');

const GITHUB_REPO = process.env.OPENL2_GITHUB_REPO || 'jetway-languages/openl2';
const GITHUB_REF = process.env.OPENL2_GITHUB_REF || 'main';
const SITE_BASE = (process.env.SITE_BASE ?? '/openl2').replace(/\/+$/, '');

const DOC_LINK_MAP = new Map([
  ['getting-started.md', '/guides/getting-started/'],
  ['first-course.md', '/guides/first-course/'],
  ['adapt-a-course.md', '/guides/adapt-a-course/'],
  ['design-goals.md', '/guides/design-goals/'],
  ['why-this-model.md', '/guides/design-goals/'],
  ['text-analysis.md', '/guides/text-analysis/'],
  ['export-and-publish.md', '/guides/export-and-publish/'],
  ['learner-modeling.md', '/guides/learner-modeling/'],
  ['authoring-a-course.md', '/guides/authoring-a-course/'],
  ['choosing-integrative-lessons.md', '/guides/choosing-integrative-lessons/'],
  ['quality-and-review.md', '/guides/quality-and-review/'],
  ['integrating.md', '/guides/integrating/'],
  ['plugins.md', '/guides/plugins/'],
  ['level-predictor-training.md', '/guides/level-predictor-training/'],
  ['cefr-level-training.md', '/guides/level-predictor-training/'],
  ['../spec/overview.md', '/spec/overview/'],
  ['../spec/model.md', '/spec/course-format/'],
  ['../spec/course-format.md', '/spec/course-format/'],
  ['../spec/library-format.md', '/spec/library-format/'],
  ['../spec/concepts-and-skills.md', '/spec/concepts-and-skills/'],
  ['../spec/tasks-and-lessons.md', '/spec/tasks-and-lessons/'],
  ['../spec/study-interchange-format.md', '/spec/study-interchange-format/'],
  ['overview.md', '/spec/overview/'],
  ['model.md', '/spec/course-format/'],
  ['course-format.md', '/spec/course-format/'],
  ['library-format.md', '/spec/library-format/'],
  ['concepts-and-skills.md', '/spec/concepts-and-skills/'],
  ['tasks-and-lessons.md', '/spec/tasks-and-lessons/'],
  ['study-interchange-format.md', '/spec/study-interchange-format/'],
]);

function rewriteLinks(markdown) {
  return markdown.replace(/\]\(([^)#]+)(#[^)]+)?\)/g, (match, target, hash = '') => {
    const mapped = DOC_LINK_MAP.get(target);
    if (mapped) {
      return `](${SITE_BASE}${mapped}${hash})`;
    }
    if (target.startsWith('/sites/')) {
      return `](${SITE_BASE}${target}${hash})`;
    }
    if (/^\.\.\/(courses|libraries|src|scripts)\//.test(target)) {
      const rel = target.replace(/^\.\.\//, '');
      const kind = rel.includes('.') && !rel.endsWith('/') ? 'blob' : 'tree';
      return `](https://github.com/${GITHUB_REPO}/${kind}/${GITHUB_REF}/${rel}${hash})`;
    }
    return match;
  });
}

function syncMarkdownDir(srcDir, destDir) {
  fs.rmSync(destDir, { recursive: true, force: true });
  fs.mkdirSync(destDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir)) {
    if (!entry.endsWith('.md')) continue;
    const raw = fs.readFileSync(path.join(srcDir, entry), 'utf8');
    const headingMatch = raw.match(/^#\s+(.+)\n+/);
    const title = headingMatch ? headingMatch[1].trim() : entry.replace(/\.md$/, '');
    const body = headingMatch ? raw.slice(headingMatch[0].length) : raw;
    const out = `---\ntitle: ${JSON.stringify(title)}\n---\n\n${rewriteLinks(body)}`;
    fs.writeFileSync(path.join(destDir, entry), out, 'utf8');
  }
}

fs.rmSync(path.join(contentRoot, 'courses'), { recursive: true, force: true });
syncMarkdownDir(path.join(openl2Root, 'docs'), path.join(contentRoot, 'guides'));
syncMarkdownDir(path.join(openl2Root, 'spec'), path.join(contentRoot, 'spec'));
console.log('Synced docs/ and spec/.');
