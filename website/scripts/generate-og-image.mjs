import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outPath = path.resolve(__dirname, '../public/og-image.png');

const pills = [
  { label: 'CEFR · HSK · JLPT', width: 204 },
  { label: '9 Language Libraries', width: 224 },
  { label: 'Compiler &amp; MCP', width: 184 },
  { label: 'CC BY-SA 4.0', width: 158 },
];

let pillX = 88;
const pillGap = 14;
const pillMarkup = pills
  .map(({ label, width }) => {
    const x = pillX;
    pillX += width + pillGap;
    return `
    <g transform="translate(${x}, 500)">
      <rect width="${width}" height="44" rx="22" fill="rgba(129, 140, 248, 0.14)" stroke="rgba(129, 140, 248, 0.42)" stroke-width="1.5"/>
      <text x="${width / 2}" y="28" text-anchor="middle" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="18" font-weight="600" fill="#e0e7ff">${label}</text>
    </g>`;
  })
  .join('');

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630" fill="none">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1200" y2="630" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="55%" stop-color="#111827"/>
      <stop offset="100%" stop-color="#171e38"/>
    </linearGradient>
    <radialGradient id="glow1" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(1030 110) rotate(135) scale(520 420)">
      <stop offset="0%" stop-color="#6366f1" stop-opacity="0.34"/>
      <stop offset="60%" stop-color="#4f46e5" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#4f46e5" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glow2" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(160 590) rotate(0) scale(460 280)">
      <stop offset="0%" stop-color="#818cf8" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#818cf8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="topBar" x1="0" y1="0" x2="1200" y2="0" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#4f46e5"/>
      <stop offset="50%" stop-color="#818cf8"/>
      <stop offset="100%" stop-color="#a5b4fc"/>
    </linearGradient>
    <pattern id="dots" x="0" y="0" width="28" height="28" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1.2" fill="#94a3b8" fill-opacity="0.12"/>
    </pattern>
  </defs>

  <!-- Background -->
  <rect width="1200" height="630" fill="url(#bg)"/>
  <rect width="1200" height="630" fill="url(#dots)"/>
  <rect width="1200" height="630" fill="url(#glow1)"/>
  <rect width="1200" height="630" fill="url(#glow2)"/>
  <rect width="1200" height="6" fill="url(#topBar)"/>

  <!-- Subtle inner frame -->
  <rect x="24" y="24" width="1152" height="582" rx="18" stroke="rgba(148, 163, 184, 0.14)" stroke-width="1.5"/>

  <!-- Subtle watermark speech-bubble emblem on right -->
  <g transform="translate(885, 84) scale(4.2)" opacity="0.09">
    <path d="M 4 20 C 4 14.5 8.5 10 14 10 H 50 C 55.5 10 60 14.5 60 20 V 38 C 60 43.5 55.5 48 50 48 H 16.5 L 6.2 54.6 C 5.0 55.4 4 54.6 4 53.3 V 20 Z" fill="#818cf8"/>
    <path d="M 17 19.5 V 38.5 H 27.5" stroke="#ffffff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 35 24.1 C 35 20.8 37.6 19.2 40.8 19.2 C 44.1 19.2 46.5 21.1 46.5 24.0 C 46.5 26.4 44.8 28.4 41.3 31.2 L 34.8 38.5 H 47" stroke="#ffffff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- OpenL2 Logo (top-left, exact geometry from openl2-logo-dark.svg scaled 1.55x) -->
  <g transform="translate(88, 74) scale(1.55)">
    <text x="2" y="39" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="36" font-weight="700" letter-spacing="-1.1" fill="#f8fafc">Open</text>
    <g transform="translate(90, -5.4) scale(0.78)">
      <path d="M 4 20 C 4 14.5 8.5 10 14 10 H 50 C 55.5 10 60 14.5 60 20 V 38 C 60 43.5 55.5 48 50 48 H 16.5 L 6.2 54.6 C 5.0 55.4 4 54.6 4 53.3 V 20 Z" fill="#818cf8"/>
      <path d="M 17 19.5 V 38.5 H 27.5" stroke="#0f172a" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M 35 24.1 C 35 20.8 37.6 19.2 40.8 19.2 C 44.1 19.2 46.5 21.1 46.5 24.0 C 46.5 26.4 44.8 28.4 41.3 31.2 L 34.8 38.5 H 47" stroke="#0f172a" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- Headline -->
  <text x="88" y="254" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="60" font-weight="700" letter-spacing="-1.2" fill="#f8fafc">
    An open model for language
  </text>
  <text x="88" y="324" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="60" font-weight="700" letter-spacing="-1.2" fill="#f8fafc">
    knowledge and curricula
  </text>

  <!-- Tagline -->
  <text x="88" y="392" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="27" font-weight="400" fill="#cbd5e1">
    Typed language libraries, forkable curricula, and a compiler
  </text>
  <text x="88" y="430" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="27" font-weight="400" fill="#cbd5e1">
    for second-language learning.
  </text>

  <!-- Feature pills -->
  ${pillMarkup}
</svg>`;

await sharp(Buffer.from(svg)).png({ compressionLevel: 9 }).toFile(outPath);
console.log(`Generated ${outPath}`);
