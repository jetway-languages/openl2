(() => {
  // Collapse sidebar drawer by default on narrow/mobile viewports
  const drawer = document.querySelector('.sidebar-drawer');
  if (drawer && window.innerWidth <= 860) {
    drawer.removeAttribute('open');
  }

  // Theme persistence (shared with Starlight's 'starlight-theme' key)
  const root = document.documentElement;
  const saved = localStorage.getItem('starlight-theme');
  if (saved === 'dark' || saved === 'light') {
    root.dataset.theme = saved;
  } else if (window.matchMedia('(prefers-color-scheme: dark)').matches) {
    root.dataset.theme = 'dark';
  }

  const toggle = document.querySelector('[data-theme-toggle]');
  if (toggle) {
    const syncLabel = () => {
      toggle.textContent = root.dataset.theme === 'dark' ? 'Light mode' : 'Dark mode';
    };
    syncLabel();
    toggle.addEventListener('click', () => {
      root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      localStorage.setItem('starlight-theme', root.dataset.theme);
      syncLabel();
    });
  }

  // Auto-open <details> if URL hash targets a concept inside a collapsed skill/lexicon block
  function revealHashTarget() {
    const hash = window.location.hash;
    if (!hash || hash.length < 2) return;
    const target = document.getElementById(hash.slice(1));
    if (!target) return;
    let cur = target.parentElement;
    while (cur) {
      if (cur.tagName === 'DETAILS') cur.setAttribute('open', '');
      cur = cur.parentElement;
    }
    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
  revealHashTarget();
  window.addEventListener('hashchange', revealHashTarget);

  // Touch & keyboard X-ray annotation popover (shows nested concepts too!)
  const popover = document.getElementById('xray-popover');
  function closePopover() {
    if (popover) popover.classList.add('hidden');
  }

  function escHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function openAnnotationPopover(span) {
    if (!popover) return;
    const chain = [];
    let el = span;
    while (el && el.classList) {
      if (el.classList.contains('xray-span')) {
        chain.push({
          concept: el.dataset.concept || el.textContent.trim(),
          kind: el.dataset.kind || 'lexical',
          sense: el.dataset.sense || '',
          skill: el.dataset.skill || '',
          libUrl: el.dataset.libUrl || '',
        });
      }
      el = el.parentElement;
    }
    if (!chain.length) return;

    const kindLabels = {
      skill: 'Grammar Skill',
      communicative_expression: 'Expression',
      lexical: 'Lexical Concept',
    };

    const itemsHtml = chain
      .map((item) => {
        const kLabel = kindLabels[item.kind] || item.kind;
        const skillLine = item.skill
          ? `<div class="xray-pop-meta"><strong>Skill:</strong> ${escHtml(item.skill)}</div>`
          : '';
        const senseLine = item.sense
          ? `<div class="xray-pop-sense">${escHtml(item.sense)}</div>`
          : '';
        const linkLine = item.libUrl
          ? `<div class="xray-pop-link"><a href="${escHtml(item.libUrl)}">View in library →</a></div>`
          : '';
        return (
          `<div class="xray-pop-entry">` +
          `<div class="xray-pop-head"><strong>${escHtml(item.concept)}</strong>` +
          `<span class="badge badge-muted">${escHtml(kLabel)}</span></div>` +
          `${skillLine}${senseLine}${linkLine}</div>`
        );
      })
      .join('');

    popover.innerHTML =
      `<div class="xray-pop-bar"><span>Annotation Details</span>` +
      `<button type="button" class="xray-pop-close" aria-label="Close">×</button></div>` +
      itemsHtml;

    popover.querySelector('.xray-pop-close')?.addEventListener('click', closePopover);
    popover.classList.remove('hidden');

    const rect = span.getBoundingClientRect();
    const popRect = popover.getBoundingClientRect();
    const top = Math.min(
      window.innerHeight - popRect.height - 12,
      Math.max(12, rect.bottom + 8)
    );
    const left = Math.min(
      window.innerWidth - popRect.width - 12,
      Math.max(12, rect.left)
    );
    popover.style.top = `${top}px`;
    popover.style.left = `${left}px`;
  }

  document.addEventListener('click', (e) => {
    const target = e.target;
    if (!(target instanceof Element)) return;
    if (popover && popover.contains(target)) return;
    const span = target.closest('.xray-span');
    if (span) {
      e.stopPropagation();
      openAnnotationPopover(span);
    } else {
      closePopover();
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closePopover();
      return;
    }
    if (e.key === 'Enter' || e.key === ' ') {
      const active = document.activeElement;
      if (active instanceof Element && active.classList.contains('xray-span')) {
        e.preventDefault();
        openAnnotationPopover(active);
      }
    }
  });

  // Task search + shareable ?outcome=<id> cross-filtering
  const taskInput = document.querySelector('[data-task-filter]');
  const taskCount = document.querySelector('[data-task-count]');
  const taskRows = Array.from(document.querySelectorAll('[data-task-list] tr'));
  const outcomeButtons = Array.from(document.querySelectorAll('[data-outcome-filter]'));
  const clearOutcomeBtn = document.querySelector('[data-clear-outcome]');
  let activeOutcome = new URLSearchParams(window.location.search).get('outcome') || '';

  function syncOutcomeUrl() {
    const url = new URL(window.location.href);
    if (activeOutcome) {
      url.searchParams.set('outcome', activeOutcome);
    } else {
      url.searchParams.delete('outcome');
    }
    window.history.replaceState({}, '', url.toString());
  }

  function filterTasks() {
    if (!taskRows.length) return;
    const q = (taskInput?.value || '').trim().toLowerCase();
    let shown = 0;
    for (const row of taskRows) {
      const textOk = !q || (row.dataset.search || '').includes(q);
      const refs = (row.dataset.outcomes || '').split(',').filter(Boolean);
      const outcomeOk = !activeOutcome || refs.includes(activeOutcome);
      const visible = textOk && outcomeOk;
      row.classList.toggle('hidden', !visible);
      if (visible) shown++;
    }
    for (const b of outcomeButtons) {
      b.classList.toggle('active', b.dataset.outcomeFilter === activeOutcome);
    }
    if (taskCount) {
      const suffix = activeOutcome ? ` (filtered by outcome: ${activeOutcome.replace(/-/g, ' ')})` : '';
      taskCount.textContent = `Showing ${shown} of ${taskRows.length} tasks${suffix}`;
    }
    if (clearOutcomeBtn) {
      clearOutcomeBtn.classList.toggle('hidden', !activeOutcome);
    }
  }

  if (activeOutcome && taskRows.length) {
    filterTasks();
  }

  taskInput?.addEventListener('input', filterTasks);
  for (const btn of outcomeButtons) {
    btn.addEventListener('click', () => {
      const id = btn.dataset.outcomeFilter || '';
      activeOutcome = activeOutcome === id ? '' : id;
      syncOutcomeUrl();
      filterTasks();
      if (activeOutcome) {
        document.getElementById('syllabus')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  }
  clearOutcomeBtn?.addEventListener('click', () => {
    activeOutcome = '';
    syncOutcomeUrl();
    filterTasks();
  });

  // Vocabulary search (course level page)
  const vocabInput = document.querySelector('[data-vocab-filter]');
  const vocabCount = document.querySelector('[data-vocab-count]');
  if (vocabInput) {
    const items = Array.from(document.querySelectorAll('[data-vocab-item]'));
    const sections = Array.from(document.querySelectorAll('[data-vocab-section]'));
    vocabInput.addEventListener('input', () => {
      const q = vocabInput.value.trim().toLowerCase();
      let shown = 0;
      for (const item of items) {
        const match = !q || (item.dataset.search || '').includes(q);
        item.classList.toggle('hidden', !match);
        if (match) shown++;
      }
      for (const sec of sections) {
        const visible = sec.querySelectorAll('[data-vocab-item]:not(.hidden)').length;
        sec.classList.toggle('hidden', visible === 0);
      }
      if (vocabCount) {
        vocabCount.textContent = `Showing ${shown} of ${items.length} items`;
      }
    });
  }

  // Library skill search + category filter + sidebar category links
  const skillInput = document.querySelector('[data-skill-search]');
  const skillCount = document.querySelector('[data-skill-count]');
  const catButtons = Array.from(document.querySelectorAll('[data-cat-btn]'));
  const catLinks = Array.from(document.querySelectorAll('[data-cat-link]'));
  const skillCards = Array.from(document.querySelectorAll('[data-skill-card]'));
  const catSections = Array.from(document.querySelectorAll('[data-cat-section]'));
  let activeCat = 'all';

  function filterSkills() {
    if (!skillCards.length) return;
    const q = (skillInput?.value || '').trim().toLowerCase();
    let shown = 0;
    for (const card of skillCards) {
      const catOk = activeCat === 'all' || card.dataset.cat === activeCat;
      const textOk = !q || (card.dataset.search || '').includes(q);
      const visible = catOk && textOk;
      card.classList.toggle('hidden', !visible);
      if (visible) shown++;
    }
    for (const sec of catSections) {
      const visible = sec.querySelectorAll('[data-skill-card]:not(.hidden)').length;
      sec.classList.toggle('hidden', visible === 0);
    }
    for (const b of catButtons) {
      b.classList.toggle('active', b.dataset.catBtn === activeCat);
    }
    if (skillCount) {
      skillCount.textContent = `Showing ${shown} of ${skillCards.length} skill groups`;
    }
  }

  skillInput?.addEventListener('input', filterSkills);
  for (const btn of catButtons) {
    btn.addEventListener('click', () => {
      activeCat = btn.dataset.catBtn || 'all';
      filterSkills();
    });
  }
  for (const link of catLinks) {
    link.addEventListener('click', () => {
      activeCat = link.dataset.catLink || 'all';
      filterSkills();
    });
  }

  // Library expressions & lexicon search
  const exprInput = document.querySelector('[data-expr-search]');
  const exprCount = document.querySelector('[data-expr-count]');
  if (exprInput) {
    const items = Array.from(document.querySelectorAll('[data-expr-item]'));
    exprInput.addEventListener('input', () => {
      const q = exprInput.value.trim().toLowerCase();
      let shown = 0;
      for (const item of items) {
        const match = !q || (item.dataset.search || '').includes(q);
        item.classList.toggle('hidden', !match);
        if (match) shown++;
      }
      if (exprCount) exprCount.textContent = `Showing ${shown} of ${items.length} expressions`;
    });
  }

  const lexInput = document.querySelector('[data-lex-search]');
  const lexCount = document.querySelector('[data-lex-count]');
  if (lexInput) {
    const items = Array.from(document.querySelectorAll('[data-lex-item]'));
    lexInput.addEventListener('input', () => {
      const q = lexInput.value.trim().toLowerCase();
      let shown = 0;
      for (const item of items) {
        const match = !q || (item.dataset.search || '').includes(q);
        item.classList.toggle('hidden', !match);
        if (match) shown++;
      }
      if (lexCount) lexCount.textContent = `Showing ${shown} of ${items.length} entries`;
    });
  }
})();
