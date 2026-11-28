/* ==========================================================================
   Hyeonwoo Jung — AI Researcher Portfolio & Creative Archive Script
   ========================================================================== */

(function () {
  'use strict';

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // =========================================================================
  // 1. RESEARCH, PORTFOLIO, HONORS & PERSONAL ARCHIVE DATA
  // =========================================================================
  const GRADUATIONS = [
    {
      id: 'grad-solo',
      src: 'assets/home/grad-solo.jpg',
      title: 'Graduation Day',
      medium: 'Soongsil Univ. · Feb 2026',
      note: 'BS in AI Convergence, graduating #2 out of 94 (Salutatorian).',
      palette: ['#1e3a8a', '#16a34a', '#f472b6', '#f8fafc']
    },
    {
      id: 'grad-friends',
      src: 'assets/home/grad-friends.webp',
      title: 'With Friends',
      medium: 'Graduation Ceremony',
      note: 'At the ceremony photo wall with friends from AI Convergence.',
      palette: ['#312e81', '#60a5fa', '#f472b6', '#1e293b']
    },
    {
      id: 'grad-p1',
      src: 'assets/home/grad-polaroid-1.webp',
      title: 'Polaroid #1',
      medium: 'Instax print',
      note: 'Film keepsake captured right after the ceremony.',
      palette: ['#312e81', '#93c5fd', '#f8fafc', '#1e293b']
    },
    {
      id: 'grad-p2',
      src: 'assets/home/grad-polaroid-2.webp',
      title: 'With Family',
      medium: 'Instax print',
      note: 'Celebrating the milestone with my parents.',
      palette: ['#475569', '#f472b6', '#e2e8f0', '#1e293b']
    }
  ];

  const ARTWORKS = [
    {
      id: 'sisyphus',
      src: 'assets/home/art-sisyphus.jpg',
      title: 'Sisyphus',
      medium: 'Acrylic on canvas',
      cat: 'concept',
      note: 'Chalk-white outline pushing a boulder up a stark black canvas.',
      palette: ['#151515', '#e5e7eb', '#64748b', '#94a3b8']
    },
    {
      id: 'rose-suit',
      src: 'assets/home/art-rose-suit.jpg',
      title: 'Roses in a Suit',
      medium: 'Acrylic on canvas',
      cat: 'concept',
      note: 'Pink roses blooming out of a maroon tailored jacket.',
      palette: ['#6e353b', '#f2b5c4', '#4d7c3f', '#b45309']
    },
    {
      id: 'impasto',
      src: 'assets/home/art-impasto.webp',
      title: 'Impasto Study',
      medium: 'Palette knife · Heavy texture',
      cat: 'nature',
      note: 'Thick knife strokes layered in cobalt, burnt orange, and deep emerald.',
      palette: ['#0b5ea8', '#f97316', '#15803d', '#dc2626']
    },
    {
      id: 'beach',
      src: 'assets/home/art-beach.webp',
      title: 'Shoreline & Umbrella',
      medium: 'Impasto on canvas',
      cat: 'nature',
      note: 'Top-down waves breaking onto warm sand with a crimson beach umbrella.',
      palette: ['#0369a1', '#e0f2fe', '#d97706', '#dc2626']
    },
    {
      id: 'pink-mountain',
      src: 'assets/home/art-pink-mountain.jpg',
      title: 'Pink Alpine Dusk',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Snowy peaks, pine trees, and a quiet cabin under a rose-violet sky.',
      palette: ['#9d4edd', '#f472b6', '#ea580c', '#1e293b']
    },
    {
      id: 'blue-mountain',
      src: 'assets/home/art-blue-mountain.jpg',
      title: 'Lake Reflection',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Violet ridges and evergreens reflected in still alpine water.',
      palette: ['#4f46e5', '#0284c7', '#16a34a', '#e11d48']
    },
    {
      id: 'night-walk',
      src: 'assets/home/art-night-walk.jpg',
      title: 'Night Walk',
      medium: 'Acrylic on canvas',
      cat: 'concept',
      note: 'Yellow beanie, red sneakers, and a glowing blue window in the dark.',
      palette: ['#eab308', '#1d4ed8', '#dc2626', '#1e1b2e']
    },
    {
      id: 'crayon-dad',
      src: 'assets/home/art-crayon-dad.webp',
      title: 'Adult Empire · Ink',
      medium: 'Pen drawing · 2023.06.20',
      cat: 'concept',
      note: 'Ink study inspired by The Adult Empire Strikes Back — Hiroshi pedaling uphill with Shinnosuke on the back.',
      palette: ['#1c1917', '#e7e5e4', '#78716c', '#a8a29e']
    },
    {
      id: 'sunflowers',
      src: 'assets/home/art-sunflowers.jpg',
      title: 'Sunflowers in Blue Vase',
      medium: 'Impasto on canvas',
      cat: 'nature',
      note: 'Textured yellow petals set against an emerald background.',
      palette: ['#16a34a', '#facc15', '#0369a1', '#92400e']
    },
    {
      id: 'lighthouse',
      src: 'assets/home/art-lighthouse.jpg',
      title: 'Sunset Lighthouse',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'White lighthouse standing over rocky shores at dusk.',
      palette: ['#0f766e', '#ea580c', '#fef3c7', '#4c1d95']
    },
    {
      id: 'watermill',
      src: 'assets/home/art-watermill.jpg',
      title: 'Forest Watermill',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Wooden mill beside a rushing creek under a warm amber sky.',
      palette: ['#fb923c', '#15803d', '#0284c7', '#451a03']
    },
    {
      id: 'clouds',
      src: 'assets/home/art-clouds.webp',
      title: 'Deep Blue & Clouds',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Soft white cumulus rising into a deep cobalt sky gradient.',
      palette: ['#1e3a8a', '#0284c7', '#bae6fd', '#f8fafc']
    }
  ];

  const PASTAS = [
    {
      id: 'pasta-garlic-egg',
      src: 'assets/home/pasta-garlic-egg.webp',
      title: 'Garlic & Egg Oil Pasta',
      medium: 'Whole garlic · Soft egg',
      note: 'Golden roasted garlic cloves and soft egg folded into emulsified olive oil.',
      palette: ['#eab308', '#fef08a', '#92400e', '#15803d']
    },
    {
      id: 'pasta-aglio-classic',
      src: 'assets/home/pasta-aglio-classic.webp',
      title: 'Classic Aglio e Olio',
      medium: 'Minced garlic · Peperoncino',
      note: 'My late-night staple with parsley and crushed chili flakes.',
      palette: ['#d97706', '#dc2626', '#166534', '#fef3c7']
    },
    {
      id: 'pasta-beef-garlic',
      src: 'assets/home/pasta-beef-garlic.webp',
      title: 'Beef Garlic Oil Pasta',
      medium: 'Seared beef · Garlic · Herbs',
      note: 'Quick-seared beef slices tossed straight into garlicky spaghetti.',
      palette: ['#78350f', '#fde047', '#3f6212', '#d6d3d1']
    },
    {
      id: 'pasta-chili-oil',
      src: 'assets/home/pasta-chili-oil.webp',
      title: 'Spicy Chili Oil Pasta',
      medium: 'Crushed red pepper · EVOO',
      note: 'Heavy on chili heat, slow-infused garlic, and toasted pasta water.',
      palette: ['#b91c1c', '#facc15', '#15803d', '#fef08a']
    },
    {
      id: 'pasta-chicken-dev',
      src: 'assets/home/pasta-chicken-dev.webp',
      title: 'Seared Chicken Pasta',
      medium: 'Chicken breast · Garlic',
      note: 'Crispy seared chicken pieces plated right in front of the keyboard.',
      palette: ['#b45309', '#fde68a', '#166534', '#475569']
    },
    {
      id: 'pasta-shrimp-oil',
      src: 'assets/home/pasta-shrimp-oil.webp',
      title: 'Garlic Shrimp Oil Pasta',
      medium: 'Shrimp · Garlic · Parsley',
      note: 'Gambas-style golden shrimp oil coating every strand.',
      palette: ['#ea580c', '#fbbf24', '#166534', '#fed7aa']
    }
  ];

  const BJJ_PHOTOS = [
    {
      id: 'bjj-1',
      src: 'assets/home/bjj-guard-pass.webp',
      title: 'Guard Pass',
      medium: 'Sparring',
      note: 'Working grip sequences and guard passes during live rounds.',
      palette: ['#e2e8f0', '#64748b', '#1e293b', '#dc2626'],
      hero: true
    },
    {
      id: 'bjj-2',
      src: 'assets/home/bjj-arm-drill.webp',
      title: 'Arm Control Drill',
      medium: 'Technique',
      note: 'Drilling lapel grips, frames, and submission angles.',
      palette: ['#1d4ed8', '#f8fafc', '#f97316', '#64748b']
    },
    {
      id: 'bjj-3',
      src: 'assets/home/bjj-live-rolling.webp',
      title: 'Live Rolling',
      medium: 'Sparring',
      note: 'Evening rolling session on the mats.',
      palette: ['#1d4ed8', '#f8fafc', '#94a3b8', '#1e293b']
    }
  ];

  const SNOW_VIDEOS = [
    { title: 'Carving Runs', src: 'assets/home/snow-carving.mp4', poster: 'assets/home/snow-preview.webp', desc: 'Linking carved turns down early-morning groomers.' },
    { title: 'Birch Tree Run', src: 'assets/home/snow-tree-run.mp4', poster: '', desc: 'Cruising quietly through snowy birch trees.' },
    { title: 'Deck POV', src: 'assets/home/snow-deck-pov.mp4', poster: '', desc: 'First-person board perspective on fresh winter snow.' }
  ];

  const CERTIFICATES = {
    grad: {
      src: 'assets/home/awards/award-ssu-honors.webp',
      title: 'Department Honor Award — Graduation Honors (#2 / 94)',
      medium: 'President of Soongsil University · Feb 2026',
      note: 'Department Honor Award (학과(부) 우등상, No. 2025-384) recognizing top academic distinction across the full B.S. in AI Convergence curriculum.',
      palette: ['#0284c7', '#1e3a8a', '#dc2626', '#f8fafc']
    },
    gyeonggi: {
      src: 'assets/home/awards/award-gyeonggi-grand.webp',
      title: 'Grand Award — Autonomous Driving Data Competition',
      medium: 'Governor of Gyeonggi / AICT · 2024',
      note: 'Real-time YOLO CCTV object detection pipeline for autonomous driving road infrastructure.',
      palette: ['#1e3a8a', '#d97706', '#f8fafc']
    },
    msit: {
      src: 'assets/home/awards/award-msit-excellence.webp',
      title: 'Excellence Award (Kakao Mobility CEO) — Autonomous Driving AI Challenge',
      medium: 'Ministry of Science and ICT · 2024',
      note: 'Vehicle traffic-light detection engineered with MMDetection Co-DINO.',
      palette: ['#0f172a', '#eab308', '#f8fafc']
    },
    ksc: {
      src: 'assets/home/awards/award-ksc-bestpaper.webp',
      title: 'Outstanding Paper Award in Language Engineering',
      medium: 'KIISE · Korea Software Congress 2023',
      note: 'Recognized for evaluating mathematical primality reasoning & CoT hallucinations in LLMs.',
      palette: ['#1e3a8a', '#dc2626', '#f8fafc']
    },
    ssu: {
      src: 'assets/home/awards/award-ssu-code.webp',
      title: 'Excellence Award — Soongsil AI Convergence Code Challenge',
      medium: 'Soongsil University · 2022',
      note: 'Algorithmic programming competition distinction.',
      palette: ['#1e293b', '#3b82f6', '#f8fafc']
    }
  };

  // =========================================================================
  // 2. STUDIO LIGHT-UP INTRO
  // =========================================================================
  const studioIntro = document.getElementById('studio-intro');
  const pendantWrap = document.getElementById('pendant-wrap');
  const introHint = document.getElementById('intro-footer-hint');
  let introState = 'idle';
  let introTimers = [];

  function clearIntroTimers() {
    introTimers.forEach((id) => clearTimeout(id));
    introTimers = [];
  }

  function revealHeroStage() {
    document.body.classList.remove('intro-locked');
    document.body.classList.add('hero-ready');
  }

  function finishIntro(fast) {
    if (introState === 'done') return;
    introState = 'done';
    clearIntroTimers();

    if (fast) {
      studioIntro.classList.add('is-leaving');
      revealHeroStage();
      setTimeout(() => studioIntro.classList.add('is-hidden'), 450);
      return;
    }

    studioIntro.classList.add('is-washing');
    introTimers.push(setTimeout(() => {
      studioIntro.classList.add('is-leaving');
      revealHeroStage();
    }, 300));
    introTimers.push(setTimeout(() => {
      studioIntro.classList.add('is-hidden');
    }, 950));
  }

  function playStudioEntrance(interactiveMode) {
    clearIntroTimers();
    studioIntro.classList.remove('is-hidden', 'is-leaving', 'is-washing', 'is-lit');
    document.body.classList.add('intro-locked');

    if (reducedMotion && !interactiveMode) {
      studioIntro.classList.add('is-hidden');
      introState = 'done';
      revealHeroStage();
      return;
    }

    if (interactiveMode) {
      introState = 'waiting';
      introHint.textContent = 'CLICK THE PENDANT OR ANYWHERE TO ILLUMINATE';
      return;
    }

    introState = 'playing';
    introHint.textContent = 'ILLUMINATING WORKSPACE · CLICK ANYWHERE TO ENTER';

    introTimers.push(setTimeout(() => studioIntro.classList.add('is-lit'), 150));
    introTimers.push(setTimeout(() => finishIntro(false), 1600));
  }

  studioIntro.addEventListener('pointermove', (e) => {
    if (introState === 'done' || !pendantWrap) return;
    const nx = (e.clientX / window.innerWidth - 0.5) * 2;
    pendantWrap.style.transform = `rotate(${(nx * -3.5).toFixed(2)}deg)`;
  });

  studioIntro.addEventListener('click', (e) => {
    if (e.target.closest('#intro-skip-btn')) {
      finishIntro(true);
      return;
    }
    if (introState === 'waiting') {
      introState = 'playing';
      introHint.textContent = 'ILLUMINATING WORKSPACE';
      studioIntro.classList.add('is-lit');
      introTimers.push(setTimeout(() => finishIntro(false), 1150));
    } else if (introState === 'playing') {
      finishIntro(true);
    }
  });

  document.getElementById('intro-skip-btn').addEventListener('click', () => finishIntro(true));
  document.getElementById('replay-intro-btn').addEventListener('click', () => playStudioEntrance(true));

  // =========================================================================
  // 3. HERO RESEARCHER CARD STACK
  // =========================================================================
  const STACK_ITEMS = [
    { src: 'assets/home/grad-solo.jpg', title: 'Graduation · #2 / 94', meta: 'Soongsil Univ. 2026', contain: false },
    { src: 'blog/posts/img/tcvp/fig2_overview.jpg', title: 'TCVP Architecture', meta: 'KAIST DAVIAN Lab', contain: true },
    { src: 'assets/home/portfolio/msit-detection.webp', title: 'Co-DINO · 0.7362 mAP50', meta: 'MSIT Excellence', contain: false },
    { src: 'assets/home/art-sisyphus.jpg', title: 'Off Clock · Sisyphus', meta: 'Acrylic on canvas', contain: false }
  ];

  let stackOrder = [0, 1, 2, 3];
  const stackStage = document.getElementById('hero-stack');
  const stackDotsEl = document.getElementById('stack-dots');
  const stackCards = [];

  STACK_ITEMS.forEach((item, idx) => {
    const card = document.createElement('div');
    card.className = 'stack-card';
    card.innerHTML = `
      <div class="stack-card-media ${item.contain ? 'is-contain' : ''}">
        <img src="${item.src}" alt="${item.title}" />
      </div>
      <div class="stack-card-foot">
        <span class="stack-card-title">${item.title}</span>
        <span class="stack-card-meta">${item.meta}</span>
      </div>
    `;

    let startX = 0, deltaX = 0, dragging = false;
    card.addEventListener('pointerdown', (e) => {
      if (stackOrder[0] !== idx) return;
      dragging = true;
      startX = e.clientX;
      deltaX = 0;
      card.style.transition = 'none';
      card.setPointerCapture(e.pointerId);
    });
    card.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      deltaX = e.clientX - startX;
      card.style.transform = `translate(${deltaX}px, ${Math.abs(deltaX) * -0.06}px) rotate(${(deltaX * 0.045).toFixed(2)}deg)`;
    });
    card.addEventListener('pointerup', () => {
      if (!dragging) return;
      dragging = false;
      card.style.transition = '';
      if (Math.abs(deltaX) > 48) stepStack(deltaX < 0 ? 1 : -1);
      else if (Math.abs(deltaX) < 6) stepStack(1);
      else layoutStack();
    });
    card.addEventListener('pointercancel', () => {
      if (!dragging) return;
      dragging = false;
      card.style.transition = '';
      layoutStack();
    });

    stackStage.appendChild(card);
    stackCards.push(card);

    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'stack-dot';
    dot.setAttribute('aria-label', `Show slide ${idx + 1}`);
    dot.addEventListener('click', () => {
      while (stackOrder[0] !== idx) stackOrder.push(stackOrder.shift());
      layoutStack();
    });
    stackDotsEl.appendChild(dot);
  });

  function layoutStack() {
    stackOrder.forEach((itemIdx, pos) => {
      const card = stackCards[itemIdx];
      card.style.zIndex = String(STACK_ITEMS.length - pos);
      const rot = pos === 0 ? 0 : (pos % 2 === 1 ? -2.2 * pos : 1.9 * pos);
      const tx = pos * 8;
      const ty = pos * 6;
      const sc = 1 - pos * 0.045;
      const op = pos > 3 ? 0 : 1 - pos * 0.15;
      card.style.transform = `translate(${tx}px, ${ty}px) scale(${sc}) rotate(${rot}deg)`;
      card.style.opacity = String(op);
      card.style.pointerEvents = pos === 0 ? 'auto' : 'none';
    });

    const activeIdx = stackOrder[0];
    stackDotsEl.querySelectorAll('.stack-dot').forEach((d, i) => d.classList.toggle('active', i === activeIdx));
    document.getElementById('stack-counter').textContent = `${String(activeIdx + 1).padStart(2, '0')} / 04`;
  }

  function stepStack(dir) {
    if (dir > 0) stackOrder.push(stackOrder.shift());
    else stackOrder.unshift(stackOrder.pop());
    layoutStack();
  }

  document.getElementById('stack-prev-btn').addEventListener('click', () => stepStack(-1));
  document.getElementById('stack-next-btn').addEventListener('click', () => stepStack(1));

  // =========================================================================
  // 4. PORTFOLIO FILTER & CERTIFICATES + GRADUATION STRIP
  // =========================================================================
  document.querySelectorAll('.portfolio-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const cat = btn.dataset.portCat;
      document.querySelectorAll('.portfolio-filter-btn').forEach((b) => {
        b.classList.toggle('active', b.dataset.portCat === cat);
      });
      document.querySelectorAll('.case-card').forEach((card) => {
        const show = cat === 'all' || card.dataset.portCat === cat;
        card.style.display = show ? 'flex' : 'none';
      });
    });
  });

  document.querySelectorAll('[data-cert]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const certList = Object.values(CERTIFICATES);
      const key = btn.dataset.cert;
      const idx = Object.keys(CERTIFICATES).indexOf(key);
      if (idx >= 0) openArtModal(idx, certList);
    });
  });

  const gradStrip = document.getElementById('grad-strip');
  GRADUATIONS.forEach((g, idx) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'grad-card';
    card.innerHTML = `
      <div class="grad-thumb">
        <img src="${g.src}" alt="${g.title}" decoding="async" />
      </div>
      <div class="grad-cap">
        <div class="grad-cap-title">${g.title}</div>
        <div class="grad-cap-sub">${g.medium}</div>
      </div>
    `;
    card.addEventListener('click', () => openArtModal(idx, GRADUATIONS));
    gradStrip.appendChild(card);
  });

  // =========================================================================
  // 5. HOBBY SHOWCASES (ATELIER, PASTA, SPORTS, GUITAR)
  // =========================================================================
  let activeArtCat = 'all';
  let artOrder = ARTWORKS.map((_, i) => i);
  let activeSpotIdx = 0;
  let artViewMode = 'spotlight';

  const atelierSpotlight = document.getElementById('atelier-spotlight');
  const atelierWall = document.getElementById('atelier-wall');
  const atelierGrid = document.getElementById('atelier-grid');
  const artViewToggle = document.getElementById('art-view-toggle');
  const artViewLabel = document.getElementById('art-view-label');

  function getFilteredArtworks() {
    const ordered = artOrder.map((i) => ARTWORKS[i]);
    return activeArtCat === 'all' ? ordered : ordered.filter((a) => a.cat === activeArtCat);
  }

  function renderSwatches(palette, limit = 3) {
    return (palette || []).slice(0, limit)
      .map((c) => `<span class="swatch-dot" style="background-color:${c};"></span>`)
      .join('');
  }

  function renderGalleryGrid(container, list, numberPrefix, onSelect, indexOffset = 0) {
    container.innerHTML = '';
    list.forEach((item, idx) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'museum-card';
      const swatches = renderSwatches(item.palette, 3);

      card.innerHTML = `
        <div class="museum-frame">
          <img src="${item.src}" alt="${item.title}" decoding="async" />
        </div>
        <div class="museum-meta">
          <div class="museum-top">
            <span class="museum-num">${numberPrefix} ${String(idx + 1 + indexOffset).padStart(2, '0')}</span>
            <span class="swatch-row">${swatches}</span>
          </div>
          <h3 class="museum-title">${item.title}</h3>
          <div class="museum-medium">${item.medium}</div>
          <p class="museum-note">${item.note}</p>
        </div>
      `;
      card.addEventListener('click', () => onSelect(item, idx));
      container.appendChild(card);
    });
  }

  function updateSpotlight(filtered) {
    if (!filtered.length) return;
    activeSpotIdx = (activeSpotIdx + filtered.length) % filtered.length;
    const item = filtered[activeSpotIdx];

    const img = document.getElementById('spotlight-img');
    img.src = item.src;
    img.alt = item.title;
    document.getElementById('spotlight-idx').textContent =
      `NO. ${String(activeSpotIdx + 1).padStart(2, '0')} / ${String(filtered.length).padStart(2, '0')} · ${item.medium}`;
    document.getElementById('spotlight-title').textContent = item.title;
    document.getElementById('spotlight-note').textContent = item.note;
    document.getElementById('spotlight-swatches').innerHTML = (item.palette || [])
      .map((c) => `<span class="swatch-dot" style="background-color:${c};"></span>`)
      .join('');

    atelierWall.querySelectorAll('.wall-tile').forEach((tile, i) => {
      tile.classList.toggle('active', i === activeSpotIdx);
    });
  }

  function renderAtelier() {
    const filtered = getFilteredArtworks();
    if (activeSpotIdx >= filtered.length) activeSpotIdx = 0;

    if (artViewMode === 'spotlight') {
      atelierSpotlight.style.display = '';
      atelierGrid.style.display = 'none';
      artViewLabel.textContent = 'Grid';

      atelierWall.innerHTML = '';
      filtered.forEach((item, idx) => {
        const tile = document.createElement('button');
        tile.type = 'button';
        tile.className = 'wall-tile' + (idx === activeSpotIdx ? ' active' : '');
        tile.innerHTML = `
          <div class="wall-thumb">
            <img src="${item.src}" alt="${item.title}" decoding="async" />
          </div>
          <div class="wall-cap">
            <span class="wall-num">${String(idx + 1).padStart(2, '0')}</span>
            <span class="wall-name">${item.title}</span>
          </div>
        `;
        tile.addEventListener('click', () => {
          if (activeSpotIdx === idx) openArtModal(idx, filtered);
          else { activeSpotIdx = idx; updateSpotlight(filtered); }
        });
        atelierWall.appendChild(tile);
      });
      updateSpotlight(filtered);
    } else {
      atelierSpotlight.style.display = 'none';
      atelierGrid.style.display = '';
      artViewLabel.textContent = 'Spotlight';
      renderGalleryGrid(atelierGrid, filtered, 'NO.', (_, filteredIdx) => openArtModal(filteredIdx, filtered));
    }
  }

  document.getElementById('spotlight-inspect-btn').addEventListener('click', () => openArtModal(activeSpotIdx, getFilteredArtworks()));
  document.getElementById('spotlight-zoom-btn').addEventListener('click', () => openArtModal(activeSpotIdx, getFilteredArtworks()));
  document.getElementById('spotlight-prev-btn').addEventListener('click', () => { activeSpotIdx--; updateSpotlight(getFilteredArtworks()); });
  document.getElementById('spotlight-next-btn').addEventListener('click', () => { activeSpotIdx++; updateSpotlight(getFilteredArtworks()); });

  artViewToggle.addEventListener('click', () => {
    artViewMode = artViewMode === 'spotlight' ? 'grid' : 'spotlight';
    renderAtelier();
  });

  document.querySelectorAll('.art-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeArtCat = btn.dataset.artCat;
      activeSpotIdx = 0;
      document.querySelectorAll('.art-filter-btn').forEach((b) => b.classList.toggle('active', b.dataset.artCat === activeArtCat));
      renderAtelier();
    });
  });

  document.getElementById('scatter-art-btn').addEventListener('click', () => {
    for (let i = artOrder.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [artOrder[i], artOrder[j]] = [artOrder[j], artOrder[i]];
    }
    activeSpotIdx = 0;
    renderAtelier();
  });

  const pastaFeatured = document.getElementById('pasta-featured');
  const signatureDish = PASTAS[0];
  if (pastaFeatured && signatureDish) {
    const heroCard = document.createElement('button');
    heroCard.type = 'button';
    heroCard.className = 'pasta-hero-card';
    heroCard.innerHTML = `
      <div class="pasta-hero-frame">
        <img src="${signatureDish.src}" alt="${signatureDish.title}" decoding="async" />
      </div>
      <div class="pasta-hero-body">
        <div class="pasta-hero-main">
          <div class="pasta-hero-top">
            <span class="pasta-hero-kicker">SIGNATURE · DISH 01</span>
            <span class="swatch-row">${renderSwatches(signatureDish.palette, 4)}</span>
          </div>
          <h3 class="pasta-hero-title">${signatureDish.title}</h3>
          <div class="pasta-hero-medium">${signatureDish.medium}</div>
          <p class="pasta-hero-note">${signatureDish.note}</p>
        </div>
        <div class="pasta-hero-foot">
          <span class="pasta-hero-count">1 / ${PASTAS.length} IN KITCHEN LOG</span>
          <span class="btn-secondary pasta-hero-cta">Inspect ↗</span>
        </div>
      </div>
    `;
    heroCard.addEventListener('click', () => openArtModal(0, PASTAS));
    pastaFeatured.innerHTML = '';
    pastaFeatured.appendChild(heroCard);
  }
  renderGalleryGrid(document.getElementById('pasta-grid'), PASTAS.slice(1), 'DISH', (_, idx) => openArtModal(idx + 1, PASTAS), 1);
  document.getElementById('tasting-pasta-btn').addEventListener('click', () => openArtModal(Math.floor(Math.random() * PASTAS.length), PASTAS));

  const bjjGrid = document.getElementById('bjj-grid');
  BJJ_PHOTOS.forEach((b, idx) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'bjj-card' + (b.hero ? ' is-hero-bjj' : '');
    card.innerHTML = `
      <div class="bjj-thumb"><img src="${b.src}" alt="${b.title}" decoding="async" /></div>
      <div class="bjj-cap"><span class="bjj-cap-title">${b.title}</span><span class="bjj-cap-tag">${b.medium}</span></div>
    `;
    card.addEventListener('click', () => openArtModal(idx, BJJ_PHOTOS));
    bjjGrid.appendChild(card);
  });

  document.querySelectorAll('.snow-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.snowIdx);
      const item = SNOW_VIDEOS[idx];
      if (!item) return;
      document.querySelectorAll('.snow-btn').forEach((b) => b.classList.toggle('active', Number(b.dataset.snowIdx) === idx));
      document.getElementById('snow-title').textContent = item.title;
      document.getElementById('snow-desc').textContent = item.desc;
      const vid = document.getElementById('snow-video');
      const srcEl = document.getElementById('snow-source');
      if (item.poster) vid.setAttribute('poster', item.poster);
      else vid.removeAttribute('poster');
      srcEl.src = item.src;
      vid.load();
      vid.play().catch(() => {});
    });
  });

  document.querySelectorAll('[data-drive-embed]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const url = btn.dataset.driveEmbed;
      const stage = document.getElementById('guitar-drive-stage');
      if (!url || !stage) return;
      stage.innerHTML = `<iframe src="${url}" title="J-POP Cover (Jun 2026)" allow="autoplay; fullscreen" allowfullscreen style="width:100%;height:100%;border:0;display:block;"></iframe>`;
    });
  });

  // =========================================================================
  // 6. LIGHTBOX MODAL
  // =========================================================================
  const artModal = document.getElementById('art-modal');
  let activeModalList = ARTWORKS;
  let currentModalIdx = 0;

  function openArtModal(idx, listRef) {
    if (listRef) activeModalList = listRef;
    currentModalIdx = (idx + activeModalList.length) % activeModalList.length;
    const item = activeModalList[currentModalIdx];

    const imgEl = document.getElementById('art-modal-img');
    imgEl.src = item.src;
    imgEl.alt = item.title;
    document.getElementById('art-modal-tag').textContent = item.medium;
    document.getElementById('art-modal-title').textContent = item.title;
    document.getElementById('art-modal-note').textContent = item.note;
    document.getElementById('art-modal-idx').textContent = `${currentModalIdx + 1} / ${activeModalList.length}`;

    const palEl = document.getElementById('art-modal-palette');
    palEl.innerHTML = '';
    (item.palette || []).forEach((hex) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'palette-chip';
      chip.title = 'Click to copy hex';
      chip.innerHTML = `<span class="swatch-dot" style="background-color:${hex};"></span><span>${hex}</span>`;
      chip.addEventListener('click', () => {
        navigator.clipboard?.writeText(hex).catch(() => {});
        const label = chip.querySelector('span:last-child');
        const prev = label.textContent;
        label.textContent = 'Copied';
        setTimeout(() => { label.textContent = prev; }, 900);
      });
      palEl.appendChild(chip);
    });

    artModal.classList.add('open');
    document.body.style.overflow = 'hidden';
  }

  function closeArtModal() {
    artModal.classList.remove('open');
    document.body.style.overflow = '';
  }

  document.getElementById('art-modal-close').addEventListener('click', closeArtModal);
  document.getElementById('art-prev-btn').addEventListener('click', () => openArtModal(currentModalIdx - 1));
  document.getElementById('art-next-btn').addEventListener('click', () => openArtModal(currentModalIdx + 1));
  artModal.addEventListener('click', (e) => { if (e.target === artModal) closeArtModal(); });

  // =========================================================================
  // 7. THEME, MOBILE NAV, SCROLL SPY & REVEAL
  // =========================================================================
  const themeBtn = document.getElementById('theme-toggle');
  const sunIcon = document.getElementById('icon-sun');
  const moonIcon = document.getElementById('icon-moon');

  function applyTheme(dark) {
    document.documentElement.classList.toggle('dark-atelier', dark);
    sunIcon.style.display = dark ? 'block' : 'none';
    moonIcon.style.display = dark ? 'none' : 'block';
    themeBtn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  }

  themeBtn.addEventListener('click', () => {
    const nextDark = !document.documentElement.classList.contains('dark-atelier');
    applyTheme(nextDark);
    try { localStorage.setItem('hw_theme', nextDark ? 'dark' : 'light'); } catch (_) {}
  });
  try { if (localStorage.getItem('hw_theme') === 'dark') applyTheme(true); } catch (_) {}

  const mobileNavBtn = document.getElementById('mobile-nav-btn');
  const mobileDrawer = document.getElementById('mobile-nav');
  mobileNavBtn.addEventListener('click', () => {
    const isOpen = mobileDrawer.classList.toggle('open');
    mobileNavBtn.setAttribute('aria-expanded', String(isOpen));
  });
  mobileDrawer.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => {
      mobileDrawer.classList.remove('open');
      mobileNavBtn.setAttribute('aria-expanded', 'false');
    });
  });

  const scrollBar = document.getElementById('scroll-progress');
  const navItems = Array.from(document.querySelectorAll('.primary-nav a[data-section]'));
  const sectionEls = navItems.map((a) => document.getElementById(a.dataset.section)).filter(Boolean);

  window.addEventListener('scroll', () => {
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, (window.scrollY / docH) * 100) : 0;
    scrollBar.style.width = `${pct.toFixed(1)}%`;

    let activeId = '';
    for (const sec of sectionEls) {
      if (window.scrollY >= sec.offsetTop - 180) activeId = sec.id;
    }
    navItems.forEach((a) => a.classList.toggle('active-nav', a.dataset.section === activeId));
  }, { passive: true });

  const revealObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-visible');
        revealObserver.unobserve(entry.target);
      });
    },
    { threshold: 0.04, rootMargin: '0px 0px 90px 0px' }
  );
  document.querySelectorAll('.reveal-block').forEach((el) => revealObserver.observe(el));

  window.addEventListener('keydown', (e) => {
    if (introState === 'playing' || introState === 'waiting') {
      if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        finishIntro(true);
      }
      return;
    }
    if (artModal.classList.contains('open')) {
      if (e.key === 'Escape') closeArtModal();
      else if (e.key === 'ArrowLeft') openArtModal(currentModalIdx - 1);
      else if (e.key === 'ArrowRight') openArtModal(currentModalIdx + 1);
    }
  });

  // =========================================================================
  // 8. INIT
  // =========================================================================
  layoutStack();
  renderAtelier();
  playStudioEntrance(false);
})();
