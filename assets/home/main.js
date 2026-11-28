/* ==========================================================================
   Hyeonwoo Jung — Personal Monograph & Interactive Gallery Script
   ========================================================================== */

(function () {
  'use strict';

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // =========================================================================
  // 1. CURATED DATA (Media paths point to optimized assets/home/)
  // =========================================================================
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
      title: 'The Adult Empire Strikes Back',
      medium: 'Pen drawing · 2023.06.20',
      cat: 'concept',
      note: 'Ink study of Hiroshi pedaling uphill with Shinnosuke on the back.',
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

  const GRADUATIONS = [
    {
      id: 'grad-solo',
      src: 'assets/home/grad-solo.jpg',
      title: 'Graduation Day',
      medium: 'Soongsil Univ. · Feb 2026',
      note: 'BS in AI Convergence, graduating #2 out of 94 (GPA 4.32 / 4.5).',
      palette: ['#1e3a8a', '#16a34a', '#f472b6', '#f8fafc']
    },
    {
      id: 'grad-friends',
      src: 'assets/home/grad-friends.webp',
      title: 'With Friends',
      medium: 'Graduation Ceremony',
      note: 'At the ceremony photo wall with friends from AI Convergence.',
      palette: ['#312e81', '#60a5fa', '#f472b6', '#1e293b'],
      wide: true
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

  const PASTAS = [
    {
      id: 'pasta-garlic-egg',
      src: 'assets/home/pasta-garlic-egg.webp',
      title: 'Roasted Garlic & Egg Oil Pasta',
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
      title: 'Extra-Spicy Chili Oil Pasta',
      medium: 'Crushed red pepper · EVOO',
      note: 'Heavy on chili heat, slow-infused garlic, and toasted pasta water.',
      palette: ['#b91c1c', '#facc15', '#15803d', '#fef08a']
    },
    {
      id: 'pasta-chicken-dev',
      src: 'assets/home/pasta-chicken-dev.webp',
      title: 'Pan-Seared Chicken Pasta',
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
    {
      title: 'Carving Runs',
      src: 'assets/home/snow-carving.mp4',
      poster: 'assets/home/snow-preview.webp',
      desc: 'Linking carved turns down early-morning groomers.'
    },
    {
      title: 'Birch Tree Run',
      src: 'assets/home/snow-tree-run.mp4',
      poster: '',
      desc: 'Cruising quietly through snowy birch trees.'
    },
    {
      title: 'Deck POV',
      src: 'assets/home/snow-deck-pov.mp4',
      poster: '',
      desc: 'First-person board perspective on fresh winter snow.'
    }
  ];

  const CAREER_DATA = {
    pubs: [
      {
        badge: 'Preprint 2026 · 1st Author · Under Review (EMNLP)',
        title: 'TCVP: A Practical Pipeline for Video Moment Retrieval Datasets Leveraging Timestamped YouTube Comments',
        detail: 'Hyeonwoo Jung, Junha Song, Seungbin Yang, SunYoung Park, Jong-Hyeon Lee, Jaegul Choo (KAIST DAVIAN Lab). Achieved 92% human evaluation preference.',
        linkText: 'Read Research Note',
        linkHref: 'blog/posts/tcvp.html'
      },
      {
        badge: 'Journal of KIISE 2024 · 1st Author',
        title: 'In-Depth Evaluations of the Primality Testing Capabilities of Large Language Models: with a Focus on ChatGPT and PaLM 2',
        detail: 'Hyeonwoo Jung, Kunwoo Park. Analyzed Chain-of-Thought mathematical hallucinations and digit-length failure modes.',
        linkText: 'View KCI Article',
        linkHref: 'https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003107209',
        external: true
      },
      {
        badge: 'KSC 2023 · Best Paper & Oral',
        title: 'In-Depth Evaluations of the Primality Testing Capabilities of Large Language Models',
        detail: 'Awarded Outstanding Paper in Language Engineering at the Korea Software Congress.',
        linkText: 'View DBpia Paper',
        linkHref: 'https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE11705105',
        external: true
      },
      {
        badge: 'KCC 2023',
        title: 'A Multilingual CLIP-based Contrastive Learning Framework for Understanding News Image Representativeness',
        detail: 'Yejun Yoon, Hyeonwoo Jung, Seunghyun Yoon, Kunwoo Park. Cross-lingual Korean–English image representativeness.',
        linkText: 'View DBpia Paper',
        linkHref: 'https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE11488140',
        external: true
      }
    ],
    awards: [
      {
        badge: '2024 · Grand Prize (Governor of Gyeonggi)',
        title: 'Autonomous Driving Data Utilization Competition',
        detail: 'Built a real-time YOLO CCTV object detection pipeline under the Advanced Institute of Convergence Technology.'
      },
      {
        badge: '2024 · Excellence Award (Kakao Mobility CEO)',
        title: 'Autonomous Driving AI Challenge (Ministry of Science & ICT)',
        detail: 'Traffic light detection system engineered with MMDetection Co-DINO.'
      },
      {
        badge: '2023 · Outstanding Paper Award',
        title: 'Korea Software Congress (KSC) — Language Engineering',
        detail: 'Recognized by KIISE for primality testing evaluation of large language models.'
      },
      {
        badge: '2022 · Excellence Award',
        title: 'Soongsil University AI Convergence Code Challenge',
        detail: 'Awarded for algorithmic problem-solving speed and precision.'
      },
      {
        badge: '2026 · Academic Honors (#2 / 94)',
        title: 'Soongsil University Graduation Distinction',
        detail: 'Graduated 2nd of 94 in AI Convergence with a 4.32 / 4.5 cumulative GPA.'
      }
    ],
    projects: [
      {
        badge: 'Video Retrieval · BoostCamp Final',
        title: 'Video-to-Text / Text-to-Video Search System',
        detail: 'End-to-end video captioning and retrieval pipeline; reduced inference latency by 82.27% via parallelization and adaptive sampling.'
      },
      {
        badge: 'Segmentation · Dice 0.9733',
        title: 'Hand Bone Segmentation (UNet++)',
        detail: 'Audited mislabeled validation masks and tuned a hybrid BCE + IoU loss to reach 0.9733 Dice.'
      },
      {
        badge: 'Object Detection · mAP50 0.7422',
        title: 'Recyclable Trash Detection (Co-DINO + NMW)',
        detail: 'Fine-tuned MMDetection Co-DINO paired with Non-Maximum Weighted box ensembling.'
      },
      {
        badge: 'Classification · 91.8% Acc',
        title: 'Sketch Image Classification (ConvNeXt)',
        detail: 'Accelerated training 5x via AMP and gradient accumulation; diffusion augmentation raised accuracy from 89.2% to 91.8%.'
      }
    ]
  };

  // =========================================================================
  // 2. STUDIO LIGHT-UP INTRO (Seamless Entrance + Replay)
  // =========================================================================
  const studioIntro = document.getElementById('studio-intro');
  const pendantWrap = document.getElementById('pendant-wrap');
  const introHint = document.getElementById('intro-footer-hint');
  let introState = 'idle'; // 'idle' | 'playing' | 'waiting' | 'done'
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
      setTimeout(() => studioIntro.classList.add('is-hidden'), 480);
      return;
    }

    studioIntro.classList.add('is-washing');
    introTimers.push(setTimeout(() => {
      studioIntro.classList.add('is-leaving');
      revealHeroStage();
    }, 340));
    introTimers.push(setTimeout(() => {
      studioIntro.classList.add('is-hidden');
    }, 1050));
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
    introHint.textContent = 'ILLUMINATING STUDIO · CLICK ANYWHERE TO ENTER';

    // 1. Thermal filament warm-up & volumetric light cone
    introTimers.push(setTimeout(() => {
      studioIntro.classList.add('is-lit');
    }, 180));

    // 2. Soft daylight wash & seamless transition into Hero
    introTimers.push(setTimeout(() => {
      finishIntro(false);
    }, 1780));
  }

  // Subtle parallax sway on the pendant lamp when cursor moves
  studioIntro.addEventListener('pointermove', (e) => {
    if (introState === 'done' || !pendantWrap) return;
    const nx = (e.clientX / window.innerWidth - 0.5) * 2;
    pendantWrap.style.transform = `rotate(${(nx * -3.5).toFixed(2)}deg)`;
  });

  function igniteManually() {
    if (introState === 'waiting') {
      introState = 'playing';
      introHint.textContent = 'ILLUMINATING STUDIO';
      playStudioChime();
      studioIntro.classList.add('is-lit');
      introTimers.push(setTimeout(() => finishIntro(false), 1250));
    } else if (introState === 'playing') {
      finishIntro(true);
    }
  }

  studioIntro.addEventListener('click', (e) => {
    if (e.target.closest('#intro-skip-btn')) {
      finishIntro(true);
      return;
    }
    igniteManually();
  });

  document.getElementById('intro-skip-btn').addEventListener('click', () => finishIntro(true));
  document.getElementById('replay-intro-btn').addEventListener('click', () => playStudioEntrance(true));

  function playStudioChime() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const now = ctx.currentTime;
      [523.25, 659.25].forEach((freq, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(freq, now + i * 0.055);
        gain.gain.setValueAtTime(0.0001, now + i * 0.055);
        gain.gain.exponentialRampToValueAtTime(0.045, now + i * 0.055 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.055 + 0.55);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + i * 0.055);
        osc.stop(now + i * 0.055 + 0.6);
      });
    } catch (_) {}
  }

  // =========================================================================
  // 3. HERO INTERACTIVE STACK (Click, Drag-Swipe, Prev/Next, Dots)
  // =========================================================================
  const STACK_ITEMS = [GRADUATIONS[0], ...ARTWORKS.slice(0, 4)];
  let stackOrder = [0, 1, 2, 3, 4];
  const stackStage = document.getElementById('hero-stack');
  const stackDotsEl = document.getElementById('stack-dots');
  const stackCards = [];

  STACK_ITEMS.forEach((item, idx) => {
    const card = document.createElement('div');
    card.className = 'stack-card';
    card.innerHTML = `
      <div class="stack-card-media">
        <img src="${item.src}" alt="${item.title}" />
      </div>
      <div class="stack-card-foot">
        <span class="stack-card-title">${item.title}</span>
        <span class="stack-card-meta">${item.medium}</span>
      </div>
    `;

    // Drag/swipe & tap support
    let startX = 0;
    let deltaX = 0;
    let dragging = false;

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
      if (Math.abs(deltaX) > 48) {
        stepStack(deltaX < 0 ? 1 : -1);
      } else if (Math.abs(deltaX) < 6) {
        stepStack(1);
      } else {
        layoutStack();
      }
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
    dot.setAttribute('aria-label', `Show card ${idx + 1}`);
    dot.addEventListener('click', () => jumpStackTo(idx));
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
      const op = pos > 3 ? 0 : 1 - pos * 0.14;
      card.style.transform = `translate(${tx}px, ${ty}px) scale(${sc}) rotate(${rot}deg)`;
      card.style.opacity = String(op);
      card.style.pointerEvents = pos === 0 ? 'auto' : 'none';
    });

    const activeIdx = stackOrder[0];
    const dots = stackDotsEl.querySelectorAll('.stack-dot');
    dots.forEach((d, i) => d.classList.toggle('active', i === activeIdx));
    document.getElementById('stack-counter').textContent =
      `${String(activeIdx + 1).padStart(2, '0')} / 05`;
  }

  function stepStack(dir) {
    if (dir > 0) {
      stackOrder.push(stackOrder.shift());
    } else {
      stackOrder.unshift(stackOrder.pop());
    }
    layoutStack();
  }

  function jumpStackTo(targetIdx) {
    while (stackOrder[0] !== targetIdx) {
      stackOrder.push(stackOrder.shift());
    }
    layoutStack();
  }

  document.getElementById('stack-prev-btn').addEventListener('click', () => stepStack(-1));
  document.getElementById('stack-next-btn').addEventListener('click', () => stepStack(1));

  // =========================================================================
  // 4. CAREER TABS & GRADUATION STRIP
  // =========================================================================
  const careerBody = document.getElementById('career-tab-body');

  function renderCareerTab(tabKey) {
    document.querySelectorAll('.career-tab').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.careerTab === tabKey);
    });
    careerBody.innerHTML = '';

    (CAREER_DATA[tabKey] || []).forEach((item) => {
      const card = document.createElement('div');
      card.className = 'career-entry';
      const linkHtml = item.linkHref
        ? `<a class="career-link" href="${item.linkHref}" ${item.external ? 'target="_blank" rel="noopener noreferrer"' : ''}>
             <span>${item.linkText}</span><span>↗</span>
           </a>`
        : '';

      card.innerHTML = `
        <div class="career-badge">${item.badge}</div>
        <div class="career-title">${item.title}</div>
        <p class="career-detail">${item.detail}</p>
        ${linkHtml}
      `;
      careerBody.appendChild(card);
    });
  }

  document.querySelectorAll('.career-tab').forEach((btn) => {
    btn.addEventListener('click', () => renderCareerTab(btn.dataset.careerTab));
  });

  const gradStrip = document.getElementById('grad-strip');
  GRADUATIONS.forEach((g, idx) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'grad-card' + (g.wide ? ' is-wide' : '');
    card.innerHTML = `
      <div class="grad-thumb">
        <img src="${g.src}" alt="${g.title}" loading="lazy" decoding="async" />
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
  // 5. MUSEUM GALLERIES (PAINTINGS SPOTLIGHT + WALL/GRID, PASTA, BJJ) & LIGHTBOX
  // =========================================================================
  let activeArtCat = 'all';
  let artOrder = ARTWORKS.map((_, i) => i);
  let activeSpotIdx = 0;
  let artViewMode = 'spotlight'; // 'spotlight' | 'grid'

  const atelierSpotlight = document.getElementById('atelier-spotlight');
  const atelierWall = document.getElementById('atelier-wall');
  const atelierGrid = document.getElementById('atelier-grid');
  const artViewToggle = document.getElementById('art-view-toggle');
  const artViewLabel = document.getElementById('art-view-label');

  function getFilteredArtworks() {
    const ordered = artOrder.map((i) => ARTWORKS[i]);
    return activeArtCat === 'all' ? ordered : ordered.filter((a) => a.cat === activeArtCat);
  }

  function renderGalleryGrid(container, list, numberPrefix, onSelect) {
    container.innerHTML = '';
    list.forEach((item, idx) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'museum-card';
      const swatches = (item.palette || []).slice(0, 3)
        .map((c) => `<span class="swatch-dot" style="background-color:${c};"></span>`)
        .join('');

      card.innerHTML = `
        <div class="museum-frame">
          <img src="${item.src}" alt="${item.title}" loading="lazy" decoding="async" />
        </div>
        <div class="museum-meta">
          <div class="museum-top">
            <span class="museum-num">${numberPrefix} ${String(idx + 1).padStart(2, '0')}</span>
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
            <img src="${item.src}" alt="${item.title}" loading="lazy" decoding="async" />
          </div>
          <div class="wall-cap">
            <span class="wall-num">${String(idx + 1).padStart(2, '0')}</span>
            <span class="wall-name">${item.title}</span>
          </div>
        `;
        tile.addEventListener('click', () => {
          if (activeSpotIdx === idx) {
            openArtModal(idx, filtered);
          } else {
            activeSpotIdx = idx;
            updateSpotlight(filtered);
          }
        });
        atelierWall.appendChild(tile);
      });

      updateSpotlight(filtered);
    } else {
      atelierSpotlight.style.display = 'none';
      atelierGrid.style.display = '';
      artViewLabel.textContent = 'Spotlight';
      renderGalleryGrid(atelierGrid, filtered, 'NO.', (_, filteredIdx) => {
        openArtModal(filteredIdx, filtered);
      });
    }
  }

  document.getElementById('spotlight-inspect-btn').addEventListener('click', () => {
    const filtered = getFilteredArtworks();
    openArtModal(activeSpotIdx, filtered);
  });
  document.getElementById('spotlight-zoom-btn').addEventListener('click', () => {
    const filtered = getFilteredArtworks();
    openArtModal(activeSpotIdx, filtered);
  });
  document.getElementById('spotlight-prev-btn').addEventListener('click', () => {
    activeSpotIdx--;
    updateSpotlight(getFilteredArtworks());
  });
  document.getElementById('spotlight-next-btn').addEventListener('click', () => {
    activeSpotIdx++;
    updateSpotlight(getFilteredArtworks());
  });

  artViewToggle.addEventListener('click', () => {
    artViewMode = artViewMode === 'spotlight' ? 'grid' : 'spotlight';
    renderAtelier();
  });

  document.querySelectorAll('.art-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeArtCat = btn.dataset.artCat;
      activeSpotIdx = 0;
      document.querySelectorAll('.art-filter-btn').forEach((b) => {
        b.classList.toggle('active', b.dataset.artCat === activeArtCat);
      });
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

  const pastaGrid = document.getElementById('pasta-grid');
  renderGalleryGrid(pastaGrid, PASTAS, 'DISH', (_, idx) => openArtModal(idx, PASTAS));

  document.getElementById('tasting-pasta-btn').addEventListener('click', () => {
    openArtModal(Math.floor(Math.random() * PASTAS.length), PASTAS);
  });

  const bjjGrid = document.getElementById('bjj-grid');
  BJJ_PHOTOS.forEach((b, idx) => {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'bjj-card' + (b.hero ? ' is-hero-bjj' : '');
    card.innerHTML = `
      <div class="bjj-thumb">
        <img src="${b.src}" alt="${b.title}" loading="lazy" decoding="async" />
      </div>
      <div class="bjj-cap">
        <span class="bjj-cap-title">${b.title}</span>
        <span class="bjj-cap-tag">${b.medium}</span>
      </div>
    `;
    card.addEventListener('click', () => openArtModal(idx, BJJ_PHOTOS));
    bjjGrid.appendChild(card);
  });

  // Snowboarding Video Tabs
  document.querySelectorAll('.snow-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.snowIdx);
      const item = SNOW_VIDEOS[idx];
      if (!item) return;
      document.querySelectorAll('.snow-btn').forEach((b) => {
        b.classList.toggle('active', Number(b.dataset.snowIdx) === idx);
      });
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

  // Lightbox Modal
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
  artModal.addEventListener('click', (e) => {
    if (e.target === artModal) closeArtModal();
  });

  // =========================================================================
  // 6. WARM WEB AUDIO CHORD SYNTH & LIVE CHORD STRIP
  // =========================================================================
  const PROGRESSIONS = [
    {
      name: 'Royal Road · IV–V–iii–vi',
      chords: [
        { label: 'Fmaj7', notes: [174.61, 220.00, 261.63, 329.63] },
        { label: 'G7', notes: [196.00, 246.94, 293.66, 349.23] },
        { label: 'Em7', notes: [164.81, 196.00, 246.94, 293.66] },
        { label: 'Am7', notes: [220.00, 261.63, 329.63, 392.00] }
      ]
    },
    {
      name: 'Canon · I–V–vi–iii',
      chords: [
        { label: 'Cmaj7', notes: [130.81, 164.81, 196.00, 246.94] },
        { label: 'G/B', notes: [123.47, 196.00, 246.94, 293.66] },
        { label: 'Am7', notes: [110.00, 164.81, 196.00, 261.63] },
        { label: 'Em7', notes: [164.81, 196.00, 246.94, 293.66] }
      ]
    }
  ];

  const eqWrap = document.getElementById('eq-bars');
  const eqBars = [];
  for (let i = 0; i < 16; i++) {
    const bar = document.createElement('div');
    bar.className = 'eq-bar';
    eqWrap.appendChild(bar);
    eqBars.push(bar);
  }

  const chordStrip = document.getElementById('chord-strip');
  let progIdx = 0;
  let stepIdx = 0;
  let audioCtx = null;
  let bgmTimer = null;
  let bgmPlaying = false;

  function ensureAudioCtx() {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    if (!audioCtx) audioCtx = new AC();
    if (audioCtx.state === 'suspended') audioCtx.resume();
    return audioCtx;
  }

  function renderChordStrip(activeChordIdx) {
    const prog = PROGRESSIONS[progIdx];
    chordStrip.innerHTML = '';
    prog.chords.forEach((chord, idx) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chord-chip' + (idx === activeChordIdx ? ' is-playing' : '');
      chip.textContent = chord.label;
      chip.addEventListener('click', () => {
        ensureAudioCtx();
        playWarmChord(chord, idx);
      });
      chordStrip.appendChild(chip);
    });
  }

  function playWarmChord(chord, chordIdx) {
    if (!audioCtx) return;
    const now = audioCtx.currentTime;
    const filter = audioCtx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(1650, now);
    filter.frequency.exponentialRampToValueAtTime(580, now + 1.25);

    const masterGain = audioCtx.createGain();
    masterGain.gain.setValueAtTime(0.85, now);
    filter.connect(masterGain);
    masterGain.connect(audioCtx.destination);

    chord.notes.forEach((freq, i) => {
      const t = now + i * 0.042;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = i === 0 ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(freq, t);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.052, t + 0.025);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 1.38);
      osc.connect(gain);
      gain.connect(filter);
      osc.start(t);
      osc.stop(t + 1.45);
    });

    document.getElementById('bgm-chord-badge').textContent = chord.label;
    renderChordStrip(chordIdx);
    animateEqBars();
  }

  function animateEqBars() {
    eqBars.forEach((bar, i) => {
      const centerDist = Math.abs(i - 7.5);
      const maxH = Math.max(22, 56 - centerDist * 3.5);
      bar.style.height = `${Math.round(14 + Math.random() * maxH)}px`;
    });
  }

  function resetEqBars() {
    eqBars.forEach((bar) => { bar.style.height = '10px'; });
  }

  function toggleBgm() {
    const btnMain = document.getElementById('play-jpop-btn');
    const btnHead = document.getElementById('bgm-header-btn');

    if (!bgmPlaying) {
      if (!ensureAudioCtx()) return;
      bgmPlaying = true;
      btnMain.textContent = '❚❚ Pause Loop';
      btnHead.classList.add('is-active');

      const tick = () => {
        const prog = PROGRESSIONS[progIdx];
        const idx = stepIdx % prog.chords.length;
        playWarmChord(prog.chords[idx], idx);
        stepIdx++;
      };
      tick();
      bgmTimer = setInterval(tick, 1450);
    } else {
      bgmPlaying = false;
      clearInterval(bgmTimer);
      bgmTimer = null;
      btnMain.textContent = '▶ Play Loop';
      btnHead.classList.remove('is-active');
      document.getElementById('bgm-chord-badge').textContent = 'Paused';
      renderChordStrip(-1);
      resetEqBars();
    }
  }

  document.getElementById('play-jpop-btn').addEventListener('click', toggleBgm);
  document.getElementById('bgm-header-btn').addEventListener('click', toggleBgm);
  document.getElementById('switch-prog-btn').addEventListener('click', () => {
    progIdx = (progIdx + 1) % PROGRESSIONS.length;
    stepIdx = 0;
    document.getElementById('switch-prog-btn').textContent = PROGRESSIONS[progIdx].name;
    renderChordStrip(bgmPlaying ? 0 : -1);
    if (bgmPlaying) playWarmChord(PROGRESSIONS[progIdx].chords[0], 0);
  });

  document.getElementById('guitar-video').addEventListener('play', () => {
    if (bgmPlaying) toggleBgm();
  });

  // =========================================================================
  // 7. THEME, MOBILE MENU, KEYBOARD, SCROLL SPY & REVEAL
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

  try {
    if (localStorage.getItem('hw_theme') === 'dark') applyTheme(true);
  } catch (_) {}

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

  // Scroll Progress + Active Nav Highlight
  const scrollBar = document.getElementById('scroll-progress');
  const navItems = Array.from(document.querySelectorAll('.primary-nav a[data-section]'));
  const sectionEls = navItems.map((a) => document.getElementById(a.dataset.section)).filter(Boolean);

  function onScroll() {
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, (window.scrollY / docH) * 100) : 0;
    scrollBar.style.width = `${pct.toFixed(1)}%`;

    let activeId = '';
    for (const sec of sectionEls) {
      if (window.scrollY >= sec.offsetTop - 180) activeId = sec.id;
    }
    navItems.forEach((a) => {
      a.classList.toggle('active-nav', a.dataset.section === activeId);
    });
  }
  window.addEventListener('scroll', onScroll, { passive: true });

  // Intersection Observer for Section Reveals
  const revealObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-visible');
        revealObserver.unobserve(entry.target);
      });
    },
    { threshold: 0.08 }
  );
  document.querySelectorAll('.reveal-block').forEach((el) => revealObserver.observe(el));

  // Global Keyboard Shortcuts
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
  // 8. INITIALIZE ON DOM READY
  // =========================================================================
  layoutStack();
  renderCareerTab('pubs');
  renderAtelier();
  renderChordStrip(-1);
  playStudioEntrance(false);
})();
