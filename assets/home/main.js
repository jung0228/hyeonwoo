/* ==========================================================================
   Hyeonwoo Jung — AI Researcher Portfolio & Creative Archive Script
   ========================================================================== */

(function () {
  'use strict';

  const root = document.documentElement;
  const $ = (id) => document.getElementById(id);
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // =========================================================================
  // 1. PAINTINGS, DISHES, PHOTOS & CERTIFICATES
  // =========================================================================
  // size = pixels of the straightened canvas; palette = sampled from the painting itself.
  const ARTWORKS = [
    {
      id: 'sisyphus',
      src: 'assets/home/canvas/sisyphus.webp',
      size: [520, 658],
      title: 'Sisyphus',
      medium: 'Acrylic on canvas',
      cat: 'concept',
      note: 'Chalk-white outline pushing a boulder up a stark black canvas.',
      palette: ['#1d1919', '#454242', '#69717b', '#c8cad1']
    },
    {
      id: 'rose-suit',
      src: 'assets/home/canvas/rose-suit.webp',
      size: [525, 780],
      title: 'Roses in a Suit',
      medium: 'Acrylic on canvas',
      cat: 'concept',
      note: 'Pink roses blooming out of a maroon tailored jacket.',
      palette: ['#4a3527', '#8d453b', '#954915', '#6b6d1c', '#dba398']
    },
    {
      id: 'impasto',
      src: 'assets/home/canvas/impasto.webp',
      size: [729, 725],
      title: 'Impasto Study',
      medium: 'Palette knife · Heavy texture',
      cat: 'nature',
      note: 'Thick knife strokes layered in cobalt, burnt orange, and deep emerald.',
      palette: ['#1a2718', '#084f97', '#4a571d', '#b0431e', '#d26016']
    },
    {
      id: 'beach',
      src: 'assets/home/canvas/beach.webp',
      size: [444, 642],
      title: 'Shoreline & Umbrella',
      medium: 'Impasto on canvas',
      cat: 'nature',
      note: 'Top-down waves breaking onto warm sand with a crimson beach umbrella.',
      palette: ['#03365f', '#023a78', '#045d8b', '#4490ae', '#b78451', '#870d30']
    },
    {
      id: 'pink-mountain',
      src: 'assets/home/canvas/pink-mountain.webp',
      size: [489, 416],
      title: 'Pink Alpine Dusk',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Snowy peaks, pine trees, and a quiet cabin under a rose-violet sky.',
      palette: ['#725b80', '#9a4b78', '#9e88a4', '#dfa3a5', '#d6cecc']
    },
    {
      id: 'blue-mountain',
      src: 'assets/home/canvas/blue-mountain.webp',
      size: [608, 500],
      title: 'Lake Reflection',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Violet ridges and evergreens reflected in still alpine water.',
      palette: ['#5d8d4e', '#94b03d', '#b2a6da', '#87c5d7', '#d2dce5']
    },
    {
      id: 'night-walk',
      src: 'assets/home/canvas/night-walk.webp',
      size: [396, 401],
      title: 'Night Walk',
      medium: 'Acrylic on canvas',
      cat: 'concept',
      note: 'Yellow beanie, red sneakers, and a glowing blue window in the dark.',
      palette: ['#110d13', '#333249', '#821f13', '#215087', '#a88c9e', '#d29226']
    },
    {
      id: 'crayon-dad',
      src: 'assets/home/canvas/crayon-dad.webp',
      size: [300, 357],
      title: 'Adult Empire · Ink',
      medium: 'Pen drawing · 2023.06.20',
      cat: 'concept',
      note: 'Ink study inspired by The Adult Empire Strikes Back — Hiroshi pedaling uphill with Shinnosuke on the back.',
      palette: ['#100f1c', '#5b5457', '#a59c99', '#e8d9cf']
    },
    {
      id: 'sunflowers',
      src: 'assets/home/canvas/sunflowers.webp',
      size: [635, 794],
      title: 'Sunflowers in Blue Vase',
      medium: 'Impasto on canvas',
      cat: 'nature',
      note: 'Textured yellow petals set against an emerald background.',
      palette: ['#084f60', '#7a320b', '#20a018', '#bc982c', '#c8be2d']
    },
    {
      id: 'lighthouse',
      src: 'assets/home/canvas/lighthouse.webp',
      size: [584, 744],
      title: 'Sunset Lighthouse',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'White lighthouse standing over rocky shores at dusk.',
      palette: ['#664913', '#37572a', '#a4680f', '#5d8992', '#c09b3f']
    },
    {
      id: 'watermill',
      src: 'assets/home/canvas/watermill.webp',
      size: [590, 590],
      title: 'Forest Watermill',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Wooden mill beside a rushing creek under a warm amber sky.',
      palette: ['#565540', '#5d7c57', '#99a184', '#84ac5e', '#f0a977']
    },
    {
      id: 'clouds',
      src: 'assets/home/canvas/clouds.webp',
      size: [312, 455],
      title: 'Deep Blue & Clouds',
      medium: 'Acrylic on canvas',
      cat: 'nature',
      note: 'Soft white cumulus rising into a deep cobalt sky gradient.',
      palette: ['#082369', '#063ba9', '#0665c9', '#2ca1d6', '#dce4e9']
    }
  ];

  // focus = vertical position of the plate in the photo, for the round crop.
  const PASTAS = [
    {
      id: 'pasta-garlic-egg',
      src: 'assets/home/pasta-garlic-egg.webp',
      focus: '38%',
      title: 'Garlic & Egg Oil Pasta',
      medium: 'Whole garlic · Soft egg',
      note: 'Golden roasted garlic cloves and soft egg folded into emulsified olive oil.'
    },
    {
      id: 'pasta-aglio-classic',
      src: 'assets/home/pasta-aglio-classic.webp',
      focus: '50%',
      title: 'Classic Aglio e Olio',
      medium: 'Minced garlic · Peperoncino',
      note: 'My late-night staple with parsley and crushed chili flakes.'
    },
    {
      id: 'pasta-beef-garlic',
      src: 'assets/home/pasta-beef-garlic.webp',
      focus: '50%',
      title: 'Beef Garlic Oil Pasta',
      medium: 'Seared beef · Garlic · Herbs',
      note: 'Quick-seared beef slices tossed straight into garlicky spaghetti.'
    },
    {
      id: 'pasta-chili-oil',
      src: 'assets/home/pasta-chili-oil.webp',
      focus: '54%',
      title: 'Spicy Chili Oil Pasta',
      medium: 'Crushed red pepper · EVOO',
      note: 'Heavy on chili heat, slow-infused garlic, and toasted pasta water.'
    },
    {
      id: 'pasta-chicken-dev',
      src: 'assets/home/pasta-chicken-dev.webp',
      focus: '90%',
      title: 'Seared Chicken Pasta',
      medium: 'Chicken breast · Garlic',
      note: 'Crispy seared chicken pieces plated right in front of the keyboard.'
    },
    {
      id: 'pasta-shrimp-oil',
      src: 'assets/home/pasta-shrimp-oil.webp',
      focus: '50%',
      title: 'Garlic Shrimp Oil Pasta',
      medium: 'Shrimp · Garlic · Parsley',
      note: 'Gambas-style golden shrimp oil coating every strand.'
    }
  ];

  const BJJ_PHOTOS = [
    {
      id: 'bjj-1',
      src: 'assets/home/bjj-guard-pass.webp',
      title: 'Guard Pass',
      medium: 'Sparring',
      note: 'Working grip sequences and guard passes during live rounds.'
    },
    {
      id: 'bjj-2',
      src: 'assets/home/bjj-arm-drill.webp',
      title: 'Arm Control Drill',
      medium: 'Technique',
      note: 'Drilling lapel grips, frames, and submission angles.'
    },
    {
      id: 'bjj-3',
      src: 'assets/home/bjj-live-rolling.webp',
      title: 'Live Rolling',
      medium: 'Sparring',
      note: 'Evening rolling session on the mats.'
    }
  ];

  const CERTIFICATES = {
    grad: {
      src: 'assets/home/awards/award-ssu-honors-public.webp', // date of birth covered
      title: 'Department Honor Award — Graduation Honors (#2 / 94)',
      medium: 'President of Soongsil University · Feb 2026',
      note: 'Department Honor Award (학과(부) 우등상, No. 2025-384) recognizing top academic distinction across the full B.S. in AI Convergence curriculum.'
    },
    gyeonggi: {
      src: 'assets/home/awards/award-gyeonggi-grand.webp',
      title: 'Grand Award — Autonomous Driving Data Competition',
      medium: 'Governor of Gyeonggi / AICT · 2024',
      note: 'Real-time YOLO CCTV object detection pipeline for autonomous driving road infrastructure.'
    },
    msit: {
      src: 'assets/home/awards/award-msit-excellence.webp',
      title: 'Excellence Award (Kakao Mobility CEO) — Autonomous Driving AI Challenge',
      medium: 'Ministry of Science and ICT · 2024',
      note: 'Vehicle traffic-light detection engineered with MMDetection Co-DINO.'
    },
    ksc: {
      src: 'assets/home/awards/award-ksc-bestpaper.webp',
      title: 'Outstanding Paper Award in Language Engineering',
      medium: 'KIISE · Korea Software Congress 2023',
      note: 'Recognized for evaluating mathematical primality reasoning & CoT hallucinations in LLMs.'
    },
    ssu: {
      src: 'assets/home/awards/award-ssu-code.webp',
      title: 'Excellence Award — Soongsil AI Convergence Code Challenge',
      medium: 'Soongsil University · 2022',
      note: 'Algorithmic programming competition distinction.'
    }
  };

  const HERO_PORTRAIT = {
    id: 'grad-solo',
    src: 'assets/home/grad-solo.jpg',
    title: 'Graduation · #2 / 94',
    medium: 'Soongsil Univ. 2026',
    note: 'BS in AI Convergence, graduating #2 out of 94 (GPA 4.32 / 4.50, Salutatorian).'
  };

  // Runs a DOM change as a view transition where the browser has them; the CSS reads data-vt.
  function withTransition(kind, update) {
    if (reducedMotion || !document.startViewTransition) {
      update();
      return;
    }
    root.dataset.vt = kind;
    const transition = document.startViewTransition(update);
    transition.finished.catch(() => {}).then(() => {
      if (root.dataset.vt === kind) delete root.dataset.vt;
    });
  }

  function setPressed(buttons, isOn) {
    buttons.forEach((b) => {
      const on = isOn(b);
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
  }

  // =========================================================================
  // 2. THE WALKER AND THE ENTRANCE
  // =========================================================================
  // The walker of "Night Walk" is cut out like a paper puppet: a body and two legs that turn at the hip.
  // Points are pixels of the 618 x 900 cut-out; the soles are heel, middle and toe of each shoe.
  const HIP = [238, 456];
  const SOLES = { front: [[530, 852], [572, 826], [606, 775]], back: [[6, 846], [70, 890], [122, 894]] };
  const GROUND = 893;
  const STEP = 0.44; // length of a step, as a share of her height

  function lowestPoint(leg, degrees, length) {
    const a = degrees * Math.PI / 180;
    return Math.max(...SOLES[leg].map(([x, y]) => HIP[1] + length * ((x - HIP[0]) * Math.sin(a) + (y - HIP[1]) * Math.cos(a))));
  }

  // Two steps make one turn. At 0 she stands as in the painting.
  function pose(turns) {
    const p = turns - Math.floor(turns);
    const t = (p % 0.5) * 2;               // 0..1 within the step
    const swing = t * t * (3 - 2 * t);     // the leg in the air starts and lands softly
    const mid = Math.sin(Math.PI * t);
    const [front, back, frontLength, backLength] = p < 0.5
      ? [50 * t, -50 * swing, 1 - 0.1 * t, 1 - 0.075 * mid]
      : [50 * (1 - swing), -50 * (1 - t), 0.9 + 0.1 * t - 0.075 * mid, 1 - 0.015 * mid];
    // The lower shoe always stands on the ground, so the body rises and sinks a little.
    const sunk = Math.max(lowestPoint('front', front, frontLength), lowestPoint('back', back, backLength)) - GROUND;
    return {
      front: `rotate(${front.toFixed(2)}deg) scale(${frontLength.toFixed(4)})`,
      back: `rotate(${back.toFixed(2)}deg) scale(${backLength.toFixed(4)})`,
      figure: `translateY(${(-sunk / 9).toFixed(2)}%)`,
      shadow: `scaleX(${(1 - 0.24 * mid).toFixed(3)})`
    };
  }

  // Lets her take `steps` steps. At `restAt` (0..1) of the way she is in her own place, in the pose of the painting.
  function walk(walker, steps, restAt, timing) {
    const frames = { front: [], back: [], figure: [], shadow: [] };
    const count = Math.round(steps * 8);
    for (let i = 0; i <= count; i++) {
      const now = pose((i / count - restAt) * steps / 2);
      Object.keys(frames).forEach((part) => frames[part].push({ transform: now[part] }));
    }
    const shift = (at) => ({ transform: `translateX(${((at - restAt) * steps * STEP * 900 / 618 * 100).toFixed(2)}%)` });
    return [
      walker.animate([shift(0), shift(1)], timing),
      ...Object.keys(frames).map((part) => walker.querySelector(`.walker-${part}`).animate(frames[part], timing))
    ];
  }

  const intro = $('studio-intro');
  const lamp = $('pendant-wrap');
  const sceneLamp = intro.querySelector('.scene-lamp');
  const introWalker = intro.querySelector('.walker');
  const introCover = intro.querySelector('.scene-unpainted');
  let introState = 'done'; // waiting (for a click on the lamp) | loading | playing | done
  let introRuns = [];
  let introTimer = 0;
  let stagedWidth = 0;
  let isReplay = false;

  // Hangs the lamp where the window of the page will appear and puts the walker a few steps away from it.
  function stageIntro() {
    stagedWidth = window.innerWidth;
    const pane = document.querySelector('.window').getBoundingClientRect();

    // The pavement starts below the name, and the feet stay on the screen (a phone held sideways is short).
    const sceneHeight = intro.clientHeight;
    const nameEnd = intro.querySelector('.hero-name').getBoundingClientRect().bottom;
    const floorTop = Math.min(Math.max(sceneHeight * 0.66, nameEnd + 14), sceneHeight - 70);
    intro.style.setProperty('--floor-top', `${floorTop.toFixed(1)}px`);
    intro.style.removeProperty('--figure');
    const tallest = (sceneHeight - floorTop - 8) / (1 - 0.502); // 50.2% of her is above the edge of the pavement, see .walker in style.css
    if (introWalker.offsetHeight > tallest) intro.style.setProperty('--figure', `${tallest.toFixed(1)}px`);

    const height = introWalker.offsetHeight;
    const lampX = stagedWidth >= 960 ? pane.left + pane.width / 2 : stagedWidth * 0.72;
    const endX = lampX - height * 0.52;
    const steps = Math.min(5, Math.max(2, Math.floor((endX - height * 0.25) / (height * STEP))));
    const firstName = document.createRange();
    firstName.selectNode(intro.querySelector('.hero-name').firstChild);
    const edge = Math.max(endX + height * 0.1, firstName.getBoundingClientRect().right + 90);

    intro.style.setProperty('--lamp-x', `${lampX.toFixed(1)}px`);
    intro.style.setProperty('--walker-x', `${endX.toFixed(1)}px`);
    intro.style.setProperty('--edge', `${edge.toFixed(1)}px`);

    introRuns.forEach((run) => run.cancel());
    const timing = { delay: 260, duration: steps * (steps > 2 ? 480 : 620), easing: 'cubic-bezier(0.35, 0.1, 0.5, 1)', fill: 'both' };
    const ragged = introCover.offsetWidth - intro.clientWidth;
    introRuns = walk(introWalker, steps, 1, timing);
    introRuns.push(introCover.animate([{ transform: `translateX(${-ragged}px)` }, { transform: `translateX(${edge}px)` }], timing));
    introRuns.forEach((run) => run.pause());
  }

  function holdPage(on) {
    document.body.classList.toggle('intro-locked', on);
    document.querySelectorAll('body > header, body > main, body > footer').forEach((el) => { el.inert = on; });
    if (on) document.body.classList.remove('hero-ready');
    else document.body.classList.add('hero-ready');
    setBarColor(on);
  }

  function finishIntro(fast) {
    if (introState === 'done') return;
    introState = 'done';
    clearTimeout(introTimer);
    try { sessionStorage.setItem('hw_entered', '1'); } catch (_) {}

    const close = () => {
      intro.className = 'is-hidden';
      introRuns.forEach((run) => run.cancel());
      introRuns = [];
      if (isReplay) $('replay-intro-btn').focus({ preventScroll: true });
    };
    if (fast || !document.startViewTransition) {
      intro.classList.add('is-leaving');
      holdPage(false);
      introTimer = setTimeout(close, 380);
    } else {
      withTransition('paint', () => { holdPage(false); close(); });
    }
  }

  function lightLamp() {
    if (introState !== 'waiting') return;
    introState = 'loading';
    const pictures = Array.from(intro.querySelectorAll('img'), (img) => {
      img.loading = 'eager';
      return img.decode();
    });
    const tooSlow = new Promise((_, reject) => setTimeout(reject, 1800));
    Promise.race([Promise.all([document.fonts.ready, ...pictures]), tooSlow]).then(() => {
      if (introState !== 'loading') return;
      introState = 'playing';
      stageIntro();
      intro.classList.remove('is-waiting');
      intro.classList.add('is-lit');
      introRuns.forEach((run) => run.play());
      introRuns[0].finished.then(() => { introTimer = setTimeout(() => finishIntro(false), 260); }, () => {});
    }).catch(() => finishIntro(true));
  }

  function playIntro(replay) {
    clearTimeout(introTimer);
    isReplay = replay;
    if (!isReplay && (reducedMotion || root.classList.contains('skip-intro'))) {
      intro.className = 'is-hidden';
      holdPage(false);
      return;
    }
    root.classList.remove('skip-intro');
    intro.className = isReplay ? 'is-waiting' : '';
    introState = 'waiting';
    document.body.classList.remove('intro-locked');
    intro.style.setProperty('--bar', `${window.innerWidth - root.clientWidth}px`);
    holdPage(true);
    stageIntro();
    if (isReplay) lamp.focus({ preventScroll: true });
    else lightLamp();
  }

  intro.addEventListener('pointermove', (e) => {
    sceneLamp.style.rotate = `${((0.5 - e.clientX / window.innerWidth) * 3).toFixed(2)}deg`;
  });
  intro.addEventListener('click', (e) => {
    if (introState === 'waiting' && !e.target.closest('#intro-skip-btn')) lightLamp();
    else finishIntro(true);
  });
  ['wheel', 'touchmove'].forEach((type) => intro.addEventListener(type, () => finishIntro(true), { passive: true }));
  window.addEventListener('resize', () => {
    if (introState === 'done' || window.innerWidth === stagedWidth) return;
    if (introState === 'playing') finishIntro(true);
    else stageIntro();
  });

  $('replay-intro-btn').addEventListener('click', () => {
    window.scrollTo({ top: 0, behavior: 'instant' });
    playIntro(true);
  });

  // Further down the page she walks as far as the page is scrolled.
  const beyondWalker = document.querySelector('.beyond .walker');
  if (window.ViewTimeline && !reducedMotion) {
    walk(beyondWalker, 3, 0.5, { timeline: new ViewTimeline({ subject: beyondWalker }), fill: 'both' });
  }

  // =========================================================================
  // 3. PORTRAIT, PROJECT FILTER & CERTIFICATES
  // =========================================================================
  $('hero-portrait-btn').addEventListener('click', () => openArtModal(0, [HERO_PORTRAIT]));

  const portfolioFilters = document.querySelectorAll('.portfolio-filter-btn');
  portfolioFilters.forEach((btn) => {
    btn.addEventListener('click', () => {
      const cat = btn.dataset.portCat;
      setPressed(portfolioFilters, (b) => b === btn);
      withTransition('fade', () => {
        document.querySelectorAll('.case-card').forEach((card) => {
          card.hidden = cat !== 'all' && card.dataset.portCat !== cat;
        });
      });
    });
  });

  document.querySelectorAll('[data-cert]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Object.keys(CERTIFICATES).indexOf(btn.dataset.cert);
      if (idx >= 0) openArtModal(idx, Object.values(CERTIFICATES));
    });
  });

  // =========================================================================
  // 4. ATELIER
  // =========================================================================
  let activeArtCat = 'all';
  let artOrder = ARTWORKS.map((_, i) => i);
  let activeArtId = 'impasto';
  let artViewMode = 'spotlight';

  const atelierSpotlight = $('atelier-spotlight');
  const atelierWall = $('atelier-wall');
  const atelierGrid = $('atelier-grid');
  const narrow = window.matchMedia('(max-width: 640px)');

  function getFilteredArtworks() {
    const ordered = artOrder.map((i) => ARTWORKS[i]);
    return activeArtCat === 'all' ? ordered : ordered.filter((a) => a.cat === activeArtCat);
  }

  function activeSpotIdx(list) {
    const idx = list.findIndex((a) => a.id === activeArtId);
    return idx < 0 ? 0 : idx;
  }

  // Hangs the paintings in rows of equal height: every tile grows by its own width-to-height ratio.
  function hangPaintings(container, list, perRow, makeTile) {
    container.innerHTML = '';
    for (let i = 0; i < list.length; i += perRow) {
      const row = document.createElement('div');
      row.className = 'wall-row';
      list.slice(i, i + perRow).forEach((item, k) => {
        const tile = makeTile(item, i + k);
        tile.style.setProperty('--ratio', (item.size[0] / item.size[1]).toFixed(4));
        tile.style.setProperty('--vt', `art-${item.id}`);
        row.appendChild(tile);
      });
      container.appendChild(row);
    }
  }

  function paintingImg(item) {
    return `<img src="${item.src}" width="${item.size[0]}" height="${item.size[1]}" alt="" loading="lazy" decoding="async" />`;
  }

  function updateSpotlight(list) {
    if (!list.length) return;
    const idx = activeSpotIdx(list);
    const item = list[idx];
    activeArtId = item.id;

    const img = $('spotlight-img');
    img.width = item.size[0];
    img.height = item.size[1];
    img.src = item.src;
    img.alt = item.title;
    atelierSpotlight.style.setProperty('--ratio', (item.size[0] / item.size[1]).toFixed(4));
    $('spotlight-title').textContent = item.title;
    $('spotlight-medium').textContent = item.medium;
    $('spotlight-note').textContent = item.note;
    $('spotlight-idx').textContent = `${idx + 1} / ${list.length}`;
    $('spotlight-swatches').innerHTML = item.palette.map((c) => `<span style="background-color:${c}"></span>`).join('');

    atelierWall.querySelectorAll('.tile').forEach((tile, i) => {
      tile.classList.toggle('active', i === idx);
      tile.setAttribute('aria-pressed', String(i === idx));
    });
  }

  function renderAtelier() {
    const list = getFilteredArtworks();
    const isSpotlight = artViewMode === 'spotlight';
    atelierSpotlight.hidden = !isSpotlight;
    atelierGrid.hidden = isSpotlight;
    $('art-view-label').textContent = isSpotlight ? 'Grid' : 'Spotlight';

    if (isSpotlight) {
      atelierGrid.innerHTML = '';
      hangPaintings(atelierWall, list, 4, (item) => {
        const tile = document.createElement('button');
        tile.type = 'button';
        tile.className = 'tile';
        tile.title = item.title;
        tile.setAttribute('aria-label', item.title);
        tile.innerHTML = paintingImg(item);
        tile.addEventListener('click', () => {
          if (activeArtId === item.id) {
            openArtModal(activeSpotIdx(list), list);
            return;
          }
          activeArtId = item.id;
          updateSpotlight(list);
          const box = atelierSpotlight.getBoundingClientRect();
          if (narrow.matches && box.top < 0) atelierSpotlight.scrollIntoView({ block: 'start' });
        });
        return tile;
      });
      updateSpotlight(list);
    } else {
      atelierWall.innerHTML = '';
      hangPaintings(atelierGrid, list, narrow.matches ? 2 : 4, (item, idx) => {
        const tile = document.createElement('button');
        tile.type = 'button';
        tile.className = 'tile';
        tile.innerHTML = `
          ${paintingImg(item)}
          <span class="tile-title">${item.title}</span>
          <span class="tile-medium">${item.medium}</span>
          <span class="tile-note">${item.note}</span>
        `;
        tile.addEventListener('click', () => openArtModal(idx, list));
        return tile;
      });
    }
  }

  function stepSpotlight(step) {
    const list = getFilteredArtworks();
    activeArtId = list[(activeSpotIdx(list) + step + list.length) % list.length].id;
    updateSpotlight(list);
  }

  $('spotlight-inspect-btn').addEventListener('click', () => {
    const list = getFilteredArtworks();
    openArtModal(activeSpotIdx(list), list);
  });
  $('spotlight-prev-btn').addEventListener('click', () => stepSpotlight(-1));
  $('spotlight-next-btn').addEventListener('click', () => stepSpotlight(1));

  $('art-view-toggle').addEventListener('click', () => {
    artViewMode = artViewMode === 'spotlight' ? 'grid' : 'spotlight';
    withTransition('art', renderAtelier);
  });

  const artFilters = document.querySelectorAll('.art-filter-btn');
  artFilters.forEach((btn) => {
    btn.addEventListener('click', () => {
      activeArtCat = btn.dataset.artCat;
      setPressed(artFilters, (b) => b === btn);
      withTransition('art', renderAtelier);
    });
  });

  $('scatter-art-btn').addEventListener('click', () => {
    for (let i = artOrder.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [artOrder[i], artOrder[j]] = [artOrder[j], artOrder[i]];
    }
    withTransition('art', renderAtelier);
  });

  narrow.addEventListener('change', renderAtelier);

  // =========================================================================
  // 5. KITCHEN, MAT & CLIPS
  // =========================================================================
  function makePlate(item, idx) {
    const plate = document.createElement('button');
    plate.type = 'button';
    plate.className = idx === 0 ? 'plate is-main' : 'plate';
    plate.innerHTML = `
      <span class="plate-photo"><img src="${item.src}" alt="" style="object-position:50% ${item.focus}" loading="lazy" decoding="async" /></span>
      <span class="plate-text">
        <span class="plate-title">${item.title}</span>
        <span class="plate-medium">${item.medium}</span>
        <span class="plate-note">${item.note}</span>
      </span>
    `;
    plate.addEventListener('click', () => openArtModal(idx, PASTAS));
    return plate;
  }
  PASTAS.forEach((item, idx) => $(idx === 0 ? 'pasta-featured' : 'pasta-grid').appendChild(makePlate(item, idx)));

  BJJ_PHOTOS.forEach((item, idx) => {
    const photo = document.createElement('button');
    photo.type = 'button';
    photo.className = 'mat-photo';
    photo.innerHTML = `
      <img src="${item.src}" width="720" height="540" alt="" loading="lazy" decoding="async" />
      <span class="mat-cap"><strong>${item.title}</strong> ${item.medium}</span>
    `;
    photo.addEventListener('click', () => openArtModal(idx, BJJ_PHOTOS));
    $('bjj-grid').appendChild(photo);
  });

  const ICONS = {
    play: '<path d="M7 4.5v15l13-7.5z" fill="currentColor"/>',
    pause: '<path d="M7 4.5h3.5v15H7zM13.5 4.5H17v15h-3.5z" fill="currentColor"/>',
    soundOn: '<path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z" fill="currentColor"/><path d="M15.5 9a4.2 4.2 0 0 1 0 6M18 6.5a7.8 7.8 0 0 1 0 11" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
    soundOff: '<path d="M4 9.5v5h3.5L12 18.5v-13L7.5 9.5z" fill="currentColor"/><path d="m16 9.5 5 5m0-5-5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
  };

  function setIconButton(btn, icon, label) {
    btn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true">${ICONS[icon]}</svg>`;
    btn.setAttribute('aria-label', label);
    btn.title = label;
  }

  // The snowboard clips loop silently while they are on screen. Each one can be paused or given its sound.
  const loops = Array.from(document.querySelectorAll('video[data-loop]'));
  const loopWatcher = new IntersectionObserver((entries) => {
    entries.forEach(({ target, isIntersecting }) => {
      if (!isIntersecting) target.pause();
      else if (target.dataset.stopped !== 'true') target.play().catch(() => {});
    });
  }, { threshold: 0.35 });

  loops.forEach((video) => {
    video.controls = false;
    video.muted = true;
    if (reducedMotion) video.dataset.stopped = 'true';

    const bar = document.createElement('div');
    bar.className = 'clip-controls';
    const playBtn = document.createElement('button');
    const soundBtn = document.createElement('button');
    playBtn.type = soundBtn.type = 'button';
    bar.append(playBtn, soundBtn);
    video.after(bar);

    const name = video.getAttribute('aria-label');
    const sync = () => {
      setIconButton(playBtn, video.paused ? 'play' : 'pause', `${video.paused ? 'Play' : 'Pause'} ${name}`);
      setIconButton(soundBtn, video.muted ? 'soundOff' : 'soundOn', `${video.muted ? 'Turn on' : 'Turn off'} sound of ${name}`);
    };
    ['play', 'pause', 'volumechange'].forEach((type) => video.addEventListener(type, sync));
    sync();

    playBtn.addEventListener('click', () => {
      video.dataset.stopped = String(!video.paused);
      if (video.paused) video.play().catch(() => {});
      else video.pause();
    });
    soundBtn.addEventListener('click', () => {
      const turnOn = video.muted;
      if (turnOn) loops.forEach((v) => { v.muted = true; });
      video.muted = !turnOn;
      if (turnOn && video.paused) {
        video.dataset.stopped = 'false';
        video.play().catch(() => {});
      }
    });
    loopWatcher.observe(video);
  });

  document.querySelectorAll('[data-drive-embed]').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('guitar-drive-stage').innerHTML =
        `<iframe src="${btn.dataset.driveEmbed}" title="J-POP Cover (Jun 2026)" allow="autoplay; fullscreen" allowfullscreen></iframe>`;
    });
  });

  // =========================================================================
  // 6. LIGHTBOX
  // =========================================================================
  const artModal = $('art-modal');
  let activeModalList = ARTWORKS;
  let currentModalIdx = 0;

  function openArtModal(idx, listRef) {
    if (listRef) activeModalList = listRef;
    currentModalIdx = (idx + activeModalList.length) % activeModalList.length;
    const item = activeModalList[currentModalIdx];

    const imgEl = $('art-modal-img');
    imgEl.src = item.src;
    imgEl.alt = item.title;
    // The scans are small, so a painting may be shown a little above its own size.
    imgEl.style.width = item.size
      ? `min(100%, ${Math.round(item.size[0] * 1.4)}px, calc(var(--stage-height) * ${(item.size[0] / item.size[1]).toFixed(4)}))`
      : '';
    $('art-modal-tag').textContent = item.medium;
    $('art-modal-title').textContent = item.title;
    $('art-modal-note').textContent = item.note;
    $('art-modal-idx').textContent = `${currentModalIdx + 1} / ${activeModalList.length}`;
    artModal.classList.toggle('is-single', activeModalList.length === 1);

    $('art-modal-palette-wrap').hidden = !item.palette;
    const palEl = $('art-modal-palette');
    palEl.innerHTML = '';
    (item.palette || []).forEach((hex) => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'palette-chip';
      chip.setAttribute('aria-label', `Copy ${hex}`);
      chip.innerHTML = `<span class="palette-dab" style="background-color:${hex}"></span><span>${hex}</span>`;
      chip.addEventListener('click', () => {
        const label = chip.lastElementChild;
        Promise.resolve(navigator.clipboard?.writeText(hex)).then(
          () => { label.textContent = 'Copied'; },
          () => { label.textContent = 'Not copied'; }
        );
        setTimeout(() => { label.textContent = hex; }, 1200);
      });
      palEl.appendChild(chip);
    });

    if (!artModal.open) {
      artModal.showModal();
      document.body.classList.add('modal-open');
    }
  }

  // <dialog> closes on Escape, keeps focus inside and gives it back to the button that opened it.
  artModal.addEventListener('close', () => document.body.classList.remove('modal-open'));
  artModal.addEventListener('click', (e) => { if (e.target === artModal || e.target.classList.contains('lightbox-stage')) artModal.close(); });
  $('art-modal-close').addEventListener('click', () => artModal.close());
  $('art-prev-btn').addEventListener('click', () => openArtModal(currentModalIdx - 1));
  $('art-next-btn').addEventListener('click', () => openArtModal(currentModalIdx + 1));

  // =========================================================================
  // 7. THEME, MOBILE NAV & SCROLL SPY
  // =========================================================================
  const themeBtn = $('theme-toggle');
  const themePicks = document.querySelectorAll('[data-theme-pick]');
  const themeColor = document.querySelector('meta[name="theme-color"]');

  function applyTheme(dark) {
    root.classList.toggle('dark-atelier', dark);
    $('icon-sun').style.display = dark ? 'block' : 'none';
    $('icon-moon').style.display = dark ? 'none' : 'block';
    themeBtn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
    setPressed(themePicks, (b) => (b.dataset.themePick === 'dark') === dark);
    setBarColor(false);
  }

  // Colour of the browser's own bar on phones: the entrance is black in both themes.
  function setBarColor(entrance) {
    themeColor.content = entrance || root.classList.contains('dark-atelier') ? '#100c13' : '#04345a';
  }

  function chooseTheme(dark) {
    if (root.classList.contains('dark-atelier') === dark) return;
    withTransition('paint', () => applyTheme(dark));
    try { localStorage.setItem('hw_theme', dark ? 'dark' : 'light'); } catch (_) {}
  }

  themeBtn.addEventListener('click', () => chooseTheme(!root.classList.contains('dark-atelier')));
  themePicks.forEach((btn) => btn.addEventListener('click', () => chooseTheme(btn.dataset.themePick === 'dark')));
  applyTheme(root.classList.contains('dark-atelier'));

  const siteHeader = $('site-header');
  const mobileNavBtn = $('mobile-nav-btn');
  const mobileDrawer = $('mobile-nav');

  function setDrawer(open) {
    mobileDrawer.classList.toggle('open', open);
    mobileNavBtn.setAttribute('aria-expanded', String(open));
  }
  mobileNavBtn.addEventListener('click', () => setDrawer(!mobileDrawer.classList.contains('open')));
  mobileDrawer.querySelectorAll('a').forEach((link) => link.addEventListener('click', () => setDrawer(false)));

  const scrollBar = $('scroll-progress');
  const heroEl = $('hero');
  const navItems = Array.from(document.querySelectorAll('.primary-nav a[data-section]'));
  const sectionEls = navItems.map((a) => $(a.dataset.section)).filter(Boolean);

  function onScroll() {
    const docH = root.scrollHeight - window.innerHeight;
    scrollBar.style.transform = `scaleX(${docH > 0 ? Math.min(1, window.scrollY / docH).toFixed(4) : 0})`;
    siteHeader.classList.toggle('on-hero', window.scrollY < heroEl.offsetHeight - 120);

    let activeId = '';
    for (const sec of sectionEls) {
      if (window.scrollY >= sec.offsetTop - 180) activeId = sec.id;
    }
    navItems.forEach((a) => a.classList.toggle('active-nav', a.dataset.section === activeId));
  }
  window.addEventListener('scroll', onScroll, { passive: true });

  window.addEventListener('keydown', (e) => {
    if (introState !== 'done') {
      if (e.key === 'Escape') finishIntro(true);
      else if ((e.key === 'Enter' || e.key === ' ') && !intro.contains(document.activeElement)) {
        e.preventDefault();
        intro.click();
      }
      return;
    }
    if (artModal.open) {
      if (e.key === 'ArrowLeft') openArtModal(currentModalIdx - 1);
      else if (e.key === 'ArrowRight') openArtModal(currentModalIdx + 1);
    } else if (e.key === 'Escape' && mobileDrawer.classList.contains('open')) {
      setDrawer(false);
      mobileNavBtn.focus();
    }
  });

  // =========================================================================
  // 8. INIT
  // =========================================================================
  renderAtelier();
  playIntro(false);
  onScroll();
})();
