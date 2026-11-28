(function () {
  const btn = document.getElementById('cs-theme-btn');
  function sync(dark) {
    document.documentElement.classList.toggle('dark-atelier', dark);
    if (btn) btn.setAttribute('aria-pressed', String(dark));
  }
  let initialDark = true;
  try {
    if (localStorage.getItem('hw_theme') === 'light') initialDark = false;
  } catch (_) {}
  sync(initialDark);
  if (btn) {
    btn.addEventListener('click', () => {
      const dark = !document.documentElement.classList.contains('dark-atelier');
      sync(dark);
      try { localStorage.setItem('hw_theme', dark ? 'dark' : 'light'); } catch (_) {}
    });
  }
})();
