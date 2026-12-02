(function () {
  const STORAGE_KEY = "allrack-console-theme";

  function getTheme() {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
    return "dark";
  }

  function applyTheme(theme) {
    const root = document.documentElement;
    if (theme === "light") {
      root.dataset.theme = "light";
      root.setAttribute("data-hatch-host-theme", "light");
      root.setAttribute("data-hatch-color-scheme", "light");
    } else {
      root.dataset.theme = "dark";
      root.setAttribute("data-hatch-host-theme", "dark");
      root.setAttribute("data-hatch-color-scheme", "dark");
    }
    const btn = document.getElementById("allrack-theme-toggle");
    if (btn) {
      const isLight = theme === "light";
      btn.setAttribute("aria-label", isLight ? "Switch to dark mode" : "Switch to light mode");
      btn.setAttribute("title", isLight ? "Dark mode" : "Light mode");
      btn.innerHTML = isLight
        ? '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>'
        : '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>';
    }
  }

  function mountToggle() {
    if (document.getElementById("allrack-theme-toggle")) return;
    const style = document.createElement("style");
    style.textContent =
      "#allrack-theme-toggle{position:fixed;z-index:99999;right:18px;bottom:18px;width:48px;height:48px;border-radius:50%;border:1px solid rgba(255,255,255,.22);background:#1e4fe0;color:#fff;box-shadow:0 6px 24px rgba(14,26,56,.35);cursor:pointer;display:flex;align-items:center;justify-content:center;transition:transform .15s,background .15s}#allrack-theme-toggle:hover{transform:scale(1.05);background:#173fae}html[data-theme=light] #allrack-theme-toggle{border-color:#d3daea;box-shadow:0 6px 20px rgba(14,26,56,.12)}";
    document.head.appendChild(style);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "allrack-theme-toggle";
    document.body.appendChild(btn);

    btn.addEventListener("click", () => {
      const next = getTheme() === "light" ? "dark" : "light";
      localStorage.setItem(STORAGE_KEY, next);
      applyTheme(next);
    });

    applyTheme(getTheme());
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountToggle);
  } else {
    mountToggle();
  }
})();