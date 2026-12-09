/* Optional enhancement: all model forms still work when JavaScript is unavailable. */
(() => {
  "use strict";
  const valid = value => value === "dark" || value === "light";
  const themed = (raw, value) => {
    const url = new URL(raw, window.location.href);
    if (url.origin !== window.location.origin) return raw;
    url.searchParams.set("theme", value);
    return url.pathname + url.search + url.hash;
  };
  const apply = value => {
    if (!valid(value)) return;
    document.documentElement.dataset.theme = value;
    document.querySelectorAll('.theme-switch button[name="value"]').forEach(button => {
      button.setAttribute("aria-pressed", String(button.value === value));
    });
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = value === "dark" ? "#0d1612" : "#f4f6f1";
    // Keep preference in URLs, so navigation also works behind cookie-filtering proxies.
    document.querySelectorAll("a[href], form[action]").forEach(element => {
      const attribute = element.tagName === "FORM" ? "action" : "href";
      element.setAttribute(attribute, themed(element.getAttribute(attribute), value));
    });
    document.querySelectorAll('.theme-switch input[name="next"]').forEach(input => {
      input.value = themed(input.value, value);
    });
    document.querySelectorAll('img[src]').forEach(image => {
      const url = new URL(image.src, window.location.href);
      if (url.origin === window.location.origin && ["/errors.png", "/importance.png"].includes(url.pathname)) {
        const source = themed(image.src, value);
        if (image.getAttribute("src") !== source) image.setAttribute("src", source);
      }
    });
    try { window.history.replaceState(window.history.state, "", themed(window.location.href, value)); } catch (_) {}
    try { window.localStorage.setItem("bikepulse_theme", value); } catch (_) {}
  };
  window.BikePulseTheme = { apply };
  document.querySelectorAll(".theme-switch").forEach(form => {
    form.addEventListener("submit", event => {
      const value = event.submitter && event.submitter.value;
      if (!valid(value)) return; // Normal HTML submission remains the fallback.
      event.preventDefault();
      apply(value);
    });
  });
  // An explicit theme in a shared URL takes precedence over a saved browser choice.
  const explicit = new URL(window.location.href).searchParams.get("theme");
  let saved;
  try { saved = window.localStorage.getItem("bikepulse_theme"); } catch (_) {}
  apply(valid(explicit) ? explicit : valid(saved) ? saved : document.documentElement.dataset.theme);
})();
