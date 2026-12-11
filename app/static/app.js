// Shared by every page. No inline handlers, so the CSP can forbid inline scripts.
document.addEventListener("submit", (e) => {
  const msg = e.target.dataset && e.target.dataset.confirm;
  if (msg && !window.confirm(msg)) e.preventDefault();
}, true);
