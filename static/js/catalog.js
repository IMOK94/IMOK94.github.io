(() => {
  const catalog = document.querySelector("[data-catalog]");
  if (!catalog) return;

  const search = catalog.querySelector("input[type=search]");
  const posts = Array.from(catalog.querySelectorAll("[data-post]"));
  const buttons = Array.from(catalog.querySelectorAll("[data-filter]"));
  const count = catalog.querySelector("[data-count]");
  const empty = catalog.querySelector("[data-empty]");
  const normalize = value => value.normalize("NFKC").trim().toLowerCase();
  const index = posts.map(post => normalize(post.dataset.search));
  let topic = "";

  function showResults() {
    const words = normalize(search.value).split(/\s+/).filter(Boolean);
    let shown = 0;
    posts.forEach((post, i) => {
      const matchesTopic = !topic || post.dataset.topic === topic;
      const matchesText = words.every(word => index[i].includes(word));
      post.hidden = !(matchesTopic && matchesText);
      if (!post.hidden) shown++;
    });
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.filter === topic));
    }
    count.textContent = `共 ${shown} 篇文章`;
    empty.hidden = shown > 0;
  }

  function readUrl() {
    const url = new URL(location.href);
    const selected = url.searchParams.get("topic");
    topic = buttons.some(button => button.dataset.filter === selected) ? selected : "";
    search.value = url.searchParams.get("q") || "";
    showResults();
  }

  function applyFilters() {
    const url = new URL(location.href);
    for (const [key, value] of [["q", search.value.trim()], ["topic", topic]]) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    history.replaceState(null, "", url);
    showResults();
  }

  for (const button of buttons) {
    button.addEventListener("click", () => {
      topic = button.dataset.filter;
      applyFilters();
    });
  }
  search.addEventListener("input", applyFilters);
  catalog.querySelector("[data-reset]").addEventListener("click", () => {
    topic = "";
    search.value = "";
    applyFilters();
    search.focus();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "/" && !event.ctrlKey && !event.metaKey && !event.altKey && !event.isComposing &&
        !event.target.closest("input, textarea, select, [contenteditable=true]")) {
      event.preventDefault();
      search.focus();
    }
  });
  window.addEventListener("popstate", readUrl);
  readUrl();
  catalog.querySelector("[data-tools]").hidden = false;
})();
