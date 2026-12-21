(() => {
  const catalog = document.querySelector("[data-catalog]");
  if (!catalog) return;

  const search = catalog.querySelector("input[type=search]");
  const posts = Array.from(catalog.querySelectorAll("[data-post]"));
  const buttons = Array.from(catalog.querySelectorAll("[data-filter]"));
  const count = catalog.querySelector("[data-count]");
  const empty = catalog.querySelector("[data-empty]");
  const retry = catalog.querySelector("[data-retry]");
  const normalize = value => value.normalize("NFKC").toLowerCase();
  const entries = posts.map(post => ({
    post,
    path: post.querySelector(".row-title a").getAttribute("href"),
    metadata: normalize(post.dataset.search),
    summary: post.querySelector(".row-summary"),
    body: ""
  }));
  let state = "idle";
  let topic = "";

  async function loadBodies() {
    state = "loading";
    try {
      const response = await fetch(catalog.dataset.index);
      if (!response.ok) throw new Error("Search index unavailable");
      const bodies = await response.json();
      for (const entry of entries) {
        entry.text = bodies[entry.path];
        entry.body = normalize(entry.text);
      }
      state = "ready";
    } catch {
      state = "failed";
    }
    // The query and topic may have changed while the index was downloading.
    showResults();
  }

  function showExcerpt(entry, word) {
    const offset = entry.body.indexOf(word);
    const end = offset + word.length;
    const start = Math.max(0, offset - 34);
    const stop = end + 58;
    // Preserve the original case and punctuation when normalization kept the offsets.
    const text = entry.text.length === entry.body.length ? entry.text : entry.body;
    const excerpt = document.createElement("p");
    excerpt.className = "row-summary row-excerpt";
    const mark = document.createElement("mark");
    mark.textContent = text.slice(offset, end);
    excerpt.append((start ? "…" : "") + text.slice(start, offset), mark,
      text.slice(end, stop) + (stop < text.length ? "…" : ""));
    entry.post.querySelector(".row-content").append(excerpt);
  }

  function showResults() {
    const words = normalize(search.value).split(/\s+/).filter(Boolean);
    if (words.length && state === "idle") loadBodies();
    const loading = words.length > 0 && state === "loading";
    const failed = words.length > 0 && state === "failed";
    let shown = 0;
    for (const entry of entries) {
      const { post, metadata, summary, body } = entry;
      const matchesTopic = !topic || post.dataset.topic === topic;
      const bodyTerms = words.filter(word => !metadata.includes(word));
      const matchesText = bodyTerms.every(word => state === "ready" && body.includes(word));
      post.hidden = !(matchesTopic && matchesText);
      if (post.hidden) continue;
      shown++;
      post.querySelector(".row-excerpt")?.remove();
      if (summary) summary.hidden = bodyTerms.length > 0;
      if (bodyTerms.length) showExcerpt(entry, bodyTerms[0]);
    }
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.filter === topic));
    }
    count.textContent = loading ? "正在搜索正文…" : failed
      ? `正文加载失败，仅搜索标题、主题、标签和摘要，找到 ${shown} 篇文章。`
      : `共 ${shown} 篇文章`;
    retry.hidden = !failed;
    empty.hidden = shown > 0 || loading || failed;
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
  retry.addEventListener("click", () => {
    state = "idle";
    showResults();
  });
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
  if (location.hash === "#catalog-search") search.focus();
})();
