(function () {
  "use strict";

  var body = document.querySelector(".article-body");
  if (!body) return;

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* 顶部阅读进度条 */
  var progress = document.querySelector("[data-reading-progress]");
  var start = 0;
  var span = 1;

  function measure() {
    var rect = body.getBoundingClientRect();
    start = rect.top + window.scrollY;
    span = Math.max(1, body.offsetHeight - window.innerHeight * 0.6);
  }

  function updateProgress() {
    if (!progress) return;
    var ratio = (window.scrollY - start) / span;
    ratio = Math.max(0, Math.min(1, ratio));
    progress.style.width = (ratio * 100).toFixed(2) + "%";
  }

  /* 目录高亮当前小节 */
  var toc = document.querySelector("[data-toc]");
  var tocLinks = toc ? Array.prototype.slice.call(toc.querySelectorAll('a[href^="#"]')) : [];
  var tocTargets = tocLinks.map(function (link) {
    var id = decodeURIComponent(link.hash.slice(1));
    return document.getElementById(id);
  }).filter(Boolean);

  function updateToc() {
    if (!tocTargets.length) return;
    var offset = 120;
    var current = null;
    tocTargets.forEach(function (target) {
      if (target.getBoundingClientRect().top <= offset) current = target;
    });
    tocLinks.forEach(function (link) {
      var active = current && decodeURIComponent(link.hash.slice(1)) === current.id;
      link.classList.toggle("is-active", Boolean(active));
      if (active) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });
  }

  var ticking = false;
  function onScroll() {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(function () {
      updateProgress();
      updateToc();
      toggleTopButton();
      ticking = false;
    });
  }

  /* 标题锚点 */
  body.querySelectorAll("h2[id], h3[id]").forEach(function (heading) {
    var anchor = document.createElement("a");
    anchor.className = "heading-anchor";
    anchor.href = "#" + heading.id;
    anchor.textContent = "#";
    anchor.setAttribute("aria-label", "链接到本节：" + heading.textContent.trim());
    heading.appendChild(anchor);
  });

  /* 代码块复制按钮 */
  body.querySelectorAll("pre > code").forEach(function (code) {
    var pre = code.parentElement;
    if (pre.querySelector(".copy-code")) return;
    var button = document.createElement("button");
    button.type = "button";
    button.className = "copy-code";
    button.textContent = "复制";
    button.setAttribute("aria-label", "复制这段代码");
    button.addEventListener("click", function () {
      var text = code.textContent;
      var done = function () {
        button.textContent = "已复制";
        window.setTimeout(function () { button.textContent = "复制"; }, 1600);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done);
      } else {
        var area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        try { document.execCommand("copy"); done(); } catch (error) { /* 忽略复制失败 */ }
        document.body.removeChild(area);
      }
    });
    pre.appendChild(button);
  });

  /* 回到顶部 */
  var topButton = document.createElement("button");
  topButton.type = "button";
  topButton.className = "to-top";
  topButton.textContent = "回到顶部";
  topButton.hidden = true;
  topButton.addEventListener("click", function () {
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  });
  document.body.appendChild(topButton);

  function toggleTopButton() {
    topButton.hidden = window.scrollY < 700;
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", function () {
    measure();
    onScroll();
  });
  measure();
  updateProgress();
  updateToc();
  toggleTopButton();
})();
