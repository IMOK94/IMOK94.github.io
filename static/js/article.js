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

  /* 图片放大查看 */
  var zoomImages = Array.prototype.slice.call(body.querySelectorAll("img")).filter(function (img) {
    return !img.closest("a") && !img.classList.contains("no-lightbox");
  });

  if (zoomImages.length) {
    var lightbox = document.createElement("div");
    lightbox.className = "lightbox";
    lightbox.hidden = true;
    lightbox.setAttribute("role", "dialog");
    lightbox.setAttribute("aria-modal", "true");
    lightbox.setAttribute("aria-label", "图片查看");
    lightbox.innerHTML = [
      '<div class="lightbox-toolbar">',
      '<button type="button" data-lightbox-zoom-out aria-label="缩小">−</button>',
      '<button type="button" data-lightbox-reset aria-label="恢复原始大小">1:1</button>',
      '<button type="button" data-lightbox-zoom-in aria-label="放大">+</button>',
      '<button type="button" data-lightbox-close aria-label="关闭图片查看">×</button>',
      "</div>",
      '<div class="lightbox-stage" data-lightbox-stage><img data-lightbox-image alt=""></div>',
      '<p class="lightbox-caption" data-lightbox-caption></p>',
      '<p class="lightbox-hint">滚轮、双击或双指缩放，放大后可拖动</p>',
    ].join("");
    document.body.appendChild(lightbox);

    var lbImage = lightbox.querySelector("[data-lightbox-image]");
    var lbStage = lightbox.querySelector("[data-lightbox-stage]");
    var lbCaption = lightbox.querySelector("[data-lightbox-caption]");
    var zoomOut = lightbox.querySelector("[data-lightbox-zoom-out]");
    var zoomReset = lightbox.querySelector("[data-lightbox-reset]");
    var zoomIn = lightbox.querySelector("[data-lightbox-zoom-in]");
    var closeButton = lightbox.querySelector("[data-lightbox-close]");
    var focusables = [zoomOut, zoomReset, zoomIn, closeButton];

    var scale = 1;
    var offsetX = 0;
    var offsetY = 0;
    var dragging = false;
    var dragged = false;
    var dragStartX = 0;
    var dragStartY = 0;
    var originX = 0;
    var originY = 0;
    var lastFocus = null;
    var pressTarget = null;
    var pointers = new Map();
    var pinchStartDistance = 0;
    var pinchStartScale = 1;
    var MIN_SCALE = 0.5;
    var MAX_SCALE = 6;
    var STEP = 1.5;

    function canPan() {
      return scale > 1 ||
        lbImage.offsetWidth * scale > lbStage.clientWidth + 1 ||
        lbImage.offsetHeight * scale > lbStage.clientHeight + 1;
    }

    function clampOffsets() {
      var maxX = Math.max(0, (lbImage.offsetWidth * scale - lbStage.clientWidth) / 2);
      var maxY = Math.max(0, (lbImage.offsetHeight * scale - lbStage.clientHeight) / 2);
      offsetX = Math.min(maxX, Math.max(-maxX, offsetX));
      offsetY = Math.min(maxY, Math.max(-maxY, offsetY));
    }

    function applyTransform(animate) {
      clampOffsets();
      lbImage.style.transition = animate && !reduceMotion ? "transform .16s ease" : "none";
      lbImage.style.transform = "translate(" + offsetX + "px," + offsetY + "px) scale(" + scale + ")";
      lbImage.style.cursor = canPan() ? "grab" : "zoom-in";
    }

    function setScale(next, animate) {
      scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, next));
      if (scale <= 1) {
        offsetX = 0;
        offsetY = 0;
      }
      applyTransform(animate);
    }

    function resetView(animate) {
      scale = 1;
      offsetX = 0;
      offsetY = 0;
      applyTransform(animate);
    }

    function openLightbox(img) {
      lastFocus = document.activeElement;
      lbImage.src = img.currentSrc || img.src;
      lbImage.alt = img.alt || "";
      lbCaption.textContent = img.alt || "";
      lbCaption.hidden = !img.alt;
      resetView(false);
      lightbox.hidden = false;
      document.body.classList.add("lightbox-open");
      closeButton.focus();
    }

    function closeLightbox() {
      lightbox.hidden = true;
      document.body.classList.remove("lightbox-open");
      lbImage.removeAttribute("src");
      if (lastFocus && lastFocus.focus) lastFocus.focus();
    }

    zoomImages.forEach(function (img) {
      img.classList.add("zoomable-image");
      img.setAttribute("tabindex", "0");
      img.setAttribute("role", "button");
      img.setAttribute("aria-label", "放大查看" + (img.alt ? "：" + img.alt : ""));
      img.addEventListener("click", function () {
        openLightbox(img);
      });
      img.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openLightbox(img);
        }
      });
    });

    zoomIn.addEventListener("click", function () { setScale(scale * STEP, true); });
    zoomOut.addEventListener("click", function () { setScale(scale / STEP, true); });
    zoomReset.addEventListener("click", function () { resetView(true); });
    closeButton.addEventListener("click", closeLightbox);

    lightbox.addEventListener("click", function (event) {
      if (event.target === lightbox) closeLightbox();
    });

    lbStage.addEventListener("wheel", function (event) {
      event.preventDefault();
      setScale(scale * Math.exp(-event.deltaY * 0.0015), false);
    }, { passive: false });

    lbStage.addEventListener("click", function () {
      if (dragged) {
        dragged = false;
        return;
      }
      if (pressTarget !== lbImage) closeLightbox();
    });

    lbStage.addEventListener("dblclick", function (event) {
      if (event.target !== lbImage) return;
      event.preventDefault();
      setScale(scale > 1.05 ? 1 : 2.5, true);
    });

    function pointerDistance() {
      var points = Array.from(pointers.values());
      return Math.hypot(points[0].x - points[1].x, points[0].y - points[1].y);
    }

    lbStage.addEventListener("pointerdown", function (event) {
      pressTarget = event.target;
      pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (lbStage.setPointerCapture) {
        try { lbStage.setPointerCapture(event.pointerId); } catch (error) { /* 忽略无效指针 */ }
      }
      if (pointers.size === 2) {
        dragging = false;
        dragged = true;
        pinchStartDistance = pointerDistance();
        pinchStartScale = scale;
        return;
      }
      if (!canPan() || event.button !== 0) return;
      dragging = true;
      dragged = false;
      dragStartX = event.clientX;
      dragStartY = event.clientY;
      originX = offsetX;
      originY = offsetY;
      lbImage.style.cursor = "grabbing";
    });

    lbStage.addEventListener("pointermove", function (event) {
      if (pointers.has(event.pointerId)) {
        pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      }
      if (pointers.size === 2 && pinchStartDistance > 0) {
        setScale(pinchStartScale * pointerDistance() / pinchStartDistance, false);
        return;
      }
      if (!dragging) return;
      var dx = event.clientX - dragStartX;
      var dy = event.clientY - dragStartY;
      if (Math.abs(dx) + Math.abs(dy) > 3) dragged = true;
      offsetX = originX + dx;
      offsetY = originY + dy;
      applyTransform(false);
    });

    function endDrag(event) {
      pointers.delete(event.pointerId);
      if (pointers.size < 2) pinchStartDistance = 0;
      if (!dragging) return;
      dragging = false;
      lbImage.style.cursor = canPan() ? "grab" : "zoom-in";
      if (lbStage.releasePointerCapture) {
        try { lbStage.releasePointerCapture(event.pointerId); } catch (error) { /* 忽略无效指针 */ }
      }
    }

    lbStage.addEventListener("pointerup", endDrag);
    lbStage.addEventListener("pointercancel", endDrag);

    document.addEventListener("keydown", function (event) {
      if (lightbox.hidden) return;
      if (event.key === "Escape") {
        event.preventDefault();
        closeLightbox();
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        setScale(scale * STEP, true);
      } else if (event.key === "-") {
        event.preventDefault();
        setScale(scale / STEP, true);
      } else if (event.key === "0") {
        event.preventDefault();
        resetView(true);
      } else if (event.key === "Tab") {
        var first = focusables[0];
        var last = focusables[focusables.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    });
  }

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
