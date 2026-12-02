(function () {
  "use strict";

  var prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------------------------------------------
     1. Reading progress hairline (post pages)
     ------------------------------------------------------------------ */
  var progressBar = document.querySelector("[data-writing-progress]");
  if (progressBar) {
    var progressTicking = false;
    var updateProgress = function () {
      var doc = document.documentElement;
      var scrollable = doc.scrollHeight - window.innerHeight;
      var ratio = scrollable > 0 ? Math.min(1, Math.max(0, window.scrollY / scrollable)) : 0;
      progressBar.style.transform = "scaleX(" + ratio.toFixed(4) + ")";
      progressTicking = false;
    };
    window.addEventListener("scroll", function () {
      if (!progressTicking) {
        progressTicking = true;
        window.requestAnimationFrame(updateProgress);
      }
    }, { passive: true });
    updateProgress();
  }

  /* ------------------------------------------------------------------
     2. Graceful scroll reveal
     ------------------------------------------------------------------ */
  var revealNodes = Array.prototype.slice.call(document.querySelectorAll("[data-writing-reveal]"));
  if (revealNodes.length) {
    if (prefersReduced || !("IntersectionObserver" in window)) {
      revealNodes.forEach(function (el) { el.classList.add("is-visible"); });
    } else {
      var deferredNodes = [];
      revealNodes.forEach(function (el) {
        var rect = el.getBoundingClientRect();
        if (rect.top < window.innerHeight * 0.98) {
          el.classList.add("is-visible");
        } else {
          deferredNodes.push(el);
        }
      });

      if (deferredNodes.length) {
        document.documentElement.classList.add("has-writing-motion");
        var revealObserver = new IntersectionObserver(function (entries, obs) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting) {
              entry.target.classList.add("is-visible");
              obs.unobserve(entry.target);
            }
          });
        }, { rootMargin: "120px 0px 120px 0px", threshold: 0.02 });

        deferredNodes.forEach(function (el) {
          revealObserver.observe(el);
        });
      }
    }
  }

  /* ------------------------------------------------------------------
     3. Editorial Photo Lightbox (all writing posts)
     ------------------------------------------------------------------ */
  var lightbox = document.getElementById("writing-lightbox");
  if (lightbox) {
    var galleryImgs = Array.prototype.slice.call(
      document.querySelectorAll(".writing-post__cover img, .writing-post img")
    ).filter(function (img) {
      return img.getAttribute("src") && !img.closest(".oki-voyage__map") && !img.closest(".oki-horse-game");
    });

    if (galleryImgs.length) {
      var lbImg = lightbox.querySelector("[data-lightbox-img]");
      var lbText = lightbox.querySelector("[data-lightbox-text]");
      var lbCount = lightbox.querySelector("[data-lightbox-count]");
      var lbClose = lightbox.querySelector("[data-lightbox-close]");
      var lbPrev = lightbox.querySelector("[data-lightbox-prev]");
      var lbNext = lightbox.querySelector("[data-lightbox-next]");
      var currentIdx = 0;
      var lastFocus = null;

      var renderLightbox = function (idx) {
        currentIdx = (idx + galleryImgs.length) % galleryImgs.length;
        var img = galleryImgs[currentIdx];
        var figure = img.closest("figure");
        var captionEl = figure ? figure.querySelector(".oki-photo__caption-text, figcaption") : null;
        var caption = img.getAttribute("data-lightbox-caption") || (captionEl ? captionEl.textContent.trim() : "") || img.getAttribute("alt") || "";
        lbImg.src = img.currentSrc || img.src;
        lbImg.alt = img.getAttribute("alt") || "";
        lbText.textContent = caption;
        lbCount.textContent = (currentIdx + 1) + " / " + galleryImgs.length;
        lbPrev.hidden = galleryImgs.length < 2;
        lbNext.hidden = galleryImgs.length < 2;
      };

      var openLightbox = function (idx) {
        lastFocus = document.activeElement;
        renderLightbox(idx);
        lightbox.hidden = false;
        window.requestAnimationFrame(function () {
          lightbox.classList.add("is-open");
        });
        document.body.style.overflow = "hidden";
        lbClose.focus();
      };

      var closeLightbox = function () {
        lightbox.classList.remove("is-open");
        document.body.style.overflow = "";
        window.setTimeout(function () {
          lightbox.hidden = true;
          if (lastFocus && typeof lastFocus.focus === "function") {
            lastFocus.focus();
          }
        }, prefersReduced ? 0 : 180);
      };

      galleryImgs.forEach(function (img, idx) {
        img.classList.add("is-zoomable");
        img.setAttribute("tabindex", "0");
        img.setAttribute("role", "button");
        img.addEventListener("click", function () { openLightbox(idx); });
        img.addEventListener("keydown", function (e) {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openLightbox(idx);
          }
        });
      });

      lbClose.addEventListener("click", closeLightbox);
      lbPrev.addEventListener("click", function () { renderLightbox(currentIdx - 1); });
      lbNext.addEventListener("click", function () { renderLightbox(currentIdx + 1); });
      lightbox.addEventListener("click", function (e) {
        if (e.target === lightbox) closeLightbox();
      });

      document.addEventListener("keydown", function (e) {
        if (lightbox.hidden) return;
        if (e.key === "Escape") closeLightbox();
        else if (e.key === "ArrowLeft") renderLightbox(currentIdx - 1);
        else if (e.key === "ArrowRight") renderLightbox(currentIdx + 1);
      });
    }
  }

  /* ------------------------------------------------------------------
     4. Oki Islands Immersive Story Suite
     ------------------------------------------------------------------ */
  if (!document.body.classList.contains("writing-theme--oki")) return;

  // 4a. Interactive SVG map pins + route card hover cross-highlight
  var mapPins = Array.prototype.slice.call(document.querySelectorAll(".oki-map__pin[data-target]"));
  var routeLinks = Array.prototype.slice.call(document.querySelectorAll(".oki-route a[data-route-id]"));

  var jumpToSection = function (id) {
    var target = document.getElementById(id);
    if (!target) return;
    target.scrollIntoView({ behavior: prefersReduced ? "auto" : "smooth", block: "start" });
  };

  mapPins.forEach(function (pin) {
    var targetId = pin.getAttribute("data-target");
    pin.addEventListener("click", function () { jumpToSection(targetId); });
    pin.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        jumpToSection(targetId);
      }
    });
    pin.addEventListener("mouseenter", function () {
      routeLinks.forEach(function (a) {
        a.classList.toggle("is-hovered", a.getAttribute("data-route-id") === targetId);
      });
    });
    pin.addEventListener("mouseleave", function () {
      routeLinks.forEach(function (a) { a.classList.remove("is-hovered"); });
    });
  });

  routeLinks.forEach(function (link) {
    var targetId = link.getAttribute("data-route-id");
    link.addEventListener("mouseenter", function () {
      mapPins.forEach(function (p) {
        p.classList.toggle("is-highlighted", p.getAttribute("data-target") === targetId);
      });
    });
    link.addEventListener("mouseleave", function () {
      mapPins.forEach(function (p) { p.classList.remove("is-highlighted"); });
    });
  });

  // 4b. Scroll-synced ambient sky/sea mood + floating telemetry compass
  var markers = Array.prototype.slice.call(document.querySelectorAll(".oki-chapter-marker[data-oki-mood]"));
  var telemetry = document.querySelector("[data-oki-telemetry]");
  var voyageBox = document.querySelector(".oki-voyage");

  if (markers.length) {
    var elDay = telemetry ? telemetry.querySelector("[data-oki-day]") : null;
    var elTime = telemetry ? telemetry.querySelector("[data-oki-time]") : null;
    var elPlace = telemetry ? telemetry.querySelector("[data-oki-place]") : null;
    var elAlt = telemetry ? telemetry.querySelector("[data-oki-alt]") : null;
    var elWeather = telemetry ? telemetry.querySelector("[data-oki-weather]") : null;
    var telemetryBtn = telemetry ? telemetry.querySelector("[data-oki-telemetry-top]") : null;

    if (telemetryBtn && voyageBox) {
      telemetryBtn.addEventListener("click", function () {
        voyageBox.scrollIntoView({ behavior: prefersReduced ? "auto" : "smooth", block: "center" });
      });
    }

    var moodTicking = false;
    var syncChapterState = function () {
      var pivot = window.innerHeight * 0.42;
      var active = markers[0];
      for (var i = 0; i < markers.length; i++) {
        if (markers[i].getBoundingClientRect().top <= pivot) {
          active = markers[i];
        } else {
          break;
        }
      }

      var mood = active.getAttribute("data-oki-mood") || "ferry";
      var step = active.getAttribute("data-oki-step") || "oki-ferry";
      if (document.body.getAttribute("data-oki-mood") !== mood) {
        document.body.setAttribute("data-oki-mood", mood);
      }

      if (telemetry) {
        var showTelemetry = voyageBox ? voyageBox.getBoundingClientRect().bottom < 20 : window.scrollY > 420;
        telemetry.classList.toggle("is-visible", showTelemetry);
        if (elDay) elDay.textContent = active.getAttribute("data-oki-day") || "";
        if (elTime) elTime.textContent = active.getAttribute("data-oki-time") || "";
        if (elPlace) elPlace.textContent = active.getAttribute("data-oki-place") || "";
        if (elAlt) elAlt.textContent = active.getAttribute("data-oki-alt") || "";
        if (elWeather) elWeather.textContent = active.getAttribute("data-oki-weather") || "";
      }

      var pinStep = step === "oki-twilight" ? "oki-ferry" : step;
      mapPins.forEach(function (p) {
        p.classList.toggle("is-active", p.getAttribute("data-target") === pinStep);
      });
      routeLinks.forEach(function (a) {
        a.classList.toggle("is-active", a.getAttribute("data-route-id") === pinStep);
      });

      moodTicking = false;
    };

    window.addEventListener("scroll", function () {
      if (!moodTicking) {
        moodTicking = true;
        window.requestAnimationFrame(syncChapterState);
      }
    }, { passive: true });
    syncChapterState();
  }

  // 4c. Memory vs EXIF flip card
  var flips = Array.prototype.slice.call(document.querySelectorAll("[data-oki-flip]"));
  flips.forEach(function (card) {
    var btn = card.querySelector(".oki-memory-flip__btn");
    var panel = card.querySelector(".oki-memory-flip__panel");
    if (!btn || !panel) return;
    btn.addEventListener("click", function () {
      var expanded = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", String(!expanded));
      panel.hidden = expanded;
      card.classList.toggle("is-open", !expanded);
    });
  });

  // 4d. Interactive Elevation Profile
  var elevBox = document.querySelector("[data-oki-elevation]");
  if (elevBox) {
    var readout = elevBox.querySelector("[data-elev-readout]");
    var pts = Array.prototype.slice.call(elevBox.querySelectorAll(".oki-elev__pt"));
    var selectPoint = function (pt) {
      pts.forEach(function (item) { item.classList.remove("is-selected"); });
      pt.classList.add("is-selected");
      if (readout) readout.textContent = pt.getAttribute("data-label") || "";
    };
    pts.forEach(function (pt) {
      pt.addEventListener("mouseenter", function () { selectPoint(pt); });
      pt.addEventListener("focus", function () { selectPoint(pt); });
      pt.addEventListener("click", function () { selectPoint(pt); });
    });

    if (prefersReduced || !("IntersectionObserver" in window)) {
      elevBox.classList.add("is-drawn");
    } else {
      var elevObs = new IntersectionObserver(function (entries, obs) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            elevBox.classList.add("is-drawn");
            obs.unobserve(entry.target);
          }
        });
      }, { threshold: 0.25 });
      elevObs.observe(elevBox);
    }
  }

  // 4e. Horse-Herd Crossing Mini-Interaction
  var horseGame = document.querySelector("[data-oki-horse-game]");
  if (horseGame) {
    var clockEl = horseGame.querySelector("[data-horse-clock]");
    var bpmEl = horseGame.querySelector("[data-horse-bpm]");
    var logEl = horseGame.querySelector("[data-horse-log]");
    var fillEl = horseGame.querySelector("[data-horse-fill]");
    var actionBtn = horseGame.querySelector("[data-horse-action]");
    var bikeEl = horseGame.querySelector("[data-horse-bike]");
    var guardHorse = horseGame.querySelector(".oki-hg__guard-horse");

    var stages = [
      {
        clock: "15:19",
        bpm: "心跳 92 bpm",
        log: "15:19 · 前方 5 匹马把山路左右两道全数封死，领头那匹正用审视的目光盯着你的车头。",
        btn: "假装淡定，先拍两张海景",
        bikeX: 48,
        bikeY: 60,
        horseShift: "translate(414px, 72px)",
        fill: 12,
        intense: false
      },
      {
        clock: "15:20",
        bpm: "心跳 108 bpm",
        log: "15:20 · 往路边连拍了五张海湾拖延时间。回头一看——它们一动没动，连小马都在安静围观你。",
        btn: "再等一分钟，看看动静",
        bikeX: 136,
        bikeY: 64,
        horseShift: "translate(402px, 60px)",
        fill: 42,
        intense: false
      },
      {
        clock: "15:21",
        bpm: "心跳 134 bpm",
        log: "15:21 · 连坡顶对面都停下来一辆进退两难的小汽车。右边的马稍微挪了半步，护栏边终于挤出一条缝隙。",
        btn: "下车推行！屏住呼吸贴边穿过",
        bikeX: 248,
        bikeY: 74,
        horseShift: "translate(384px, 46px)",
        fill: 74,
        intense: true
      },
      {
        clock: "15:22",
        bpm: "心跳 142 → 84 bpm",
        log: "15:22 · 紧贴生锈护栏一步步推车穿阵成功！回头看它们压根没打算理你——前方 257 米摩天崖与躺平黑牛正在等你。",
        btn: "重新体验这三分钟",
        bikeX: 492,
        bikeY: 74,
        horseShift: "translate(384px, 46px)",
        fill: 100,
        intense: false
      }
    ];

    var stageIdx = 0;
    var applyStage = function (idx) {
      var s = stages[idx];
      if (clockEl) clockEl.textContent = s.clock;
      if (bpmEl) {
        bpmEl.textContent = s.bpm;
        bpmEl.classList.toggle("is-intense", s.intense);
      }
      if (logEl) logEl.textContent = s.log;
      if (actionBtn) actionBtn.textContent = s.btn;
      if (fillEl) fillEl.style.width = s.fill + "%";
      if (bikeEl) bikeEl.style.transform = "translate(" + s.bikeX + "px, " + s.bikeY + "px)";
      if (guardHorse) guardHorse.style.transform = s.horseShift;
      horseGame.setAttribute("data-stage", String(idx));
    };

    applyStage(0);
    if (actionBtn) {
      actionBtn.addEventListener("click", function () {
        stageIdx = (stageIdx + 1) % stages.length;
        applyStage(stageIdx);
      });
    }
  }
})();
