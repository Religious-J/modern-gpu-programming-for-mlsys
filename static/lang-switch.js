// Bilingual language switch (English ↔ 中文).
//
// The site deploys English at the site root (/chapter_x/) and Chinese under /zh/
// (/zh/chapter_x/). This script injects a small toggle into the page header that
// maps the current page to its counterpart in the other language.
//
// Path mapping: strip or insert the leading "/zh" segment. Because the two source
// trees mirror each other exactly, every page has a 1:1 counterpart, so a pure
// prefix swap is sufficient — no per-page route table is needed.
(function () {
  function targetPath() {
    var p = window.location.pathname;
    // Normalize a trailing index.html so the prefix math is uniform.
    var hadIndex = /\/index\.html$/.test(p);
    var base = hadIndex ? p.slice(0, -"index.html".length) : p;
    var isZh = base.indexOf("/zh/") === 0 || base === "/zh";
    var target;
    if (isZh) {
      // base starts with "/zh"; slicing off "/zh" leaves the rest, which
      // already begins with "/" — so no extra leading slash. The sole special
      // case is the Chinese home "/zh/" (or "/zh"), which maps to "/".
      target = base === "/zh/" || base === "/zh" ? "/" : base.slice("/zh".length);
    } else {
      target = base === "/" ? "/zh/" : "/zh" + base;
    }
    if (hadIndex) target = target + "index.html";
    // Preserve query/hash (e.g. heading anchors).
    return target + window.location.search + window.location.hash;
  }

  function mount() {
    if (document.getElementById("lang-switch")) return;
    var isZh = /(^|\/)zh(\/|$)/.test(window.location.pathname);
    var label = isZh ? "English" : "中文";

    var a = document.createElement("a");
    a.id = "lang-switch";
    a.href = targetPath();
    a.textContent = label;
    a.title = isZh ? "Switch to English" : "切换到中文";

    // Insert into the theme header if present; otherwise the CSS floats it fixed.
    var header =
      document.querySelector(".navbar-header-items__end") ||
      document.querySelector(".navbar-header-items") ||
      document.querySelector(".navbar") ||
      document.querySelector("header");
    if (header) header.appendChild(a);
    else document.body.appendChild(a);
  }

  if (document.readyState !== "loading") mount();
  else document.addEventListener("DOMContentLoaded", mount);
})();
