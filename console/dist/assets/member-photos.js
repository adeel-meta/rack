/* ALL Rack console: member photos.
 * The React bundle renders each member with a coloured circle holding
 * 2-letter initials (e.g. "D. Rakowsku" -> "DR"). This script swaps that
 * circle's initials for the member's portrait photo, for the 8 real
 * members enrolled in identity/member_photos (also served here under
 * ./assets/member_photos/). Seed members have no photo and keep initials.
 * Defensive: if a row/avatar is not found, it does nothing (no errors).
 * Loaded via dist/index.html like theme-toggle.js / events-evidence.js.
 */
(function () {
  var PHOTOS = {
    "D. Rakowsku": "D Rakowsku.jpg",
    "E. Goncalves": "E Goncalves.jpg",
    "B. Marcellus": "B Marcellus.jpg",
    "K. Montoya": "K Montoya.jpg",
    "C. Quintero": "C Quintero.jpg",
    "C. Miremont": "C Miremont.jpg",
    "F. Manunta": "F Manunta.jpg",
    "R. Cariel": "R Cariel.jpg"
  };

  function initials(name) {
    return name.replace(/\./g, "").split(/\s+/).map(function (w) {
      return w[0] || "";
    }).slice(0, 2).join("").toUpperCase();
  }

  function inject() {
    var names = Object.keys(PHOTOS);
    for (var i = 0; i < names.length; i++) {
      var name = names[i];
      var init = initials(name);
      // Find elements whose exact text is the 2-letter initials.
      var els = document.querySelectorAll("div,span");
      for (var j = 0; j < els.length; j++) {
        var el = els[j];
        if (el.dataset.memberPhotoDone) continue;
        if ((el.textContent || "").trim() !== init) continue;
        // Must be in a row/card that also shows this member's full name.
        var node = el, found = false;
        for (var k = 0; k < 4 && node; k++) {
          if ((node.textContent || "").indexOf(name) !== -1) { found = true; break; }
          node = node.parentElement;
        }
        if (!found) continue;
        el.dataset.memberPhotoDone = "1";
        el.textContent = "";
        el.style.overflow = "hidden";
        el.style.backgroundImage = "none";
        var img = document.createElement("img");
        img.src = "./assets/member_photos/" + encodeURIComponent(PHOTOS[name]);
        img.alt = name;
        img.style.width = "100%";
        img.style.height = "100%";
        img.style.objectFit = "cover";
        img.style.borderRadius = "50%";
        img.style.display = "block";
        el.appendChild(img);
      }
    }
  }

  var scheduled = false;
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    setTimeout(function () { scheduled = false; inject(); }, 300);
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule);
  } else {
    schedule();
  }
  new MutationObserver(schedule).observe(document.documentElement, {
    childList: true, subtree: true
  });
})();
