/* ALL Rack console: video delete option for the Live Lab (Evaluation page).
 * The Test Video section has a drop zone but no way to remove the loaded
 * video. The video lives only in React state (a dropped File + blob URL),
 * so the reliable way to clear it is to revoke the blob URL and reload
 * the page, which resets React state to the empty drop zone.
 * This script adds a "Delete video" button next to the video player, and
 * after a delete it returns the user to the Evaluation page (via a
 * sessionStorage flag, since the console is a SPA with no route in the
 * URL). Loaded via dist/index.html like the other extension scripts.
 */
(function () {
  var RETURN_KEY = "allrack-return-to-evaluation";

  function goToEvaluation() {
    var items = document.querySelectorAll("a, button, [role='button']");
    for (var i = 0; i < items.length; i++) {
      var el = items[i];
      if (el.textContent && el.textContent.trim() === "Evaluation") {
        el.click();
        return true;
      }
    }
    return false;
  }

  // After a delete-reload, come back to the Evaluation page.
  function returnAfterReload() {
    try {
      if (sessionStorage.getItem(RETURN_KEY) === "1") {
        sessionStorage.removeItem(RETURN_KEY);
        // Give React a moment to mount the sidebar, then click Evaluation.
        var tries = 0;
        var t = setInterval(function () {
          tries++;
          if (goToEvaluation() || tries > 20) clearInterval(t);
        }, 250);
      }
    } catch (e) { /* sessionStorage unavailable; ignore */ }
  }

  function findTestVideoSection() {
    var heads = document.querySelectorAll("h1, h2, h3, h4");
    for (var i = 0; i < heads.length; i++) {
      if (heads[i].textContent.indexOf("Test Video") !== -1) {
        return heads[i].closest("section") || heads[i].parentElement;
      }
    }
    return null;
  }

  function hasVideo() {
    var vids = document.querySelectorAll("video");
    for (var i = 0; i < vids.length; i++) {
      if (vids[i].currentSrc || vids[i].src) return true;
    }
    return document.body.textContent.indexOf("test.webm") !== -1;
  }

  // Two-step inline confirm (no window.confirm): the browser can suppress
  // native dialogs ("Prevent this page from creating additional dialogs"),
  // which made the button look dead after a calibration save. First click
  // arms it, second click within 5s deletes.
  var armed = false;
  var armTimer = null;
  function deleteVideo(btn) {
    if (!armed) {
      armed = true;
      btn.textContent = "Sure? Click again to delete";
      btn.style.background = "#d33";
      btn.style.color = "#fff";
      clearTimeout(armTimer);
      armTimer = setTimeout(function () {
        armed = false;
        btn.textContent = "Delete video";
        btn.style.background = "#fff";
        btn.style.color = "#d33";
      }, 5000);
      return;
    }
    clearTimeout(armTimer);
    armed = false;
    btn.disabled = true;
    btn.textContent = "Deleting…";
    var finishReload = function () {
      // Revoke blob URLs and clear every video element.
      var vids = document.querySelectorAll("video");
      vids.forEach(function (v) {
        try {
          if (v.src && v.src.indexOf("blob:") === 0) URL.revokeObjectURL(v.src);
        } catch (e) {}
        v.removeAttribute("src");
        try { v.load(); } catch (e) {}
      });
      document.querySelectorAll('input[type="file"]').forEach(function (inp) {
        try { inp.value = ""; } catch (e) {}
      });
      try { sessionStorage.setItem(RETURN_KEY, "1"); } catch (e) {}
      location.reload();
    };
  // IndexedDB persistence re-injects the video on reload unless cleared first.
    var clearFn = window.__allrackClearEvalVideo;
    if (typeof clearFn === "function") {
      clearFn().then(finishReload).catch(finishReload);
    } else {
      finishReload();
    }
  }

  function addButton() {
    if (document.getElementById("allrack-delete-video-btn")) return;
    var section = findTestVideoSection();
    if (!section) return;
    // Place it next to "Download marked video" if present, else under the
    // section heading.
    var anchor = null;
    var btns = section.querySelectorAll("button");
    btns.forEach(function (b) {
      if (b.textContent.indexOf("Download marked video") !== -1) anchor = b;
    });
    var btn = document.createElement("button");
    btn.id = "allrack-delete-video-btn";
    btn.type = "button";
    btn.textContent = "Delete video";
    btn.title = "Remove the loaded test video from the Lab (click twice to confirm)";
    btn.style.cssText = "margin-left:8px;padding:8px 14px;border-radius:8px;border:1px solid #d33;background:#fff;color:#d33;cursor:pointer;font-weight:600;";
    btn.addEventListener("click", function () { deleteVideo(btn); });
    if (anchor && anchor.parentElement) {
      anchor.parentElement.insertBefore(btn, anchor.nextSibling);
    } else {
      section.appendChild(btn);
    }
  }

  function schedule() {
    returnAfterReload();
    addButton();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule);
  } else {
    schedule();
  }
  // The Evaluation page mounts when navigated to; re-check on DOM changes.
  new MutationObserver(schedule).observe(document.documentElement, {
    childList: true, subtree: true
  });
})();
