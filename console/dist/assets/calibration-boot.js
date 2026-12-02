(function () {
  try {
    var xhr = new XMLHttpRequest();
    xhr.open("GET", "/api/calibration", false);
    xhr.send();
    if (xhr.status === 200) {
      var data = JSON.parse(xhr.responseText);
      if (data && data.saved && data.rack && data.mirror && data.railNear && data.railFar) {
        window.__allrackCal = data;
      }
    }
  } catch (e) {}
})();
