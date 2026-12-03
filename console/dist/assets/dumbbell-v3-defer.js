/** Carrying model (dumbbell-v3) is opt-in — broken ONNX must not block Person/ReID startup. */
(function () {
  const STORAGE_KEY = "allrack-carrying-v3";
  window.__allrackCarryingEnabled = localStorage.getItem(STORAGE_KEY) === "1";

  window.__allrackSetCarryingV3 = function (enabled) {
    window.__allrackCarryingEnabled = !!enabled;
    if (enabled) localStorage.setItem(STORAGE_KEY, "1");
    else localStorage.removeItem(STORAGE_KEY);
  };
})();