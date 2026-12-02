const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const ts = require("typescript");

// Compile the dependency-free timing helper in memory using the existing TS dependency.
const sourcePath = path.resolve(__dirname, "../src/lib/webcam-playback.ts");
const compiled = ts.transpileModule(fs.readFileSync(sourcePath, "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
});
const loaded = new Module(sourcePath, module);
loaded._compile(compiled.outputText, sourcePath);
const { PLAYBACK_DELAY_MS, frameIndexAtTime, detectionAtTime, fitFrameDimensions } = loaded.exports;

function sample(time, persons) { return { time, result: { persons, person_count: persons.length } }; }
function person(track_id, left = .1, member_id = null) {
  return { track_id, bbox: [left, .1, left + .2, .8], member_id, member_name: member_id ? "QA Member" : null,
    verification_state: member_id ? "VERIFIED" : "PENDING" };
}

test("buffer waits for its source-time delay before presenting frames", () => {
  assert.equal(frameIndexAtTime([{ time: 100 }, { time: 140 }], 99), -1);
  assert.equal(frameIndexAtTime([{ time: 100 }, { time: 140 }], 139), 0);
});

test("playback advances at normal source speed independently of inference cadence", () => {
  const frames = Array.from({ length: 200 }, (_, i) => ({ time: i * 1000 / 24 }));
  const selected = (wallTime) => frames[frameIndexAtTime(frames, wallTime - PLAYBACK_DELAY_MS)].time;
  assert.ok(Math.abs((selected(4500) - selected(2500)) - 2000) <= 1000 / 24);
});

test("tracked boxes interpolate between adjacent observations", () => {
  const result = detectionAtTime([sample(0, [person(1, .1)]), sample(500, [person(1, .3)])], 250);
  assert.ok(Math.abs(result.persons[0].bbox[0] - .2) < 1e-9);
});

test("future face verification does not identify earlier video frames", () => {
  const samples = [sample(0, [person(1)]), sample(500, [person(1, .2, "MEM-QA")])];
  assert.equal(detectionAtTime(samples, 250).persons[0].member_id, null);
  assert.equal(detectionAtTime(samples, 500).persons[0].member_id, "MEM-QA");
});

test("different tracks are never interpolated into one identity", () => {
  const result = detectionAtTime([sample(0, [person(1, .1, "MEM-QA")]), sample(500, [person(2, .5)])], 300);
  assert.equal(result.person_count, 0);
});

test("ambiguous reassociation does not interpolate a previous identity into a new segment", () => {
  const before = { ...person(1, .1, "MEM-QA"), identity_epoch: 0 };
  const after = { ...person(1, .3), identity_epoch: 1 };
  assert.equal(detectionAtTime([sample(0, [before]), sample(500, [after])], 300).person_count, 0);
});

test("stale detections disappear while buffered video can continue", () => {
  assert.equal(detectionAtTime([sample(0, [person(1)])], 900), null);
  assert.equal(frameIndexAtTime([{ time: 850 }, { time: 900 }], 900), 1);
});

test("large inference gaps do not extrapolate boxes", () => {
  assert.equal(detectionAtTime([sample(0, [person(1)]), sample(3000, [person(1, .7)])], 1000), null);
});

test("empty scene observations clear previous people", () => {
  assert.equal(detectionAtTime([sample(0, [person(1)]), sample(500, [])], 600).person_count, 0);
});

test("saved video inference retains original CCTV detail within API limits", () => {
  assert.deepEqual(fitFrameDimensions(1680, 1050), { width: 1680, height: 1050 });
  assert.deepEqual(fitFrameDimensions(640, 480), { width: 640, height: 480 });
});

test("4K, portrait and square videos fit both dimension and pixel limits", () => {
  for (const [width, height] of [[3840, 2160], [2160, 3840], [2160, 2160]]) {
    const fitted = fitFrameDimensions(width, height);
    assert.ok(Math.max(fitted.width, fitted.height) <= 1920);
    assert.ok(fitted.width * fitted.height <= 2_073_600);
    assert.ok(Math.abs(fitted.width / fitted.height - width / height) < .002);
  }
});
