// Expected federal medical help model: the same two-part model as run_expected_help.py, run live in the browser.
// Part 1: logistic regression (L2, C = 1, balanced class weights) -> chance of any ESF-8 mission.
// Part 2: ridge regression (alpha = 1) on storm-states with a mission -> log mission dollars.
// Expected dollars = chance x exp(predicted log dollars). Features standardized on the training rows only.

function feats(r) {
  return [Math.log1p(r.exposed), Math.log1p(r.econ), r.wind, Math.log1p(r.counties)];
}

function scaler(X) {
  const k = X[0].length, n = X.length, mu = Array(k).fill(0), sd = Array(k).fill(0);
  X.forEach(x => x.forEach((v, j) => mu[j] += v / n));
  X.forEach(x => x.forEach((v, j) => sd[j] += (v - mu[j]) ** 2 / n));
  for (let j = 0; j < k; j++) sd[j] = Math.sqrt(sd[j]) || 1;
  return x => x.map((v, j) => (v - mu[j]) / sd[j]);
}

function solve(A, b) {               // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j];
    }
  }
  const x = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let j = r + 1; j < n; j++) s -= M[r][j] * x[j];
    x[r] = s / M[r][r];
  }
  return x;
}

function fitLogistic(Z, y, C = 1) {  // minimize 0.5|w|^2 + C * sum(sw * logloss); intercept not penalized (Newton's method)
  const n = Z.length, k = Z[0].length, pos = y.reduce((a, b) => a + b, 0);
  const sw = y.map(v => n / (2 * (v ? pos : n - pos)));
  let w = Array(k + 1).fill(0);      // w[0] = intercept
  for (let it = 0; it < 50; it++) {
    const g = Array(k + 1).fill(0), H = Array.from({ length: k + 1 }, () => Array(k + 1).fill(0));
    for (let i = 0; i < n; i++) {
      const x = [1, ...Z[i]];
      const p = 1 / (1 + Math.exp(-x.reduce((s, v, j) => s + v * w[j], 0)));
      const a = C * sw[i];
      for (let j = 0; j <= k; j++) {
        g[j] += a * (p - y[i]) * x[j];
        for (let l = 0; l <= k; l++) H[j][l] += a * p * (1 - p) * x[j] * x[l];
      }
    }
    for (let j = 1; j <= k; j++) { g[j] += w[j]; H[j][j] += 1; }
    const step = solve(H, g);
    w = w.map((v, j) => v - step[j]);
    if (Math.max(...step.map(Math.abs)) < 1e-10) break;
  }
  return z => 1 / (1 + Math.exp(-([1, ...z].reduce((s, v, j) => s + v * w[j], 0))));
}

function fitRidge(Z, y, alpha = 1) { // minimize |y - b - Zw|^2 + alpha |w|^2
  const n = Z.length, k = Z[0].length;
  const zm = Array(k).fill(0), ym = y.reduce((a, b) => a + b, 0) / n;
  Z.forEach(z => z.forEach((v, j) => zm[j] += v / n));
  const A = Array.from({ length: k }, () => Array(k).fill(0)), b = Array(k).fill(0);
  for (let i = 0; i < n; i++) {
    const zc = Z[i].map((v, j) => v - zm[j]);
    for (let j = 0; j < k; j++) {
      b[j] += zc[j] * (y[i] - ym);
      for (let l = 0; l < k; l++) A[j][l] += zc[j] * zc[l];
    }
  }
  for (let j = 0; j < k; j++) A[j][j] += alpha;
  const w = solve(A, b), b0 = ym - zm.reduce((s, v, j) => s + v * w[j], 0);
  return z => b0 + z.reduce((s, v, j) => s + v * w[j], 0);
}

// Train on every storm except `storm` (all its states held out together) and predict the held-out rows.
function predictHeldOut(rows, stormKey) {
  const train = rows.filter(r => r.storm + r.year !== stormKey);
  const test = rows.filter(r => r.storm + r.year === stormKey);
  const s1 = scaler(train.map(feats));
  const clf = fitLogistic(train.map(r => s1(feats(r))), train.map(r => r.mission));
  const pos = train.filter(r => r.dollars > 0);
  const s2 = scaler(pos.map(feats));
  const reg = fitRidge(pos.map(r => s2(feats(r))), pos.map(r => Math.log(r.dollars)));
  return {
    nTrain: train.length, nTrainStorms: new Set(train.map(r => r.storm + r.year)).size, nPos: pos.length,
    preds: test.map(r => {
      const chance = clf(s1(feats(r))), ifMission = Math.exp(reg(s2(feats(r))));
      return { row: r, chance, ifMission, expected: chance * ifMission };
    })
  };
}

function verdict(expected, actual) {
  if (expected >= 1e5 && actual < 0.1 * expected) return "under";
  if (actual >= 1e5 && actual > 10 * expected) return "over";
  return "ok";
}

if (typeof module !== "undefined") module.exports = { predictHeldOut, verdict };
