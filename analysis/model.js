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
  const f = z => 1 / (1 + Math.exp(-([1, ...z].reduce((s, v, j) => s + v * w[j], 0))));
  f.w = w.slice(1);
  return f;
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
  const f = z => b0 + z.reduce((s, v, j) => s + v * w[j], 0);
  f.w = w;
  return f;
}

// Fit both parts on the given training rows; returns a function that predicts any row (or form input).
function fitModel(train) {
  const s1 = scaler(train.map(feats));
  const clf = fitLogistic(train.map(r => s1(feats(r))), train.map(r => r.mission));
  const pos = train.filter(r => r.dollars > 0);
  const s2 = scaler(pos.map(feats));
  const reg = fitRidge(pos.map(r => s2(feats(r))), pos.map(r => Math.log(r.dollars)));
  const predict = r => {
    const chance = clf(s1(feats(r))), ifMission = Math.exp(reg(s2(feats(r))));
    return { row: r, chance, ifMission, expected: chance * ifMission };
  };
  return { predict, wChance: clf.w, wDollars: reg.w, nTrain: train.length, nTrainStorms: new Set(train.map(r => r.storm + r.year)).size, nPos: pos.length };
}

// Train on every storm except `storm` (all its states held out together) and predict the held-out rows.
function predictHeldOut(rows, stormKey) {
  const fit = fitModel(rows.filter(r => r.storm + r.year !== stormKey));
  return { nTrain: fit.nTrain, nTrainStorms: fit.nTrainStorms, nPos: fit.nPos,
           preds: rows.filter(r => r.storm + r.year === stormKey).map(fit.predict) };
}

// PCA of the four standardized inputs (Jacobi eigen-decomposition of the 4x4 correlation matrix)
function pca(rows) {
  const X = rows.map(feats), sc = scaler(X), Z = X.map(sc), n = Z.length, k = Z[0].length;
  const C = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => Z.reduce((s, z) => s + z[i] * z[j], 0) / n));
  const A = C.map(r => r.slice()), V = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => +(i === j)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < k; p++) for (let q = p + 1; q < k; q++) off += A[p][q] ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < k; p++) for (let q = p + 1; q < k; q++) {
      if (Math.abs(A[p][q]) < 1e-15) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let r = 0; r < k; r++) { const a = A[r][p], b = A[r][q]; A[r][p] = c * a - s * b; A[r][q] = s * a + c * b; }
      for (let r = 0; r < k; r++) { const a = A[p][r], b = A[q][r]; A[p][r] = c * a - s * b; A[q][r] = s * a + c * b; }
      for (let r = 0; r < k; r++) { const a = V[r][p], b = V[r][q]; V[r][p] = c * a - s * b; V[r][q] = s * a + c * b; }
    }
  }
  const order = [...Array(k).keys()].sort((a, b) => A[b][b] - A[a][a]), tot = order.reduce((s, i) => s + A[i][i], 0);
  const comps = order.map(i => { let v = V.map(r => r[i]); if (v[0] < 0) v = v.map(x => -x); return { variance: A[i][i] / tot, loadings: v }; });
  const scores = Z.map(z => comps.slice(0, 2).map(c => c.loadings.reduce((s, l, j) => s + l * z[j], 0)));
  return { comps, scores };
}

// Spearman rank correlation (average ranks for ties)
function ranks(v) {
  const idx = v.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]), r = Array(v.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return r;
}
function spearman(a, b) {
  const ra = ranks(a), rb = ranks(b), n = a.length, ma = ra.reduce((s, x) => s + x, 0) / n, mb = rb.reduce((s, x) => s + x, 0) / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { num += (ra[i] - ma) * (rb[i] - mb); da += (ra[i] - ma) ** 2; db += (rb[i] - mb) ** 2; }
  return num / Math.sqrt(da * db);
}
// AUC = chance a random mission row scores above a random no-mission row
function auc(y, p) {
  let s = 0, n = 0;
  y.forEach((yi, i) => { if (yi) y.forEach((yj, j) => { if (!yj) { n++; s += p[i] > p[j] ? 1 : p[i] === p[j] ? 0.5 : 0; } }); });
  return s / n;
}
// Metrics for a set of predictions (cutoff 0.5 on the chance of a mission)
function metrics(preds) {
  const y = preds.map(p => p.row.mission), c = preds.map(p => p.chance);
  let tp = 0, fp = 0, fn = 0, tn = 0;
  preds.forEach((p, i) => { const g = c[i] >= 0.5; if (g && y[i]) tp++; else if (g) fp++; else if (y[i]) fn++; else tn++; });
  return { spearman: spearman(preds.map(p => Math.log1p(p.row.dollars)), preds.map(p => Math.log1p(p.expected))), auc: auc(y, c),
           accuracy: (tp + tn) / preds.length, precision: tp / (tp + fp), recall: tp / (tp + fn), fpr: fp / (fp + tn), tp, fp, fn, tn };
}

function verdict(expected, actual) {
  if (expected >= 1e5 && actual < 0.1 * expected) return "under";
  if (actual >= 1e5 && actual > 10 * expected) return "over";
  return "ok";
}

if (typeof module !== "undefined") module.exports = { predictHeldOut, fitModel, metrics, verdict, pca };
