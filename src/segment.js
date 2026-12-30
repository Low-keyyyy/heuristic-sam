// Heuristic SAM. Input: row-major RGBA pixels and [x, y, label] clicks (1 foreground, 0 background).
// Returns a W × H Uint8Array of 0 or 1. Pass an empty array as cuts to inspect the region hierarchy.
// Build with npx terser@5.51.4 src/segment.js -c passes=3 -m --ecma 2020 -o dist/segment.js
function segment(pixels, W, H, points, cuts) {
  const { min, max, sqrt, log, abs, exp } = Math
  const cellSize = 3,
    basicBonus = 0.18,
    positiveOnlyGain = 11,
    mixedGain = 6,
    center = 0.2,
    texture = 0.25,
    passes = 18
  let w = ((W + 2) / cellSize) | 0,
    h = ((H + 2) / cellSize) | 0,
    n = w * h,
    gridScale = sqrt(n)
  let pixelCount = W * H,
    mask = new Uint8Array(pixelCount)
  if (!points.some((p) => p[2])) return mask
  const buf = (size = n) => new Float32Array(size),
    grid = (x, y) => ((x / cellSize) | 0) + w * ((y / cellSize) | 0)
  const distanceSq = (x, y, u, v) => (x - u) ** 2 + (y - v) ** 2
  const clip = (x, a = 1) => min(a, max(-a, x))
  let r = buf(),
    g = buf(),
    b = buf(),
    count = buf(),
    pin = buf(),
    contrastX = buf(),
    contrastY = buf()
  const colorDistanceSq = (i, j) => distanceSq(r[i], g[i], r[j], g[j]) + (b[i] - b[j]) ** 2
  // Each seed stores grid x, y, label and cell index. Positive seeds also get a squared radius.
  const seeds = points.map(([x, y, f]) => [(x / cellSize) | 0, (y / cellSize) | 0, f, grid(x, y)])
  let positives = seeds.filter((p) => p[2]),
    negatives = seeds.filter((p) => !p[2]),
    negativeCount = negatives.length
  let [x0, y0, , firstSeed] = positives[0]
  for (let i = 0; i < pixelCount; i++) {
    let j = grid(i % W, (i / W) | 0)
    r[j] += pixels[4 * i]
    g[j] += pixels[4 * i + 1]
    b[j] += pixels[4 * i + 2]
    count[j]++
  }
  for (let i = 0; i < n; i++) {
    r[i] /= count[i]
    g[i] /= count[i]
    b[i] /= count[i]
    contrastX[i] = i % w ? colorDistanceSq(i, i - 1) : 1e12
    contrastY[i] = i >= w ? colorDistanceSq(i, i - w) : 1e12
  }

  // Use the shortest separation between opposing clicks as a conservative width estimate.
  // With only one negative, the scale is less constrained.
  let seedScale = gridScale,
    radius = 0,
    spread = 0
  for (let p of seeds) {
    let [x, y, f, i] = p
    pin[i] = 2 * f - 1
    if (f) {
      let rad = n
      for (let [u, v] of positives) spread = max(spread, sqrt(distanceSq(x, y, u, v)))
      for (let [u, v] of negatives) rad = min(rad, distanceSq(x, y, u, v))
      radius += sqrt(rad) / positives.length
      p[4] = max(1, min(rad, 0.35 * n))
      seedScale = min(seedScale, sqrt(p[4]))
    }
  }
  if (negativeCount == 1)
    seedScale = max(1, min(0.85 * seedScale, positives.length > 1 ? 0.9 * spread : gridScale))
  let area = (radius * 0.6 + 0.15 * spread) ** 2 || 1
  let geoBias = buf(),
    warm = buf(),
    toForeground = buf(),
    toBackground = buf()
  for (let i = 0; i < n; i++) {
    let x = i % w,
      y = (i / w) | 0,
      d = 1e8,
      dn = 1e8
    for (let [u, v, f, j, rad] of seeds) {
      let e = distanceSq(x, y, u, v)
      if (f) {
        d = min(d, e)
        if (negativeCount) warm[i] = max(warm[i], exp(-e / (0.22 * rad)))
      } else dn = min(dn, e)
    }
    geoBias[i] =
      0.1 -
      (negativeCount ? (0.35 * d) / area : d / n) +
      0.4 * min(0, clip(0.5 * log((dn + 4) / (d + 4)), 2))
    toForeground[i] = sqrt(d)
    toBackground[i] = sqrt(dn)
  }
  const border = (i) => i < w || i >= n - w || !(i % w) || i % w == w - 1

  // Keep all components reached by positive points. Fill holes without negative seeds.
  function clean(z) {
    let out = buf(),
      queue = []
    for (let label of [1, 2]) {
      let end = 0
      function visit(i) {
        if (out[i] == 0 && (label == 2 || z[i] > 0)) {
          queue[end++] = i
          out[i] = label
        }
      }
      for (let i = 0; i < n; i++) if (label == 1 ? pin[i] > 0 : border(i) || pin[i] < 0) visit(i)
      for (let k = 0; k < end; k++) {
        let i = queue[k]
        if (i % w) visit(i - 1)
        if (i % w != w - 1) visit(i + 1)
        visit(i - w)
        visit(i + w)
      }
    }
    return out.map((v) => +(v != 2))
  }

  // Chamfer clearance, measured only on a candidate, including the frame as a boundary.
  function depth(m, label) {
    let a = buf()
    for (let i = 0; i < n; i++) a[i] = m[i] == label ? (label && border(i) ? 1 : 1e4) : 0
    for (let dir of [1, -1])
      for (let i = dir > 0 ? 0 : n - 1; i >= 0 && i < n; i += dir) {
        if (!a[i]) continue
        let j = i - dir * w,
          x = i % w,
          left = dir > 0 ? x : w - 1 - x
        if (left) a[i] = min(a[i], a[i - dir] + 1)
        if (j >= 0 && j < n)
          a[i] = min(
            a[i],
            a[j] + 1,
            1.433 + min(left ? a[j - dir] : 1e4, left < w - 1 ? a[j + dir] : 1e4),
          )
      }
    return a
  }

  let votes = [],
    sums = buf(),
    total = 0

  // A useful candidate has interior support at the main click. Favor a nearby
  // thick core for a single point, and check the background margins for multi-clicks.
  function vote(m, basic) {
    let clearance = depth(m, 1),
      thick = 1,
      area = 0,
      cost = 0,
      grain = 0,
      radial = 0
    for (let i = 0; i < n; i++) {
      if (m[i]) {
        area++
        thick = max(thick, clearance[i])
        radial += toForeground[i]
        grain +=
          log(1 + (i % w ? sqrt(contrastX[i]) : 0) / 20) +
          log(1 + (i >= w ? sqrt(contrastY[i]) : 0) / 20)
      }
      if (i % w && m[i] != m[i - 1]) cost += 1 / (1 + contrastX[i] / 900)
      if (i >= w && m[i] != m[i - w]) cost += 1 / (1 + contrastY[i] / 900)
    }
    if (!area) return
    let score = clearance[firstSeed] / thick
    if (!negativeCount) {
      // A weak boundary concentrated on one side of the click may be a spurious cut.
      let mx = 0,
        my = 0,
        boundaryWeight = 0.01,
        dist = 0,
        weight = 0
      for (let i = 0; i < n; i++) {
        if ((i % w && m[i] != m[i - 1]) || (i >= w && m[i] != m[i - w])) {
          let r = clearance[firstSeed] || 1,
            q =
              exp(-4 * max(0, toForeground[i] / r - 1)) /
              (1 + max(i % w ? contrastX[i] : 0, i >= w ? contrastY[i] : 0) / 900)
          mx += (q * ((i % w) - x0)) / r
          my += (q * (((i / w) | 0) - y0)) / r
          boundaryWeight += q
        }
        if (clearance[i] > 0.7 * thick) {
          let q = (clearance[i] - 0.7 * thick) ** 2
          dist += q * distanceSq(x0, y0, i % w, (i / w) | 0)
          weight += q
        }
      }
      score =
        positiveOnlyGain *
        (score +
          basic * basicBonus -
          (0.08 * sqrt(mx * mx + my * my)) / boundaryWeight +
          (texture * grain) / (2 * area) -
          center * sqrt(dist / weight / area))
    } else {
      let outer = depth(m, 0),
        error = 0
      for (let p of negatives)
        error += abs(log((outer[p[3]] + 1) / (0.55 * thick + 1))) / negativeCount
      let support = min(...positives.map((p) => clearance[p[3]])) / thick
      score =
        0.7 * score +
        0.25 * min(1, thick / seedScale) +
        (negativeCount > 1 ? 0.4 : 0.35) * support -
        (negativeCount > 1 ? 1.05 : 0.8) * error -
        ((negativeCount > 1 ? 0.21 : 0.12) * cost) / sqrt(area)
      if (negativeCount > 1) {
        // Penalize a thick region shifted away from the first click.
        let mx = 0,
          my = 0,
          mass = 0,
          inner = 0
        for (let i = 0; i < n; i++)
          if (m[i]) {
            let wt = (clearance[i] / thick) ** 8
            mx += wt * ((i % w) - x0)
            my += wt * (((i / w) | 0) - y0)
            mass += wt
            if (distanceSq(i % w, (i / w) | 0, x0, y0) < (0.75 * thick) ** 2) inner += wt
          }
        score -= (0.4 * sqrt(mx * mx + my * my)) / mass / thick + 0.45 * abs(inner / mass - 0.7)
      } else
        score -=
          0.5 * abs(log((radial / area + 0.1) / (0.6 * (radius * 0.52 + 0.12 * spread) + 0.1)))
      score *= mixedGain
    }
    votes.push([m, score, area, 0])
  }

  // Require independent support for a proposed extent. Compare every pair once.
  function combineVotes() {
    if (!negativeCount)
      for (let a of votes) {
        for (let b of votes) {
          if (a === b) break
          let both = 0
          for (let i = 0; i < n; i++) both += a[0][i] & b[0][i]
          let f = both / (a[2] + b[2] - both)
          for (let u of [a, b]) u[3] = max(u[3], f)
        }
      }
    for (let [m, score, , overlap] of votes) {
      let weight = exp(clip(score + positiveOnlyGain * 0.5 * overlap, 35))

      for (let i = 0; i < n; i++) sums[i] += weight * m[i]
      total += weight
    }
  }

  let dualX = buf(n + 1),
    dualY = buf(n + w),
    extrapolated = buf(),
    limitX = buf(),
    limitY = buf()

  // Primal-dual updates for total variation with a spatially varying edge cost.
  function optimize(z, base, lock, iterations) {
    extrapolated.set(z)
    while (iterations--) {
      for (let i = 1; i < n; i++) {
        dualX[i] = clip(dualX[i] + 0.55 * (extrapolated[i] - extrapolated[i - 1]), limitX[i])
        if (i >= w)
          dualY[i] = clip(dualY[i] + 0.55 * (extrapolated[i] - extrapolated[i - w]), limitY[i])
      }
      for (let i = 0; i < n; i++) {
        let next =
          pin[i] ||
          lock[i] ||
          clip(z[i] + 0.2 * (base[i] - dualX[i] - dualY[i] + dualX[i + 1] + dualY[i + w]))
        extrapolated[i] = 2 * next - z[i]
        z[i] = next
      }
    }
  }

  // Accumulate RGB evidence for both iterative proposals and narrow-band repair.
  function colorOdds(step, z, hot, discount, envelope, local, prior, epsilon, dist) {
    let yes = buf(32768),
      no = buf(32768),
      a = 1,
      c = 1,
      bin = buf()
    for (let i = 0; i < n; i++) {
      let q = (bin[i] = ((r[i] / step) | 0) * 1024 + ((g[i] / step) | 0) * 32 + ((b[i] / step) | 0))
      let weight = dist ? dist[i] : 1
      if (z[i] > 0.7) {
        yes[q] += weight
        a += weight
      } else if (dist || z[i] < -0.7) {
        let t = dist
          ? weight
          : exp(-hot[i] * discount) / (1 + local * max(0, envelope[i] - 1.6) ** 2)
        no[q] += t
        c += t
      }
    }
    let norm = (c / a) ** prior
    return (i) => clip(log(((yes[bin[i]] + epsilon) / (no[bin[i]] + epsilon)) * norm), 3)
  }

  // Successive disjoint-set partitions encode the merge tree.
  let edges = []
  function hierarchyCuts() {
    // Progressive merging on the cell grid. Each component stores its area
    // and channel sums. A coarse cut only joins components of the preceding cut.
    let parent = buf().map((_, i) => i),
      mass = buf().fill(1),
      levels = [],
      rgb = [r.slice(), g.slice(), b.slice()]
    const find = (i) => (parent[i] == i ? i : (parent[i] = find(parent[i])))
    for (let i = 0; i < n; i++) {
      if (i % w) edges.push([contrastX[i], i, i - 1])
      if (i >= w) edges.push([contrastY[i], i, i - w])
    }
    edges.sort((a, b) => a[0] - b[0])
    for (let scale = 2; scale <= 256; scale *= 2) {
      for (let [price, a, b] of edges) {
        a = find(a)
        b = find(b)
        if (a == b) continue
        if (mass[a] > mass[b]) [a, b] = [b, a]
        let q = mass[a]
        // Small regions merge first. A contrast with the growing region mean
        // stops smooth paths leaking through a narrow gap in a true boundary.
        for (let u of rgb) price += 0.5 * (u[a] / q - u[b] / mass[b]) ** 2
        if (q * (sqrt(price) + 5) <= scale * 32) {
          for (let u of rgb) u[b] += u[a]
          parent[a] = b
          mass[b] += q
        }
      }
      if (scale > 2) levels.push(parent.map((_, i) => find(i)))
    }
    return levels
  }
  let levels = hierarchyCuts()
  // Optional output: seven nested partitions, with adjacency graphs on the five middle levels.
  if (cuts) cuts.push(...levels)

  // At a given scale, each connected region is a graph vertex.
  // Sum the contrast-discounted interface length for each pair of adjacent regions.
  function buildGraph(layer) {
    let vertices = [],
      grid = []
    for (let i = 0; i < n; i++) {
      let k = layer[i],
        v = grid[k]
      if (!v) vertices.push((v = grid[k] = { a: 0, f: 0, b: 0, e: new Map() }))
      v.a++
      if (pin[i]) v.f = min(v.f || 1, pin[i])
      v.b += border(i)
    }
    for (let [cost, i, j] of edges) {
      let u = grid[layer[i]],
        v = grid[layer[j]]
      if (u != v) {
        cost = 1 / (1 + cost / 600)
        cost += u.e.get(v) || 0
        u.e.set(v, cost)
        v.e.set(u, cost)
      }
    }
    if (cuts) layer.graph = grid
    return (src, zero, out) => {
      for (let v of vertices) v.s = 0
      for (let i = 0; i < n; i++) grid[layer[i]].s += src[i] - zero
      for (let v of vertices) v.x = v.f || (v.s > 0 ? 1 : -1)
      // Compare the contour removed and exposed if this region joins the
      // object. Positive gain lowers the energy of the foreground assignment.
      for (let step = 4; step--; )
        for (let v of vertices) {
          let d = -0.5 * v.b
          for (let [u, c] of v.e) d += u.x * c
          let q = (v.s + 0.85 * d) / v.a
          v.x = v.f || (q > 0 ? 1 : -1)
          v.q = v.f || clip(q * 5)
        }
      for (let i = 0; i < n; i++) out[i] += grid[layer[i]].q / 5
    }
  }
  let graphs = levels.slice(1, -1).map(buildGraph)
  function poolRegions(src, zero = 0) {
    let out = buf()
    for (let solve of graphs) solve(src, zero, out)
    return out
  }

  // Exponent, frame cost, TV weight, class balance, color strength, background discount, initial bias.
  let models = [
    [0.7, 0.12, 8, 0.7, 1.45, 6, 1],
    [0.55, 0.06, 7, 0.65, 1.3, 8, 2],
    [0.7, 0.17, 10, 0.75, 1.8, 8, 0],
    [1, 0.17, 7, 0.75, 1.3, 0, 2],
  ]
  for (let k = 0; k < 4; k++) generateCandidates(k)
  function generateCandidates(k) {
    let [exponent, frameCost, tv, prior, boost, discount, init] = models[k]
    let fg = buf().fill(1e8),
      bg = buf(),
      costX = buf(),
      costY = buf()
    for (let i = 0; i < n; i++) {
      costX[i] = 1 + (contrastX[i] / 60) ** exponent
      costY[i] = 1 + (contrastY[i] / 60) ** exponent
      limitX[i] = tv / (1 + contrastX[i] / 2400)
      limitY[i] = tv / (1 + contrastY[i] / 2400)
      if (!(i % w)) {
        costX[i] = 1e8
        limitX[i] = 0
      }
      if (i < w) {
        costY[i] = 1e8
        limitY[i] = 0
      }
      bg[i] = border(i) ? frameCost * gridScale : 1e8
    }
    for (let [, , y, i] of seeds) (y ? fg : bg)[i] = 0
    for (let a of [fg, bg])
      for (let j = 4; j--; ) {
        for (let i = 1; i < n; i++) {
          a[i] = min(a[i], a[i - 1] + costX[i])
          if (i >= w) a[i] = min(a[i], a[i - w] + costY[i])
        }
        for (let i = n - 2; i >= 0; i--) {
          a[i] = min(a[i], a[i + 1] + costX[i + 1])
          if (i < n - w) a[i] = min(a[i], a[i + w] + costY[i + w])
        }
      }
    let geo = bg.map((v, i) => log((v + 0.2) / (fg[i] + 0.2)) + geoBias[i])
    // The local option emphasizes background colors near the seed region.
    // Reuse the paths across several shape hypotheses. The foreground can
    // include colors absent at the click itself. Negative cores veto overlap.
    // Other foreground seeds use 70% of the main radius.
    function proposal(
      radiusFactor,
      gain = 0.75,
      space = 0.65,
      repel = 0.2,
      hard = 1,
      vertical = 1,
      soft = 0,
      late = 9,
      release = 1,
      shift = 0,
      local = 0,
      connect = 0,
    ) {
      let envelope = buf(),
        basic = !radiusFactor
      let z = buf(),
        lock = buf(),
        margin = buf(),
        hot = buf(),
        score = buf(),
        base = buf()
      for (let i = 0; i < n; i++) {
        let bias = geo[i]
        hot[i] = warm[i]
        if (!basic) {
          let x = i % w,
            y = (i / w) | 0,
            positiveDist = 1e6,
            negativeDist = toBackground[i] / (seedScale * 0.33)
          for (let p of positives)
            positiveDist = min(
              positiveDist,
              sqrt((x - p[0]) ** 2 + ((y - p[1]) / vertical) ** 2) /
                (negativeCount
                  ? seedScale * radiusFactor * (p == positives[0] ? 1 : 0.7)
                  : gridScale * radiusFactor),
            )
          envelope[i] = positiveDist
          if (positiveDist < hard) {
            lock[i] = 1
            margin[i] = 1 - positiveDist / hard
          }
          if (negativeDist < 1) {
            lock[i] = -1
            margin[i] = negativeDist - 1
          }
          hot[i] =
            warm[i] * 0.3 + (negativeCount ? 0.7 : 0.9) * exp(-0.4 * positiveDist * positiveDist)
          bias =
            bias * gain +
            space * clip(1.3 - positiveDist, 2) +
            shift -
            (negativeCount ? repel * clip(1.8 - negativeDist, 1) : 0)
          // Soft support between positive seeds, extended slightly past either end.
          if (connect) {
            let ray = 1e8
            for (let p of positives)
              for (let q of positives)
                if (p[3] < q[3]) {
                  let u = q[0] - p[0],
                    v = q[1] - p[1]
                  let t = max(-0.35, min(1.35, ((x - p[0]) * u + (y - p[1]) * v) / (u * u + v * v)))
                  ray = min(ray, distanceSq(x, y, p[0] + u * t, p[1] + v * t))
                }
            bias += connect * exp((-3 * ray) / (seedScale * seedScale))
          }
        }
        score[i] = bias
        z[i] = pin[i] || lock[i] || Math.tanh((bias + init * hot[i]) * 2)
      }
      dualX.fill(0)
      dualY.fill(0)
      let round = 0
      // Re-estimate RGB histograms from confident cells, varying bin widths.
      for (let step of [0, 32, 24, 16, 32, 20, 14]) {
        let odds = step && colorOdds(step, z, hot, discount, envelope, local, prior, 0.5)
        for (let i = 0; i < n; i++) {
          if (round == late && abs(margin[i]) < 1 - release) lock[i] = 0
          base[i] = score[i] + soft * margin[i] + (step ? boost * odds(i) : init * hot[i])
        }
        // Favor assignments supported by a region at multiple scales.
        // Preserve competing shape proposals when there are no negatives.
        if ((negativeCount || basic) && round >= 3 && round % 2) {
          let region = poolRegions(z)
          for (let i = 0; i < n; i++)
            base[i] += (negativeCount ? 0.5 : 0.25) * (region[i] - 0.6 * z[i])
        }
        optimize(z, base, lock, k || negativeCount ? passes : 14)
        round++
      }
      vote(clean(z), basic)
    }
    if (k) proposal()
    else {
      if (negativeCount) {
        for (let a of [0.55, 0.65, 0.75]) {
          for (let q of [0.5, 0])
            proposal(a, 0.55, 0.75, 0.25, 0.94, 1, 0, 8, 1, 0, q, q ? 0.45 : 0.1)
          proposal(a)
        }
      } else {
        // Without a negative, try several relative scales and both round and tall cores.
        for (let scale of [0.045, 0.066, 0.09, 0.12, 0.16, 0.205]) {
          proposal(scale, 0.3, 1.5, 0, 0.68, 1.65, 5, 2, 0.6)
          proposal(scale, 0.55, 0.85, 0, 1.05, 1, 10, 4, 0.75, 0.45)
        }
      }
    }
  }
  combineVotes()
  sums = sums.map((x) => x / (total || 1))

  // Redistribute the fused confidence along nested regions, without
  // discarding the original cell-wise evidence.
  let pooled = poolRegions(sums, 0.44)
  if (negativeCount)
    for (let i = 0; i < n; i++)
      sums[i] += (negativeCount > 1 ? 0.55 : 0.25) * (0.5 * pooled[i] + 0.5 - sums[i])
  let out = sums.map((x) => +(x >= (negativeCount > 1 ? 0.45 : negativeCount ? 0.5 : 0.48)))

  // Narrow-band contour repair. Reward short gaps enclosed from several directions.
  out = refine(out)
  function refine(out) {
    const smooth = 2,
      edge = 1900,
      color = 0.5,
      decay = !negativeCount ? 0.8 : 1.4,
      uncertain = negativeCount ? 0.8 : 0.3,
      hardness = 0.7,
      leak = negativeCount ? 0.13 : 0.18,
      join = 0.9,
      win = 0.55,
      offset = negativeCount ? 0.25 : 0.5,
      steps = 20
    let fg = depth(out, 1),
      bg = depth(out, 0),
      z = buf(),
      base = buf(),
      locked = buf(),
      thick = 1
    for (let x of fg) thick = max(x, thick)
    let scale = max(1, thick * leak),
      range = min(25, thick * win)
    for (let i = 0; i < n; i++) {
      let d = fg[i] - bg[i]
      z[i] = clip(2 * sums[i] - 1)
      // With a single seed, allow regions to influence the uncertain contour
      // without overriding the interior and exterior away from the boundary.
      base[i] =
        offset +
        (!negativeCount ? 0.5 * pooled[i] + 0.06 : 0) +
        clip(d / scale, 3) * decay +
        uncertain * z[i]
      limitX[i] = i % w ? smooth / (1 + contrastX[i] / edge) : 0
      limitY[i] = i >= w ? smooth / (1 + contrastY[i] / edge) : 0
      if (abs(d) > scale * 2.5) locked[i] = d > 0 ? 1 : -1
      if (!out[i] && bg[i] <= range) {
        let enclosed = 0
        for (let j of [1, w, w - 1, w + 1]) {
          for (let dir of [-1, 1]) {
            for (let a = 1; a <= range; a++) {
              let p = i + a * j * dir
              if (p < 0 || p >= n || abs((p % w) - (i % w)) > a) break
              if (out[p]) {
                enclosed++
                break
              }
            }
          }
        }
        base[i] += join * max(0, enclosed - 3)
      }
    }
    let confidence = fg.map((x, i) => min(1, (x + bg[i]) / (scale * 2)))
    for (let step of [20, 34]) {
      let odds = colorOdds(step, out, 0, 0, 0, 0, hardness, 0.25, confidence)
      for (let i = 0; i < n; i++) base[i] += color * 0.5 * odds(i)
    }
    dualX.fill(0)
    dualY.fill(0)
    optimize(z, base, locked, steps)
    return clean(z)
  }

  return render(out)
  function render(out) {
    // Joint spatial and color interpolation near boundaries.
    for (let i = 0; i < pixelCount; i++) {
      let x = i % W,
        y = (i / W) | 0,
        j = grid(x, y),
        jx = j % w,
        jy = (j / w) | 0,
        v = out[j]
      if (out[j - 1] != v || out[j + 1] != v || out[j - w] != v || out[j + w] != v) {
        let a = 0,
          c = 0,
          u = (x + 0.5) / cellSize - 0.5,
          l = (y + 0.5) / cellSize - 0.5
        for (let t = max(0, jy - 1); t <= min(h - 1, jy + 1); t++)
          for (let k = max(0, jx - 1); k <= min(w - 1, jx + 1); k++) {
            let p = t * w + k
            let weight =
              1 /
              (1 +
                distanceSq(k, t, u, l) * 3 +
                (distanceSq(pixels[4 * i], pixels[4 * i + 1], r[p], g[p]) +
                  (pixels[4 * i + 2] - b[p]) ** 2) /
                  550) **
                2
            a += weight * out[p]
            c += weight
          }
        v = a / c
      }
      mask[i] = +(v >= 0.49)
    }
    for (let [x, y, f] of points) mask[x + y * W] = f
    return mask
  }
}
