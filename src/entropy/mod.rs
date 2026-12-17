//! Entropy coding: hybrid-uint tokenisation, context clustering, ANS
//! distributions and the interleaved ANS bitstream.

mod ans;

use crate::bit_writer::{BitWriter, bits_for};
use crate::parallel::par_map;
use ans::{AnsDist, XLOGX_N, estimate_cost, xlogx_table, xlogx_with};

/// A value to be entropy coded in a given context.
///
/// Packed to 6 bytes (instead of 8): a frame holds one token per sample, so
/// this is a quarter less memory for the token buffers. Fields are read by
/// value only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, packed)]
pub struct Token {
    ctx: u16,
    value: u32,
}

impl Token {
    #[inline]
    pub fn new(ctx: u32, value: u32) -> Self {
        debug_assert!(ctx <= u32::from(u16::MAX));
        Token { ctx: ctx as u16, value }
    }

    #[inline]
    pub fn ctx(self) -> u32 {
        u32::from(self.ctx)
    }

    #[inline]
    pub fn value(self) -> u32 {
        self.value
    }
}

/// Map a signed integer to the unsigned value JPEG XL codes.
#[inline]
pub fn pack_signed(v: i32) -> u32 {
    if v >= 0 { (v as u32) << 1 } else { ((-(v as i64)) as u32) * 2 - 1 }
}

/// Hybrid integer configuration: values below `2^split_exp` are coded as
/// their own token, larger ones as a token holding the exponent plus the top
/// `msb` and bottom `lsb` bits, the rest are raw bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridUint {
    split_exp: u32,
    msb: u32,
    lsb: u32,
}

impl HybridUint {
    pub const DEFAULT: HybridUint = HybridUint::new(4, 2, 0);

    pub const fn new(split_exp: u32, msb: u32, lsb: u32) -> Self {
        HybridUint { split_exp, msb, lsb }
    }

    /// (token, number of raw bits, raw bits)
    #[inline]
    pub fn encode(self, v: u32) -> (u32, u32, u32) {
        let split = 1u32 << self.split_exp;
        if v < split {
            return (v, 0, 0);
        }
        let n = 31 - v.leading_zeros();
        let m = v - (1 << n);
        let token = split
            + ((n - self.split_exp) << (self.msb + self.lsb))
            + ((m >> (n - self.msb)) << self.lsb)
            + (m & ((1 << self.lsb) - 1));
        let nbits = n - self.msb - self.lsb;
        let bits = (m >> self.lsb) & ((1u32 << nbits).wrapping_sub(1));
        (token, nbits, bits)
    }

    fn write(self, w: &mut BitWriter, log_alpha: u32) {
        w.write(bits_for(log_alpha), u64::from(self.split_exp));
        if self.split_exp != log_alpha {
            w.write(bits_for(self.split_exp), u64::from(self.msb));
            w.write(bits_for(self.split_exp - self.msb), u64::from(self.lsb));
        }
    }
}

const CANDIDATE_CONFIGS: [HybridUint; 14] = [
    HybridUint::new(4, 2, 0),
    HybridUint::new(4, 1, 0),
    HybridUint::new(4, 0, 0),
    HybridUint::new(4, 1, 1),
    HybridUint::new(3, 1, 0),
    HybridUint::new(3, 2, 0),
    HybridUint::new(5, 2, 0),
    HybridUint::new(5, 1, 0),
    HybridUint::new(5, 2, 1),
    HybridUint::new(6, 2, 0),
    HybridUint::new(2, 0, 0),
    HybridUint::new(1, 0, 0),
    HybridUint::new(0, 0, 0),
    HybridUint::new(2, 1, 0),
];

/// How hard to try when building the code.
#[derive(Clone, Copy, Debug)]
pub struct CodeOptions {
    pub max_clusters: usize,
    /// Try several hybrid-uint configurations per cluster.
    pub tune_configs: bool,
    /// Worker threads for the histogram and tuning passes.
    pub threads: usize,
    /// Rounds of re-assigning contexts to clusters after the seeding (only
    /// worth it for codes with many sparse contexts).
    pub refine_rounds: usize,
}

impl Default for CodeOptions {
    fn default() -> Self {
        CodeOptions { max_clusters: 64, tune_configs: true, threads: 1, refine_rounds: 0 }
    }
}

#[derive(Debug, Clone)]
struct Cluster {
    config: HybridUint,
    dist: AnsDist,
}

/// A complete entropy code: context map, per-cluster hybrid-uint configs and
/// ANS distributions.
#[derive(Debug, Clone)]
pub struct EntropyCode {
    context_map: Vec<u8>,
    clusters: Vec<Cluster>,
    log_alpha: u32,
}

fn histogram(tokens: impl Iterator<Item = u32>, hist: &mut Vec<u32>) {
    for t in tokens {
        let t = t as usize;
        if t >= hist.len() {
            hist.resize(t + 1, 0);
        }
        hist[t] += 1;
    }
}

fn add_into(dst: &mut Vec<u32>, src: &[u32]) {
    if dst.len() < src.len() {
        dst.resize(src.len(), 0);
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// Cut the token streams into at most about `threads` pieces of similar size.
fn split_pieces<'a>(streams: &[&'a [Token]], threads: usize) -> Vec<&'a [Token]> {
    let total: usize = streams.iter().map(|s| s.len()).sum();
    if threads <= 1 {
        return streams.to_vec();
    }
    let max = total.div_ceil(threads * 2).max(1 << 14);
    let mut out = Vec::new();
    for s in streams {
        out.extend(s.chunks(max));
    }
    out
}

/// Count repeated values once, so configuration tuning need not encode every
/// sample fourteen times. Bound the temporary storage to 4 MiB; unusual large
/// values or many wide alphabets fall back to visiting the original tokens.
fn value_histograms(pieces: &[&[Token]], context_map: &[u8], num_clusters: usize) -> Option<Vec<Vec<u32>>> {
    let mut hists = vec![Vec::new(); num_clusters];
    let mut entries = 0;
    for piece in pieces {
        for &t in *piece {
            let value = t.value() as usize;
            if value >= 1 << 16 {
                return None;
            }
            let hist = &mut hists[context_map[t.ctx() as usize] as usize];
            if value >= hist.len() {
                let len = (value + 1).next_power_of_two().max(4);
                entries += len - hist.len();
                if entries > 1 << 20 {
                    return None;
                }
                hist.resize(len, 0);
            }
            hist[value] += 1;
        }
    }
    // Scanning sparse alphabets must not cost more than the original pass.
    let samples: usize = pieces.iter().map(|p| p.len()).sum();
    (entries <= samples).then_some(hists)
}

fn visit_values(
    pieces: &[&[Token]],
    context_map: &[u8],
    hists: Option<&[Vec<u32>]>,
    mut visit: impl FnMut(usize, u32, u32),
) {
    if let Some(hists) = hists {
        for (c, hist) in hists.iter().enumerate() {
            for (value, &count) in hist.iter().enumerate() {
                if count != 0 {
                    visit(c, value as u32, count);
                }
            }
        }
    } else {
        for piece in pieces {
            for &t in *piece {
                visit(context_map[t.ctx() as usize] as usize, t.value(), 1);
            }
        }
    }
}

/// Nonzero bins of one used context histogram.
struct SparseHist {
    alphabet: usize,
    total: u64,
    sum_xlogx: f64,
    entries: Vec<(u16, u32)>,
}

impl SparseHist {
    fn from_dense(h: &[u32], table: &[f64; XLOGX_N]) -> Self {
        let mut total = 0u64;
        let mut sum_xlogx = 0.0;
        let mut entries = Vec::new();
        for (sym, &c) in h.iter().enumerate() {
            if c > 0 {
                total += u64::from(c);
                sum_xlogx += xlogx_with(table, u64::from(c));
                entries.push((sym as u16, c));
            }
        }
        SparseHist { alphabet: h.len(), total, sum_xlogx, entries }
    }

    fn cost(&self, table: &[f64; XLOGX_N]) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let nonzero = self.entries.len();
        if nonzero <= 1 {
            return 12.0;
        }
        let header = 12.0 + 8.0 * nonzero as f64 + 5.0 * (self.alphabet - nonzero) as f64;
        xlogx_with(table, self.total) - self.sum_xlogx + header
    }
}

#[derive(Clone, Default)]
struct ClusterHist {
    counts: Vec<u32>,
    total: u64,
    nonzero: usize,
    sum_xlogx: f64,
}

impl ClusterHist {
    fn from_dense(h: &[u32], table: &[f64; XLOGX_N]) -> Self {
        let mut total = 0u64;
        let mut nonzero = 0usize;
        let mut sum_xlogx = 0.0;
        for &c in h {
            if c > 0 {
                total += u64::from(c);
                nonzero += 1;
                sum_xlogx += xlogx_with(table, u64::from(c));
            }
        }
        ClusterHist { counts: h.to_vec(), total, nonzero, sum_xlogx }
    }

    fn from_sparse(s: &SparseHist) -> Self {
        let mut counts = vec![0u32; s.alphabet];
        for &(sym, v) in &s.entries {
            counts[usize::from(sym)] = v;
        }
        ClusterHist { counts, total: s.total, nonzero: s.entries.len(), sum_xlogx: s.sum_xlogx }
    }

    fn cost(&self, table: &[f64; XLOGX_N]) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        if self.nonzero <= 1 {
            return 12.0;
        }
        let header = 12.0 + 8.0 * self.nonzero as f64 + 5.0 * (self.counts.len() - self.nonzero) as f64;
        xlogx_with(table, self.total) - self.sum_xlogx + header
    }

    fn add_sparse(&mut self, s: &SparseHist, table: &[f64; XLOGX_N]) {
        if self.counts.len() < s.alphabet {
            self.counts.resize(s.alphabet, 0);
        }
        self.total += s.total;
        for &(sym, v) in &s.entries {
            let c = &mut self.counts[usize::from(sym)];
            let old = *c;
            if old == 0 {
                self.nonzero += 1;
            } else {
                self.sum_xlogx -= xlogx_with(table, u64::from(old));
            }
            let new = old + v;
            *c = new;
            self.sum_xlogx += xlogx_with(table, u64::from(new));
        }
    }

    fn sub_sparse(&mut self, s: &SparseHist, table: &[f64; XLOGX_N]) {
        self.total -= s.total;
        for &(sym, v) in &s.entries {
            let c = &mut self.counts[usize::from(sym)];
            let old = *c;
            self.sum_xlogx -= xlogx_with(table, u64::from(old));
            let new = old - v;
            *c = new;
            if new == 0 {
                self.nonzero -= 1;
            } else {
                self.sum_xlogx += xlogx_with(table, u64::from(new));
            }
        }
        if self.nonzero == 0 {
            self.sum_xlogx = 0.0;
        }
    }

    fn merged_cost_sparse(&self, s: &SparseHist, table: &[f64; XLOGX_N]) -> f64 {
        let total = self.total + s.total;
        if total == 0 {
            return 0.0;
        }
        let alphabet = self.counts.len().max(s.alphabet);
        let mut nonzero = self.nonzero;
        let mut sx = self.sum_xlogx;
        for &(sym, v) in &s.entries {
            let old = self.counts.get(usize::from(sym)).copied().unwrap_or(0);
            if old == 0 {
                nonzero += 1;
            } else {
                sx -= xlogx_with(table, u64::from(old));
            }
            sx += xlogx_with(table, u64::from(old + v));
        }
        if nonzero <= 1 {
            return 12.0;
        }
        let header = 12.0 + 8.0 * nonzero as f64 + 5.0 * (alphabet - nonzero) as f64;
        xlogx_with(table, total) - sx + header
    }

    fn removed_cost_sparse(&self, s: &SparseHist, table: &[f64; XLOGX_N]) -> f64 {
        let total = self.total - s.total;
        if total == 0 {
            return 0.0;
        }
        let alphabet = self.counts.len();
        let mut nonzero = self.nonzero;
        let mut sx = self.sum_xlogx;
        for &(sym, v) in &s.entries {
            let old = self.counts[usize::from(sym)];
            sx -= xlogx_with(table, u64::from(old));
            let new = old - v;
            if new == 0 {
                nonzero -= 1;
            } else {
                sx += xlogx_with(table, u64::from(new));
            }
        }
        if nonzero <= 1 {
            return 12.0;
        }
        let header = 12.0 + 8.0 * nonzero as f64 + 5.0 * (alphabet - nonzero) as f64;
        xlogx_with(table, total) - sx + header
    }

    fn add_cluster(&mut self, other: &ClusterHist, table: &[f64; XLOGX_N]) {
        if self.counts.len() < other.counts.len() {
            self.counts.resize(other.counts.len(), 0);
        }
        self.total += other.total;
        for (d, &v) in self.counts.iter_mut().zip(&other.counts) {
            if v == 0 {
                continue;
            }
            let old = *d;
            if old == 0 {
                self.nonzero += 1;
            } else {
                self.sum_xlogx -= xlogx_with(table, u64::from(old));
            }
            let new = old + v;
            *d = new;
            self.sum_xlogx += xlogx_with(table, u64::from(new));
        }
    }

    fn merged_cost_cluster(&self, other: &ClusterHist, table: &[f64; XLOGX_N]) -> f64 {
        let total = self.total + other.total;
        if total == 0 {
            return 0.0;
        }
        let (base, add) = if self.counts.len() >= other.counts.len() { (self, other) } else { (other, self) };
        let alphabet = base.counts.len();
        let mut nonzero = base.nonzero;
        let mut sx = base.sum_xlogx;
        for (&old, &v) in base.counts.iter().zip(&add.counts) {
            if v == 0 {
                continue;
            }
            if old == 0 {
                nonzero += 1;
            } else {
                sx -= xlogx_with(table, u64::from(old));
            }
            sx += xlogx_with(table, u64::from(old + v));
        }
        if nonzero <= 1 {
            return 12.0;
        }
        let header = 12.0 + 8.0 * nonzero as f64 + 5.0 * (alphabet - nonzero) as f64;
        xlogx_with(table, total) - sx + header
    }
}

/// Group contexts with similar statistics. Returns the context map.
fn cluster(hists: &[Vec<u32>], max_clusters: usize, refine_rounds: usize) -> (Vec<u8>, usize) {
    let max_clusters = max_clusters.clamp(1, 255);
    let table = xlogx_table();
    let used: Vec<usize> =
        hists.iter().enumerate().filter_map(|(i, h)| h.iter().any(|&c| c > 0).then_some(i)).collect();
    if used.is_empty() {
        return (vec![0; hists.len()], 1);
    }
    // Seed clusters: farthest-first among the used contexts.
    let mut cluster_hist: Vec<ClusterHist> = Vec::with_capacity(used.len().min(max_clusters));
    let mut assign = vec![0usize; hists.len()];
    if used.len() <= max_clusters {
        for (k, &i) in used.iter().enumerate() {
            cluster_hist.push(ClusterHist::from_dense(&hists[i], table));
            assign[i] = k;
        }
    } else {
        let sparse: Vec<SparseHist> = used.iter().map(|&i| SparseHist::from_dense(&hists[i], table)).collect();
        let costs: Vec<f64> = sparse.iter().map(|s| s.cost(table)).collect();
        let first = (0..used.len()).max_by(|&a, &b| costs[a].total_cmp(&costs[b])).unwrap();
        let first_ch = ClusterHist::from_sparse(&sparse[first]);
        let first_cost = costs[first];
        let mut seed_hists = vec![first_ch];
        let mut seed_costs = vec![first_cost];
        let mut dist: Vec<f64> = (0..used.len())
            .map(|j| seed_hists[0].merged_cost_sparse(&sparse[j], table) - costs[j] - first_cost)
            .collect();
        while seed_hists.len() < max_clusters {
            let (k, &d) = dist.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            if d <= 0.0 {
                break;
            }
            let scost = costs[k];
            let sch = ClusterHist::from_sparse(&sparse[k]);
            for (j, cur) in dist.iter_mut().enumerate() {
                let dd = sch.merged_cost_sparse(&sparse[j], table) - costs[j] - scost;
                if dd < *cur {
                    *cur = dd;
                }
            }
            seed_hists.push(sch);
            seed_costs.push(scost);
        }
        cluster_hist = vec![ClusterHist::default(); seed_hists.len()];
        for (&i, sh) in used.iter().zip(&sparse) {
            let best = seed_hists
                .iter()
                .zip(&seed_costs)
                .enumerate()
                .map(|(k, (ch, &sc))| (k, ch.merged_cost_sparse(sh, table) - sc))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0;
            assign[i] = best;
            cluster_hist[best].add_sparse(sh, table);
        }
        // Refinement (k-means style): move each context to the cluster where
        // it costs least, now that the clusters, not just their seeds, are
        // known. Sparse contexts in particular end up better placed.
        let mut ccost: Vec<f64> = cluster_hist.iter().map(|h| h.cost(table)).collect();
        for _ in 0..refine_rounds {
            let mut moved = 0;
            for (&i, sh) in used.iter().zip(&sparse) {
                let k0 = assign[i];
                let without_cost = cluster_hist[k0].removed_cost_sparse(sh, table);
                let mut best = (ccost[k0] - without_cost, k0);
                for (k, (ch, &cc)) in cluster_hist.iter().zip(&ccost).enumerate() {
                    if k != k0 {
                        let d = ch.merged_cost_sparse(sh, table) - cc;
                        if d < best.0 {
                            best = (d, k);
                        }
                    }
                }
                if best.1 != k0 {
                    let k = best.1;
                    cluster_hist[k0].sub_sparse(sh, table);
                    ccost[k0] = without_cost;
                    cluster_hist[k].add_sparse(sh, table);
                    ccost[k] = cluster_hist[k].cost(table);
                    assign[i] = k;
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
    }
    // Greedy pairwise merging while it saves bits.
    let n = cluster_hist.len();
    let mut alive = vec![true; n];
    let mut ccost: Vec<f64> = cluster_hist.iter().map(|h| h.cost(table)).collect();
    let mut delta = vec![f64::INFINITY; n * n];
    for a in 0..n {
        for b in a + 1..n {
            delta[a * n + b] = cluster_hist[a].merged_cost_cluster(&cluster_hist[b], table) - ccost[a] - ccost[b];
        }
    }
    let mut remap: Vec<usize> = (0..n).collect();
    loop {
        let mut best = (f64::INFINITY, 0, 0);
        for a in 0..n {
            if !alive[a] {
                continue;
            }
            let row = &delta[a * n..a * n + n];
            for b in a + 1..n {
                if alive[b] && row[b] < best.0 {
                    best = (row[b], a, b);
                }
            }
        }
        let (d, a, b) = best;
        if d.is_nan() || d >= 0.0 {
            break;
        }
        let hb = std::mem::take(&mut cluster_hist[b]);
        cluster_hist[a].add_cluster(&hb, table);
        alive[b] = false;
        for r in remap.iter_mut() {
            if *r == b {
                *r = a;
            }
        }
        ccost[a] = cluster_hist[a].cost(table);
        for c in 0..n {
            if c != a && alive[c] {
                let v = cluster_hist[a].merged_cost_cluster(&cluster_hist[c], table) - ccost[a] - ccost[c];
                let (x, y) = if a < c { (a, c) } else { (c, a) };
                delta[x * n + y] = v;
            }
        }
    }
    // Renumber in order of first use so the map has no holes.
    let mut new_id = vec![usize::MAX; n];
    let mut next = 0;
    let mut map = vec![0u8; hists.len()];
    for &i in &used {
        let c = remap[assign[i]];
        if new_id[c] == usize::MAX {
            new_id[c] = next;
            next += 1;
        }
        map[i] = new_id[c] as u8;
    }
    (map, next.max(1))
}

impl EntropyCode {
    /// Build a code for `num_ctx` contexts from every token that will be
    /// written with it (possibly split over several streams).
    pub fn build(streams: &[&[Token]], num_ctx: usize, opts: CodeOptions) -> Self {
        let num_ctx = num_ctx.max(1);
        assert!(num_ctx <= 1 << 16, "too many contexts for 16-bit token contexts");
        let pieces = split_pieces(streams, opts.threads);
        let mut hists: Vec<Vec<u32>> = vec![Vec::new(); num_ctx];
        let per_worker = pieces.len().div_ceil(opts.threads.max(1)).max(1);
        let groups: Vec<&[&[Token]]> = pieces.chunks(per_worker).collect();
        for part in par_map(groups.len(), opts.threads, |g| {
            let mut hists: Vec<Vec<u32>> = vec![Vec::new(); num_ctx];
            for piece in groups[g] {
                for t in piece.iter() {
                    let (tok, _, _) = HybridUint::DEFAULT.encode(t.value());
                    let h = &mut hists[t.ctx() as usize];
                    let tok = tok as usize;
                    if tok >= h.len() {
                        h.resize(tok + 1, 0);
                    }
                    h[tok] += 1;
                }
            }
            hists
        }) {
            for (d, s) in hists.iter_mut().zip(&part) {
                add_into(d, s);
            }
        }
        let (context_map, num_clusters) =
            if num_ctx == 1 { (vec![0], 1) } else { cluster(&hists, opts.max_clusters, opts.refine_rounds) };
        // Pick a hybrid-uint config per cluster.
        let mut configs = vec![HybridUint::DEFAULT; num_clusters];
        let values = if opts.tune_configs {
            let values = value_histograms(&pieces, &context_map, num_clusters);
            // Integer histogram counts and raw-bit totals remain exact, so
            // aggregating repeated values preserves configuration selection.
            let costs: Vec<(Vec<Option<f64>>, Vec<bool>)> = par_map(CANDIDATE_CONFIGS.len(), opts.threads, |ci| {
                let cfg = CANDIDATE_CONFIGS[ci];
                let mut hist: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
                let mut extra = vec![0u64; num_clusters];
                let mut used = vec![false; num_clusters];
                let mut bad = vec![false; num_clusters];
                visit_values(&pieces, &context_map, values.as_deref(), |c, value, count| {
                    used[c] = true;
                    let (tok, n, _) = cfg.encode(value);
                    if tok >= 256 {
                        bad[c] = true;
                        return;
                    }
                    extra[c] += u64::from(n) * u64::from(count);
                    let h = &mut hist[c];
                    if tok as usize >= h.len() {
                        h.resize(tok as usize + 1, 0);
                    }
                    h[tok as usize] += count;
                });
                let cost =
                    (0..num_clusters).map(|c| (!bad[c]).then(|| estimate_cost(&hist[c]) + extra[c] as f64)).collect();
                (cost, used)
            });
            for c in 0..num_clusters {
                if !costs[0].1[c] {
                    continue;
                }
                let mut best = (f64::INFINITY, HybridUint::DEFAULT);
                for (ci, &cfg) in CANDIDATE_CONFIGS.iter().enumerate() {
                    if let Some(cost) = costs[ci].0[c]
                        && cost < best.0
                    {
                        best = (cost, cfg);
                    }
                }
                configs[c] = best.1;
            }
            values
        } else {
            None
        };
        // Final histograms.
        let mut chists: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
        if !opts.tune_configs {
            // Configs are all HybridUint::DEFAULT, so merge the pass-1 histograms.
            for (ctx, h) in hists.iter().enumerate() {
                add_into(&mut chists[context_map[ctx] as usize], h);
            }
        } else if let Some(values) = values {
            // Derive final histograms from the aggregated value counts without
            // scanning every token a third time.
            for (c, hist) in values.iter().enumerate() {
                let cfg = configs[c];
                let ch = &mut chists[c];
                for (value, &count) in hist.iter().enumerate() {
                    if count != 0 {
                        let (tok, _, _) = cfg.encode(value as u32);
                        let tok = tok as usize;
                        if tok >= ch.len() {
                            ch.resize(tok + 1, 0);
                        }
                        ch[tok] += count;
                    }
                }
            }
        } else {
            for part in par_map(groups.len(), opts.threads, |g| {
                let mut chists: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
                for piece in groups[g] {
                    for t in piece.iter() {
                        let c = context_map[t.ctx() as usize] as usize;
                        let (tok, _, _) = configs[c].encode(t.value());
                        histogram(std::iter::once(tok), &mut chists[c]);
                    }
                }
                chists
            }) {
                for (d, s) in chists.iter_mut().zip(&part) {
                    add_into(d, s);
                }
            }
        }
        let max_tok = chists.iter().map(|h| h.len()).max().unwrap_or(1);
        let log_alpha = (5..=8).find(|&l| (1usize << l) >= max_tok).expect("token alphabet too large");
        let clusters = chists
            .iter()
            .zip(configs)
            .map(|(h, config)| Cluster { config, dist: AnsDist::new(h, log_alpha) })
            .collect();
        EntropyCode { context_map, clusters, log_alpha }
    }

    /// Write the code description (LZ77 flag, context map, configs and
    /// distributions).
    pub fn write_header(&self, w: &mut BitWriter) {
        w.write_bool(false); // no LZ77
        self.write_context_map(w);
        w.write_bool(false); // ANS, not prefix codes
        w.write(2, u64::from(self.log_alpha - 5));
        for c in &self.clusters {
            c.config.write(w, self.log_alpha);
        }
        for c in &self.clusters {
            c.dist.write(w);
        }
    }

    fn write_context_map(&self, w: &mut BitWriter) {
        write_context_map(&self.context_map, w);
    }

    /// Write an ANS stream of tokens (initial state followed by interleaved
    /// renormalisation words and raw bits).
    pub fn write_tokens(&self, tokens: &[Token], w: &mut BitWriter) {
        // The reverse pass only needs the symbol, and the forward pass only
        // needs the raw bits. Store refill flags as a bitset and push refill
        // words LIFO so the forward pass simply pops them.
        let mut refill_mask = vec![0u64; tokens.len().div_ceil(64)];
        let mut refill_words: Vec<u16> = Vec::new();
        let mut state: u32 = 0x130000;
        for (i, &t) in tokens.iter().enumerate().rev() {
            let c = &self.clusters[self.context_map[t.ctx() as usize] as usize];
            let (s, _, _) = c.config.encode(t.value());
            let dist = &c.dist;
            let freq = u32::from(dist.freq[s as usize]);
            debug_assert!(freq > 0, "symbol {s} has zero frequency");
            if (state >> 20) >= freq {
                refill_mask[i >> 6] |= 1u64 << (i & 63);
                refill_words.push(state as u16);
                state >>= 16;
            }
            let (q, r) = dist.div_mod(s as usize, state);
            state = (q << 12) + dist.slot(s as usize, r);
        }
        w.write(32, u64::from(state));
        for (i, &t) in tokens.iter().enumerate() {
            let c = &self.clusters[self.context_map[t.ctx() as usize] as usize];
            let (_, n, b) = c.config.encode(t.value());
            if (refill_mask[i >> 6] >> (i & 63)) & 1 != 0 {
                let r = refill_words.pop().expect("refill word missing");
                w.write(16, u64::from(r));
            }
            w.write(n, u64::from(b));
        }
        debug_assert!(refill_words.is_empty());
    }
}

/// Write a context map (simple, entropy-coded or MTF + entropy-coded,
/// whichever is smallest).
pub fn write_context_map(context_map: &[u8], w: &mut BitWriter) {
    let n = context_map.len();
    if n == 1 {
        return;
    }
    let max = *context_map.iter().max().unwrap() as u32;
    let nbits = bits_for(max);
    let simple_bits = if nbits <= 3 { Some(3 + n * nbits as usize) } else { None };
    // Even an empty ANS stream has a 32-bit state. Tiny simple maps
    // cannot benefit from building an entropy code (with or without MTF).
    if let Some(bits) = simple_bits
        && bits <= 32
    {
        w.write_bool(true);
        w.write(2, u64::from(nbits));
        for &c in context_map {
            w.write(nbits, u64::from(c));
        }
        return;
    }
    // Entropy-coded alternative.
    let tokens: Vec<Token> = context_map.iter().map(|&c| Token::new(0, u32::from(c))).collect();
    let code = EntropyCode::build(&[&tokens], 1, CodeOptions { max_clusters: 1, ..CodeOptions::default() });
    let mut coded = BitWriter::new();
    coded.write_bool(false); // no MTF
    code.write_header(&mut coded);
    code.write_tokens(&tokens, &mut coded);

    // MTF can make runs of related contexts much cheaper. Compare actual
    // encoded headers so it is never selected just on an entropy estimate.
    let mut order: Vec<u8> = (0..=255).collect();
    let mtf_tokens: Vec<Token> = context_map
        .iter()
        .map(|&c| {
            let index = order.iter().position(|&v| v == c).unwrap();
            order[..=index].rotate_right(1);
            Token::new(0, index as u32)
        })
        .collect();
    let mtf_code = EntropyCode::build(&[&mtf_tokens], 1, CodeOptions { max_clusters: 1, ..CodeOptions::default() });
    let mut mtf = BitWriter::new();
    mtf.write_bool(true);
    mtf_code.write_header(&mut mtf);
    mtf_code.write_tokens(&mtf_tokens, &mut mtf);
    if mtf.bits_written() < coded.bits_written() {
        coded = mtf;
    }
    match simple_bits {
        Some(bits) if bits <= coded.bits_written() => {
            w.write_bool(true);
            w.write(2, u64::from(nbits));
            for &c in context_map {
                w.write(nbits, u64::from(c));
            }
        }
        _ => {
            w.write_bool(false);
            w.append(&coded);
        }
    }
}

/// Code a single stream with its own code: header followed by the tokens.
pub fn write_stream(tokens: &[Token], num_ctx: usize, opts: CodeOptions, w: &mut BitWriter) {
    let code = EntropyCode::build(&[tokens], num_ctx, opts);
    code.write_header(w);
    code.write_tokens(tokens, w);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregated_tuning_matches_individual_values() {
        let tokens: Vec<_> =
            (0..100_000).map(|i| Token::new(i % 3, (i * 17) % 513)).chain([Token::new(2, 65_535)]).collect();
        let pieces = [&tokens[..123], &tokens[123..]];
        let map = [0, 1, 0]; // Include merging and an unused cluster.
        let hists = value_histograms(&pieces, &map, 3).unwrap();
        for cfg in CANDIDATE_CONFIGS {
            let evaluate = |values: Option<&[Vec<u32>]>| {
                let mut hist = [[0u32; 256]; 3];
                let mut extra = [0u64; 3];
                let mut bad = [false; 3];
                let mut used = [false; 3];
                visit_values(&pieces, &map, values, |c, value, count| {
                    used[c] = true;
                    let (tok, n, _) = cfg.encode(value);
                    if tok >= 256 {
                        bad[c] = true;
                    } else {
                        hist[c][tok as usize] += count;
                        extra[c] += u64::from(n) * u64::from(count);
                    }
                });
                (hist, extra, bad, used)
            };
            assert_eq!(evaluate(Some(&hists)), evaluate(None), "{cfg:?}");
        }
        assert!(value_histograms(&[&[]], &map, 3).is_some());
        assert!(value_histograms(&[&[Token::new(0, 4095)]], &map, 3).is_none());
        assert!(value_histograms(&[&[Token::new(0, 65_536)]], &map, 3).is_none());
        let wide: Vec<_> = (0..17).map(|c| Token::new(c, 65_535)).collect();
        let map: Vec<_> = (0..17).collect();
        assert!(value_histograms(&[&wide], &map, 17).is_none());
    }

    /// Retain the former materialized algorithm as a byte-for-byte reference.
    fn write_tokens_reference(code: &EntropyCode, tokens: &[Token]) -> Vec<u8> {
        let coded: Vec<_> = tokens
            .iter()
            .map(|t| {
                let c = code.context_map[t.ctx() as usize] as usize;
                let (symbol, n, bits) = code.clusters[c].config.encode(t.value());
                (c, symbol, n, bits)
            })
            .collect();
        let mut refill = vec![None; coded.len()];
        let mut state = 0x130000u32;
        for (i, &(c, symbol, _, _)) in coded.iter().enumerate().rev() {
            let dist = &code.clusters[c].dist;
            let freq = u32::from(dist.freq[symbol as usize]);
            if (state >> 20) >= freq {
                refill[i] = Some(state as u16);
                state >>= 16;
            }
            state = ((state / freq) << 12) + dist.slot(symbol as usize, state % freq);
        }
        let mut w = BitWriter::new();
        w.write(32, u64::from(state));
        for (&(_, _, n, bits), refill) in coded.iter().zip(refill) {
            if let Some(word) = refill {
                w.write(16, u64::from(word));
            }
            w.write(n, u64::from(bits));
        }
        w.finish()
    }

    #[test]
    fn token_output_matches_materialized_reference() {
        let mut state = 12345u32;
        let mixed: Vec<_> = (0..20_000)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                Token::new(i % 3, state >> (i % 25 + 1))
            })
            .collect();
        for tokens in [vec![], vec![Token::new(0, 0); 4096], mixed] {
            for tune_configs in [false, true] {
                let code = EntropyCode::build(&[&tokens], 3, CodeOptions { tune_configs, ..CodeOptions::default() });
                let expected = write_tokens_reference(&code, &tokens);
                let mut w = BitWriter::new();
                code.write_tokens(&tokens, &mut w);
                assert_eq!(w.finish(), expected);
            }
        }
    }

    #[test]
    fn hybrid_uint_roundtrip() {
        for cfg in CANDIDATE_CONFIGS {
            for v in (0..5000u32).chain([u32::MAX >> 1, 123_456_789]) {
                let (tok, n, bits) = cfg.encode(v);
                // decode as in the spec
                let split = 1 << cfg.split_exp;
                let dec = if tok < split {
                    tok
                } else {
                    let nn = cfg.split_exp - (cfg.msb + cfg.lsb) + ((tok - split) >> (cfg.msb + cfg.lsb));
                    assert_eq!(nn, n);
                    let low = tok & ((1 << cfg.lsb) - 1);
                    let t = (tok >> cfg.lsb) & ((1 << cfg.msb) - 1) | (1 << cfg.msb);
                    ((((t as u64) << nn) | bits as u64) << cfg.lsb | low as u64) as u32
                };
                assert_eq!(dec, v, "{cfg:?}");
            }
        }
    }

    #[test]
    fn pack() {
        assert_eq!(pack_signed(0), 0);
        assert_eq!(pack_signed(-1), 1);
        assert_eq!(pack_signed(1), 2);
        assert_eq!(pack_signed(-2), 3);
    }
}
