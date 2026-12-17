//! Transform (AC strategy) types, their quantisation tables and coefficient
//! orders, and libjxl's block-merging search that picks them.

use super::dct::Dct;
use super::quant::dct_quant_weights;
use super::small::{self, Small};
use crate::bit_writer::unpack_f16;

/// The DCT transforms this encoder uses (numbered as in the bitstream).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Acs {
    Dct8 = 0,
    Identity = 1,
    Dct2x2 = 2,
    Dct4x4 = 3,
    Dct16 = 4,
    Dct32 = 5,
    /// 16 tall, 8 wide.
    Dct16x8 = 6,
    /// 8 tall, 16 wide.
    Dct8x16 = 7,
    Dct4x8 = 12,
    Dct8x4 = 13,
    Dct32x16 = 10,
    Dct16x32 = 11,
    Dct64 = 18,
    Dct64x32 = 19,
    Dct32x64 = 20,
}

pub const ALL: [Acs; 15] = [
    Acs::Dct8,
    Acs::Identity,
    Acs::Dct2x2,
    Acs::Dct4x4,
    Acs::Dct4x8,
    Acs::Dct8x4,
    Acs::Dct16,
    Acs::Dct32,
    Acs::Dct16x8,
    Acs::Dct8x16,
    Acs::Dct32x16,
    Acs::Dct16x32,
    Acs::Dct64,
    Acs::Dct64x32,
    Acs::Dct32x64,
];

impl Acs {
    /// Covered blocks (width, height).
    pub fn blocks(self) -> (usize, usize) {
        match self {
            Acs::Dct8 | Acs::Identity | Acs::Dct2x2 | Acs::Dct4x4 | Acs::Dct4x8 | Acs::Dct8x4 => (1, 1),
            Acs::Dct16 => (2, 2),
            Acs::Dct32 => (4, 4),
            Acs::Dct16x8 => (1, 2),
            Acs::Dct8x16 => (2, 1),
            Acs::Dct32x16 => (2, 4),
            Acs::Dct16x32 => (4, 2),
            Acs::Dct64 => (8, 8),
            Acs::Dct64x32 => (4, 8),
            Acs::Dct32x64 => (8, 4),
        }
    }

    pub fn num_blocks(self) -> usize {
        let (w, h) = self.blocks();
        w * h
    }

    pub fn order_id(self) -> usize {
        match self {
            Acs::Dct8 => 0,
            Acs::Identity | Acs::Dct2x2 | Acs::Dct4x4 | Acs::Dct4x8 | Acs::Dct8x4 => 1,
            Acs::Dct16 => 2,
            Acs::Dct32 => 3,
            Acs::Dct16x8 | Acs::Dct8x16 => 4,
            Acs::Dct32x16 | Acs::Dct16x32 => 6,
            Acs::Dct64 => 7,
            Acs::Dct64x32 | Acs::Dct32x64 => 8,
        }
    }

    /// Whether canonical (wide) coefficient coordinates are transposed in the
    /// coefficient grid.
    pub fn transposed(self) -> bool {
        let (w, h) = self.blocks();
        h >= w
    }

    /// The 8x8 transforms that are not the plain DCT.
    pub fn small(self) -> Option<Small> {
        match self {
            Acs::Identity => Some(Small::Identity),
            Acs::Dct2x2 => Some(Small::Dct2x2),
            Acs::Dct4x4 => Some(Small::Dct4x4),
            Acs::Dct4x8 => Some(Small::Dct4x8),
            Acs::Dct8x4 => Some(Small::Dct8x4),
            _ => None,
        }
    }

    fn index(self) -> usize {
        ALL.iter().position(|&a| a == self).unwrap()
    }

    fn params(self) -> [Vec<f32>; 3] {
        const SEQ_A: [f32; 7] = [-1.025, -0.78, -0.65012, -0.19041574, -0.20819396, -0.421064, -0.32733846];
        const SEQ_B: [f32; 7] =
            [-0.30419582, -0.36330363, -0.3566038, -0.34430745, -0.33699593, -0.30180866, -0.27321684];
        const SEQ_C: [f32; 7] = [-1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5];
        let common = |a: f32, b: f32, c: f32| {
            [(a, SEQ_A), (b, SEQ_B), (c, SEQ_C)].map(|(first, seq)| {
                let mut v = vec![first];
                v.extend_from_slice(&seq);
                v
            })
        };
        match self {
            Acs::Dct8 => [
                vec![3150.0, 0.0, -0.4, -0.4, -0.4, -2.0],
                vec![560.0, 0.0, -0.3, -0.3, -0.3, -0.3],
                vec![512.0, -2.0, -1.0, 0.0, -1.0, -2.0],
            ],
            Acs::Dct16 => [
                vec![8996.873, -1.3000778, -0.4942453, -0.43909377, -0.6350102, -0.9017726, -1.6162099],
                vec![3191.4836, -0.67424583, -0.80745816, -0.4492584, -0.3586544, -0.3132239, -0.37615025],
                vec![1157.504, -2.0531423, -1.4, -0.5068713, -0.4270873, -1.4856834, -4.920914],
            ],
            Acs::Dct32 => [
                vec![15718.408, -1.025, -0.98, -0.9012, -0.4, -0.48819396, -0.421064, -0.27],
                vec![
                    7305.7637,
                    -0.8041958,
                    -0.76330364,
                    -0.5566038,
                    -0.49785304,
                    -0.43699592,
                    -0.40180868,
                    -0.27321684,
                ],
                vec![3803.5317, -3.0607336, -2.041327, -2.023565, -0.54953897, -0.4, -0.4, -0.3],
            ],
            Acs::Dct16x8 | Acs::Dct8x16 => [
                vec![7240.7734, -0.7, -0.7, -0.2, -0.2, -0.2, -0.5],
                vec![1448.1547, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2],
                vec![506.85413, -1.4, -0.2, -0.5, -0.5, -1.5, -3.6],
            ],
            Acs::Dct32x16 | Acs::Dct16x32 => [
                vec![13844.971, -0.971138, -0.658, -0.42026, -0.22712, -0.2206, -0.226, -0.6],
                vec![4798.964, -0.6112531, -0.8377079, -0.7901486, -0.26927274, -0.38272768, -0.22924222, -0.20719099],
                vec![1807.2369, -1.2, -1.2, -0.7, -0.7, -0.7, -0.4, -0.5],
            ],
            Acs::Dct64 => common(23966.166, 8380.191, 4493.024),
            Acs::Dct64x32 | Acs::Dct32x64 => common(15358.898, 5597.3604, 2919.9617),
            _ => unreachable!("small transforms have their own weights"),
        }
    }
}

/// Default quantisation weights of the small 8x8 transforms, in libjxl's
/// 8x8 coefficient layout (index `y * 8 + x`).
fn small_weights(acs: Acs) -> [Vec<f32>; 3] {
    const ID: [[f32; 3]; 3] = [[280.0, 3160.0, 3160.0], [60.0, 864.0, 864.0], [18.0, 200.0, 200.0]];
    const DCT2: [[f32; 6]; 3] = [
        [3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0],
        [960.0, 640.0, 320.0, 180.0, 140.0, 120.0],
        [640.0, 320.0, 128.0, 64.0, 32.0, 16.0],
    ];
    const DCT4: [[f32; 4]; 3] = [[2200.0, 0.0, 0.0, 0.0], [392.0, 0.0, 0.0, 0.0], [112.0, -0.25, -0.25, -0.5]];
    const DCT4X8: [[f32; 4]; 3] = [
        [2198.0506, -0.962_696_2, -0.761_942_5, -0.655_114_07],
        [764.365_5, -0.926_302, -0.967_523, -0.278_452_9],
        [527.107_55, -1.459_438_6, -1.450_082_1, -1.584_372_3],
    ];
    std::array::from_fn(|c| {
        let mut w = vec![0f32; 64];
        match acs {
            Acs::Identity => {
                w.fill(ID[c][0]);
                w[1] = ID[c][1];
                w[8] = ID[c][1];
                w[9] = ID[c][2];
            }
            Acs::Dct2x2 => {
                let p = &DCT2[c];
                w[0] = 2989.0; // LF slot; only used by the search's cost estimate
                w[1] = p[0];
                w[8] = p[0];
                w[9] = p[1];
                for y in 0..2 {
                    for x in 0..2 {
                        w[y * 8 + x + 2] = p[2];
                        w[(y + 2) * 8 + x] = p[2];
                        w[(y + 2) * 8 + x + 2] = p[3];
                    }
                }
                for y in 0..4 {
                    for x in 0..4 {
                        w[y * 8 + x + 4] = p[4];
                        w[(y + 4) * 8 + x] = p[4];
                        w[(y + 4) * 8 + x + 4] = p[5];
                    }
                }
            }
            Acs::Dct4x4 => {
                let w4 = dct_quant_weights(&DCT4[c], 4, 4);
                for y in 0..8 {
                    for x in 0..8 {
                        w[y * 8 + x] = w4[(y / 2) * 4 + x / 2];
                    }
                }
            }
            Acs::Dct4x8 | Acs::Dct8x4 => {
                let w4 = dct_quant_weights(&DCT4X8[c], 8, 4);
                for y in 0..8 {
                    for x in 0..8 {
                        w[y * 8 + x] = w4[(y / 2) * 8 + x];
                    }
                }
            }
            _ => unreachable!(),
        }
        w
    })
}

/// Forward transform of the varblock at `src` into `out` (the layout the
/// quantiser and tokeniser expect for `acs`).
pub fn forward_block(dct: &Dct, acs: Acs, src: &[f32], stride: usize, out: &mut [f32]) {
    match acs.small() {
        Some(k) => small::forward(k, src, stride, out),
        None => {
            let t = acs.blocks();
            dct.forward(src, stride, t.0 * 8, t.1 * 8, out)
        }
    }
}

/// Inverse of `forward_block` (`w` is the varblock width in pixels).
pub fn inverse_block(dct: &Dct, acs: Acs, coeffs: &[f32], out: &mut [f32]) {
    let (bw, bh) = acs.blocks();
    match acs.small() {
        Some(k) => small::inverse(k, coeffs, out, 8),
        None => dct.inverse(coeffs, bw * 8, bh * 8, out),
    }
}

/// Natural coefficient order for a canonical (wide) block of `bw` x `bh`
/// pixels, as canonical (x, y) positions; the LLF coefficients come first.
fn natural_order(bw: usize, bh: usize) -> Vec<(u8, u8)> {
    let y_scale = bw / bh;
    let (lbw, lbh) = (bw / 8, bh / 8);
    let mut out = Vec::with_capacity(bw * bh);
    for idx in 0..lbw * lbh {
        out.push(((idx % lbw) as u8, (idx / lbw) as u8));
    }
    for dist in 1..2 * bw {
        let margin = dist.saturating_sub(bw);
        for order in margin..dist - margin {
            let (x, y) = if dist % 2 == 1 { (order, dist - 1 - order) } else { (dist - 1 - order, order) };
            if x < lbw && y < lbw {
                continue;
            }
            if y % y_scale != 0 {
                continue;
            }
            out.push((x as u8, (y / y_scale) as u8));
        }
    }
    out
}

/// Per-transform tables in grid layout (`w` px wide, x horizontal).
pub struct TransformTables {
    pub w: usize,
    pub h: usize,
    /// Quantisation weights (reciprocal of the dequantisation factors).
    pub weights: [Vec<f32>; 3],
    /// Reciprocals of `weights`, for the block-size search.
    pub inv_weights: [Vec<f32>; 3],
    /// Coefficient order as grid indices `y * w + x`.
    pub order: Vec<u16>,
}

pub struct Tables {
    t: Vec<TransformTables>,
}

impl Tables {
    pub fn new() -> Self {
        let t = ALL
            .iter()
            .map(|&acs| {
                let (bw, bh) = acs.blocks();
                let (w, h) = (bw * 8, bh * 8);
                if acs.small().is_some() {
                    let weights = small_weights(acs);
                    // libjxl indexes the order as `y * 8 + x`.
                    let order = natural_order(8, 8)
                        .into_iter()
                        .map(|(ox, oy)| (oy as usize * 8 + ox as usize) as u16)
                        .collect();
                    let inv_weights = weights.clone().map(|g| g.iter().map(|&w| 1.0 / w).collect());
                    return TransformTables { w, h, weights, inv_weights, order };
                }
                let (cw, ch) = (w.max(h), w.min(h));
                let tr = acs.transposed();
                let params = acs.params();
                let weights = params.map(|p| {
                    let canon = dct_quant_weights(&p, cw, ch);
                    let mut g = vec![0f32; w * h];
                    for y in 0..h {
                        for x in 0..w {
                            let (cx, cy) = if tr { (y, x) } else { (x, y) };
                            g[y * w + x] = canon[cy * cw + cx];
                        }
                    }
                    g
                });
                let order = natural_order(cw, ch)
                    .into_iter()
                    .map(|(ox, oy)| {
                        let (x, y) = if tr { (oy as usize, ox as usize) } else { (ox as usize, oy as usize) };
                        (y * w + x) as u16
                    })
                    .collect();
                let inv_weights = weights.clone().map(|g| g.iter().map(|&w| 1.0 / w).collect());
                TransformTables { w, h, weights, inv_weights, order }
            })
            .collect();
        Tables { t }
    }

    pub fn get(&self, acs: Acs) -> &TransformTables {
        &self.t[acs.index()]
    }
}

/// libjxl's scaling between a varblock's lowest frequencies and the DCT of
/// its 8x8 block means.
const SCALE_F: [f32; 32] = [
    1.0000000000000000,
    0.9996047255830407,
    0.9984194528776054,
    0.9964458326264695,
    0.9936866130906366,
    0.9901456355893141,
    0.9858278282666936,
    0.9807391980963174,
    0.9748868211368796,
    0.9682788310563117,
    0.9609244059440204,
    0.9528337534340876,
    0.9440180941651672,
    0.9344896436056892,
    0.9242615922757944,
    0.9133480844001980,
    0.9017641950288744,
    0.8895259056651056,
    0.8766500784429904,
    0.8631544288990163,
    0.8490574973847023,
    0.8343786191696513,
    0.8191378932865928,
    0.8033561501721485,
    0.7870549181591013,
    0.7702563888779096,
    0.7529833816270532,
    0.7352593067735488,
    0.7171081282466044,
    0.6985543251889097,
    0.6796228528314652,
    0.6603391026591464,
];

/// LF (block mean) values of a varblock from its coefficients: what the
/// decoder turns back into the lowest frequencies. Returns bw*bh values in
/// raster order.
pub fn lf_from_llf(dct: &Dct, coeffs: &[f32], acs: Acs, out: &mut [f32]) {
    let (bw, bh) = acs.blocks();
    let w = bw * 8;
    if bw * bh == 1 {
        out[0] = coeffs[0];
        return;
    }
    let (lw, lh) = (bw.trailing_zeros() as usize, bh.trailing_zeros() as usize);
    let mut d = [0f32; 64];
    for y in 0..bh {
        for x in 0..bw {
            d[y * bw + x] = coeffs[y * w + x] * SCALE_F[y << (5 - lh)] * SCALE_F[x << (5 - lw)];
        }
    }
    dct.inverse(&d[..bw * bh], bw, bh, &mut out[..bw * bh]);
}

// ---------------------------------------------------------------------------
// Transform selection

/// Inputs of the search, all in block or pixel units of the padded image.
pub struct SearchInput<'a> {
    pub planes: [&'a [f32]; 3],
    pub stride: usize,
    pub bw: usize,
    pub bh: usize,
    /// Initial quantisation field per block.
    pub quant: &'a [f32],
    /// Blurred per-pixel masking (f16-packed).
    pub mask1x1: &'a [u16],
    /// Chroma-from-luma factors for X and B (Y is 0).
    pub cmap: [f32; 3],
    pub distance: f32,
    pub effort: u32,
}

struct Config {
    info_loss_mul: f32,
    zeros_mul: f32,
    cost_delta: f32,
}

/// Chosen transform per block: the transform and the origin of its varblock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAcs {
    pub acs: Acs,
    pub ox: u32,
    pub oy: u32,
}

pub struct Search<'a> {
    inp: &'a SearchInput<'a>,
    tables: &'a Tables,
    dct: &'a Dct,
    cfg: Config,
    /// Whether the small 8x8 transforms are tried.
    small: bool,
    check_flat: bool,
    /// Estimates already paid for while probing small transforms. Read-only
    /// during the parallel tile search; no scratch buffers are retained.
    probe_cache: Vec<((usize, usize), EstimateCache)>,
    #[cfg(test)]
    disable_pruning: bool,
}

type EstimateCache = [[f32; 64]; ALL.len()];

fn ceil_log2(x: usize) -> usize {
    x.next_power_of_two().trailing_zeros() as usize
}

const SCRATCH_LEN: usize = 8 * 4096;
/// Tiles sampled when deciding whether the small transforms are worth trying.
const PROBE_TILES: usize = 12;

thread_local! {
    /// Per-thread estimate scratch, reused across tiles (it is fully
    /// overwritten before being read, so it never needs clearing).
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A tile of up to 8x8 blocks being decided.
struct Tile {
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    acs: [Acs; 64],
    /// Origin of the covering varblock, tile-relative.
    origin: [(u8, u8); 64],
    entropy: [f32; 64],
    priority: [u8; 64],
    /// Memoised estimates per (transform, tile position).
    cache: EstimateCache,
    scratch: Vec<f32>,
    /// Blocks whose pixels are constant in every plane, and that constant.
    flat: [bool; 64],
    flat_val: [[f32; 3]; 64],
}

impl Tile {
    fn set(&mut self, cx: usize, cy: usize, acs: Acs) {
        let (w, h) = acs.blocks();
        for y in cy..cy + h {
            for x in cx..cx + w {
                self.acs[y * 8 + x] = acs;
                self.origin[y * 8 + x] = (cx as u8, cy as u8);
            }
        }
    }

    fn is_first(&self, x: usize, y: usize) -> bool {
        self.origin[y * 8 + x] == (x as u8, y as u8)
    }

    /// Does a varblock cross the horizontal line at row `y` between x0..x1?
    fn crosses_h(&self, x0: usize, y: usize, x1: usize) -> bool {
        if y >= self.h || y == 0 {
            return false;
        }
        (x0..x1.min(self.w)).any(|x| (self.origin[y * 8 + x].1 as usize) < y)
    }

    /// Does a varblock cross the vertical line at column `x` between y0..y1?
    fn crosses_v(&self, x: usize, y0: usize, y1: usize) -> bool {
        if x >= self.w || x == 0 {
            return false;
        }
        (y0..y1.min(self.h)).any(|y| (self.origin[y * 8 + x].0 as usize) < x)
    }

    /// Is the n x n block region at (cx, cy) one constant colour?
    fn region_flat(&self, cx: usize, cy: usize, n: usize) -> bool {
        if cx + n > self.w || cy + n > self.h {
            return false;
        }
        let v0 = self.flat_val[cy * 8 + cx];
        (cy..cy + n).all(|y| (cx..cx + n).all(|x| self.flat[y * 8 + x] && self.flat_val[y * 8 + x] == v0))
    }

    fn set_entropy(&mut self, cx: usize, cy: usize, acs: Acs, e: f32) {
        let (w, h) = acs.blocks();
        for y in cy..cy + h {
            for x in cx..cx + w {
                self.entropy[y * 8 + x] = 0.0;
            }
        }
        self.entropy[cy * 8 + cx] = e;
    }
}

/// Quantisation stage of `estimate` for one channel: writes the scaled
/// rounding error to `e` and returns the number of non-zero quantised
/// values and the lane-ordered sum of their square roots.
#[allow(clippy::too_many_arguments)]
fn quant_stage(
    simd: bool,
    c0: &[f32],
    c1: &[f32],
    k: f32,
    wt: &[f32],
    iw: &[f32],
    quant: f32,
    e: &mut [f32],
) -> (u32, f32) {
    let n = c0.len();
    assert!(n.is_multiple_of(8) && c1.len() == n && wt.len() == n && iw.len() == n && e.len() == n);
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: AVX2 support was detected at runtime; lengths checked above.
        return unsafe { quant_stage_avx2(c0, c1, k, wt, iw, quant, e) };
    }
    #[cfg(target_arch = "aarch64")]
    if simd {
        // SAFETY: NEON is part of the aarch64 baseline; lengths checked above.
        return unsafe { quant_stage_neon(c0, c1, k, wt, iw, quant, e) };
    }
    let _ = simd;
    let (mut nz, mut acc) = (0u32, [0f32; 8]);
    for i in 0..n {
        let v = (c0[i] - k * c1[i]) * wt[i] * quant;
        let r = v.round_ties_even();
        e[i] = (v - r) * iw[i];
        let q = r.abs();
        acc[i % 8] += q.sqrt();
        nz += u32::from(q != 0.0);
    }
    (nz, reduce8(&acc))
}

fn reduce8(a: &[f32; 8]) -> f32 {
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quant_stage_avx2(
    c0: &[f32],
    c1: &[f32],
    k: f32,
    wt: &[f32],
    iw: &[f32],
    quant: f32,
    e: &mut [f32],
) -> (u32, f32) {
    use std::arch::x86_64::*;
    let n = c0.len();
    let (kv, qv) = (_mm256_set1_ps(k), _mm256_set1_ps(quant));
    let (zero, absmask) = (_mm256_setzero_ps(), _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)));
    let (mut acc, mut nzv) = (zero, _mm256_setzero_si256());
    let mut i = 0;
    while i < n {
        // SAFETY: i + 8 <= n and every slice has n elements.
        unsafe {
            let a = _mm256_loadu_ps(c0.as_ptr().add(i));
            let b = _mm256_loadu_ps(c1.as_ptr().add(i));
            let w = _mm256_loadu_ps(wt.as_ptr().add(i));
            let iwv = _mm256_loadu_ps(iw.as_ptr().add(i));
            let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_fnmadd_ps(kv, b, a), w), qv);
            let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
            _mm256_storeu_ps(e.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_sub_ps(v, r), iwv));
            let q = _mm256_and_ps(r, absmask);
            acc = _mm256_add_ps(acc, _mm256_sqrt_ps(q));
            // The compare mask is all ones (-1) where q != 0.
            let m = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_NEQ_OQ>(q, zero));
            nzv = _mm256_sub_epi32(nzv, m);
        }
        i += 8;
    }
    let mut lanes = [0f32; 8];
    let mut nzs = [0i32; 8];
    // SAFETY: both arrays hold eight 32-bit lanes.
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        _mm256_storeu_si256(nzs.as_mut_ptr().cast(), nzv);
    }
    (nzs.iter().sum::<i32>() as u32, reduce8(&lanes))
}

/// NEON twin of `quant_stage_avx2`: two 4-lane accumulators stand in for the
/// eight lanes, so the lane-ordered sum is identical.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quant_stage_neon(
    c0: &[f32],
    c1: &[f32],
    k: f32,
    wt: &[f32],
    iw: &[f32],
    quant: f32,
    e: &mut [f32],
) -> (u32, f32) {
    use std::arch::aarch64::*;
    let n = c0.len();
    let (kv, qv) = (vdupq_n_f32(k), vdupq_n_f32(quant));
    let zero = vdupq_n_f32(0.0);
    let mut acc = [zero; 2];
    let mut nzv = [vdupq_n_u32(0); 2];
    let mut i = 0;
    while i < n {
        for h in 0..2 {
            let o = i + 4 * h;
            // SAFETY: i + 8 <= n and every slice has n elements.
            unsafe {
                let a = vld1q_f32(c0.as_ptr().add(o));
                let b = vld1q_f32(c1.as_ptr().add(o));
                let w = vld1q_f32(wt.as_ptr().add(o));
                let iwv = vld1q_f32(iw.as_ptr().add(o));
                let v = vmulq_f32(vmulq_f32(vsubq_f32(a, vmulq_f32(kv, b)), w), qv);
                let r = vrndnq_f32(v);
                vst1q_f32(e.as_mut_ptr().add(o), vmulq_f32(vsubq_f32(v, r), iwv));
                let q = vabsq_f32(r);
                acc[h] = vaddq_f32(acc[h], vsqrtq_f32(q));
                // The compare mask is all ones where q != 0; shift it down to 1.
                let m = vmvnq_u32(vceqq_f32(q, zero));
                nzv[h] = vaddq_u32(nzv[h], vshrq_n_u32::<31>(m));
            }
        }
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: the array holds eight f32 lanes.
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
    }
    let nz = vaddvq_u32(nzv[0]) + vaddvq_u32(nzv[1]);
    (nz, reduce8(&lanes))
}

/// Sum of eighth powers of `(mask + off) * pix` over one row (width a
/// multiple of 8), accumulated in f32 lanes.
fn loss_row(simd: bool, mrow: &[f32], prow: &[f32], off: f32) -> f64 {
    assert!(mrow.len().is_multiple_of(8) && prow.len() == mrow.len());
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: AVX2+FMA support was detected at runtime; lengths checked above.
        return unsafe { loss_row_avx2(mrow, prow, off) };
    }
    #[cfg(target_arch = "aarch64")]
    if simd {
        // SAFETY: NEON is part of the aarch64 baseline; lengths checked above.
        return unsafe { loss_row_neon(mrow, prow, off) };
    }
    let _ = simd;
    let mut lacc = [0f32; 8];
    for (i, (&m, &p)) in mrow.iter().zip(prow).enumerate() {
        let e = (m + off) * p;
        let e2 = e * e;
        let e4 = e2 * e2;
        lacc[i % 8] += e4 * e4;
    }
    f64::from(reduce8(&lacc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn loss_row_avx2(mrow: &[f32], prow: &[f32], off: f32) -> f64 {
    use std::arch::x86_64::*;
    let ov = _mm256_set1_ps(off);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < mrow.len() {
        // SAFETY: i + 8 <= len for both slices.
        unsafe {
            let m = _mm256_loadu_ps(mrow.as_ptr().add(i));
            let p = _mm256_loadu_ps(prow.as_ptr().add(i));
            let e = _mm256_mul_ps(_mm256_add_ps(m, ov), p);
            let e2 = _mm256_mul_ps(e, e);
            let e4 = _mm256_mul_ps(e2, e2);
            acc = _mm256_fmadd_ps(e4, e4, acc);
        }
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: the array holds eight f32 lanes.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    f64::from(reduce8(&lanes))
}

/// NEON twin of `loss_row_avx2` (same eight-lane accumulation order).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn loss_row_neon(mrow: &[f32], prow: &[f32], off: f32) -> f64 {
    use std::arch::aarch64::*;
    let ov = vdupq_n_f32(off);
    let mut acc = [vdupq_n_f32(0.0); 2];
    let mut i = 0;
    while i < mrow.len() {
        for h in 0..2 {
            let o = i + 4 * h;
            // SAFETY: i + 8 <= len for both slices.
            unsafe {
                let m = vld1q_f32(mrow.as_ptr().add(o));
                let p = vld1q_f32(prow.as_ptr().add(o));
                let e = vmulq_f32(vaddq_f32(m, ov), p);
                let e2 = vmulq_f32(e, e);
                let e4 = vmulq_f32(e2, e2);
                acc[h] = vaddq_f32(acc[h], vmulq_f32(e4, e4));
            }
        }
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: the array holds eight f32 lanes.
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), acc[0]);
        vst1q_f32(lanes.as_mut_ptr().add(4), acc[1]);
    }
    f64::from(reduce8(&lanes))
}

impl<'a> Search<'a> {
    pub fn new(inp: &'a SearchInput<'a>, tables: &'a Tables, dct: &'a Dct) -> Self {
        let ratio = (inp.distance + 0.137_317_43) / (1.0 + 0.137_317_43);
        let cfg = Config {
            info_loss_mul: 1.2 * ratio.powf(0.336_778_07),
            zeros_mul: 9.308_906 * ratio.powf(0.509_909_27),
            cost_delta: 10.833_273 * ratio.powf(0.367_029_4),
        };
        Search {
            inp,
            tables,
            dct,
            cfg,
            small: false,
            check_flat: std::env::var_os("MINI_NO_FLAT").is_none(),
            probe_cache: Vec::new(),
            #[cfg(test)]
            disable_pruning: false,
        }
    }

    /// Turn the small 8x8 transforms on or off.
    pub fn set_small(&mut self, on: bool) {
        self.small = on;
    }

    /// Relative estimated gain of trying the small 8x8 transforms, measured
    /// on a sample of tiles: `(sum DCT8 - sum best) / sum DCT8`.
    pub fn probe_small(&mut self, threads: usize) -> f32 {
        self.probe_cache.clear();
        let inp = self.inp;
        let (tx, ty) = (inp.bw.div_ceil(8), inp.bh.div_ceil(8));
        let step = (tx * ty / PROBE_TILES).max(1);
        let sampled: Vec<usize> = (0..tx * ty).step_by(step).collect();
        let results = crate::parallel::par_map(sampled.len(), threads, |i| {
            let t = sampled[i];
            let (bx, by) = ((t % tx) * 8, (t / tx) * 8);
            let mut tile = self.new_tile(bx, by);
            let (b, e) = self.select_8x8(&mut tile, true);
            let cache = tile.cache;
            self.release_tile(tile);
            ((bx, by), cache, b, e)
        });
        // Preserve the serial reduction order, independently of thread count.
        let (mut base, mut best) = (0f64, 0f64);
        for (origin, cache, b, e) in results {
            base += f64::from(b);
            best += f64::from(e);
            self.probe_cache.push((origin, cache));
        }
        if base > 0.0 { ((base - best) / base) as f32 } else { 0.0 }
    }

    fn new_tile(&self, bx: usize, by: usize) -> Tile {
        let inp = self.inp;
        let mut tile = Tile {
            bx,
            by,
            w: (inp.bw - bx).min(8),
            h: (inp.bh - by).min(8),
            acs: [Acs::Dct8; 64],
            origin: std::array::from_fn(|i| ((i % 8) as u8, (i / 8) as u8)),
            entropy: [0.0; 64],
            priority: [0; 64],
            cache: self
                .probe_cache
                .iter()
                .find(|(origin, _)| *origin == (bx, by))
                .map(|(_, cache)| *cache)
                .unwrap_or([[f32::NAN; 64]; ALL.len()]),
            scratch: SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut())),
            flat: [false; 64],
            flat_val: [[0.0; 3]; 64],
        };
        if self.check_flat {
            self.find_flat(&mut tile);
        }
        if tile.scratch.len() < SCRATCH_LEN {
            tile.scratch = vec![0f32; SCRATCH_LEN];
        }
        tile
    }

    fn release_tile(&self, mut tile: Tile) {
        SCRATCH.with(|c| *c.borrow_mut() = std::mem::take(&mut tile.scratch));
    }

    /// libjxl's EstimateEntropy: coefficient cost plus masked distortion.
    fn estimate(&self, acs: Acs, bx: usize, by: usize, entropy_mul: f32, limit: f32, scratch: &mut [f32]) -> f32 {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.dct.has_simd() {
            // SAFETY: AVX2 support was detected at runtime.
            return unsafe { self.estimate_simd(acs, bx, by, entropy_mul, limit, scratch) };
        }
        self.estimate_impl(acs, bx, by, entropy_mul, limit, scratch)
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    unsafe fn estimate_simd(
        &self,
        acs: Acs,
        bx: usize,
        by: usize,
        entropy_mul: f32,
        limit: f32,
        scratch: &mut [f32],
    ) -> f32 {
        self.estimate_impl(acs, bx, by, entropy_mul, limit, scratch)
    }

    #[inline(always)]
    fn estimate_impl(&self, acs: Acs, bx: usize, by: usize, entropy_mul: f32, limit: f32, scratch: &mut [f32]) -> f32 {
        let inp = self.inp;
        let t = self.tables.get(acs);
        let (nbx, nby) = acs.blocks();
        let nb = nbx * nby;
        let n = t.w * t.h;
        let quant = match nb {
            1 => inp.quant[by * inp.bw + bx],
            2 => {
                let (x2, y2) = if nby == 2 { (bx, by + 1) } else { (bx + 1, by) };
                inp.quant[by * inp.bw + bx].max(inp.quant[y2 * inp.bw + x2])
            }
            _ => {
                let mut s = 0f64;
                for iy in 0..nby {
                    for ix in 0..nbx {
                        let q = f64::from(inp.quant[(by + iy) * inp.bw + bx + ix]);
                        let q2 = q * q;
                        let q4 = q2 * q2;
                        let q8 = q4 * q4;
                        s += q8 * q8;
                    }
                }
                (s / nb as f64).sqrt().sqrt().sqrt().sqrt() as f32
            }
        };
        let origin = by * 8 * inp.stride + bx * 8;
        let (coeffs, rest) = scratch.split_at_mut(3 * 4096);
        let (err, rest) = rest.split_at_mut(3 * 4096);
        let pix = &mut rest[..4096];
        // `scratch` was split into exactly three 4096-element planes each.
        let [c0, c1, c2] = coeffs.as_chunks_mut::<4096>().0 else { unreachable!() };
        let coeffs: [&mut [f32]; 3] = [c0, c1, c2];
        let [e0, e1, e2] = err.as_chunks_mut::<4096>().0 else { unreachable!() };
        let err: [&mut [f32]; 3] = [e0, e1, e2];
        // Phase 1: entropy of every channel, Y first. Each channel's cost is
        // non-negative, so the candidate is dropped as soon as the partial
        // sum cannot beat the incumbent -- before any inverse DCT.
        // X needs Y's coefficients (k = cmap[0]); B is transformed last.
        let mut entropy = 0f32;
        for c in [1, 0, 2] {
            forward_block(self.dct, acs, &inp.planes[c][origin..], inp.stride, coeffs[c]);
            let k = inp.cmap[c];
            let (wt, iw) = (&t.weights[c][..n], &t.inv_weights[c][..n]);
            let (c0, c1) = (&coeffs[c][..n], &coeffs[1][..n]);
            let e = &mut err[c][..n];
            let (nz, sum_sqrt) = quant_stage(self.dct.has_simd(), &c0[..n], &c1[..n], k, &wt[..n], &iw[..n], quant, e);
            let nbits = ceil_log2(nz as usize + 1) + 1;
            let mut ec = self.cfg.cost_delta * sum_sqrt;
            ec += self.cfg.zeros_mul * (ceil_log2(nbits + 17) + nbits) as f32;
            if c == 0 && nb >= 2 {
                ec *= 1.0 + (nb as f32 / 8.0).min(3.0);
            }
            entropy += ec;
            if entropy * entropy_mul >= limit {
                return f32::INFINITY;
            }
        }
        // Phase 2: pixel-domain distortion with per-channel early pruning.
        let entropy_term = entropy * entropy_mul;
        let size = (nb * 64) as f64;
        let max_loss = if limit.is_finite() {
            let rem = f64::from(limit - entropy_term);
            if rem <= 0.0 {
                return f32::INFINITY;
            }
            let target = rem * f64::from(quant) / (f64::from(self.cfg.info_loss_mul) * size);
            let t2 = target * target;
            let t4 = t2 * t2;
            t4 * t4 * size * (1.0 + 1e-6)
        } else {
            f64::INFINITY
        };
        let mut loss = 0f64;
        let mut mrow_buf = [0f32; 64];
        const MASK_OFFSET: [f32; 3] = [12.0, 0.0, 4.0];
        const CHANNEL_MUL: [f64; 3] = [27_984_208.0, 1.0, 1.266_770_081_387_4]; // 8.2^8, 1, 1.03^8
        for c in 0..3 {
            inverse_block(self.dct, acs, &err[c][..n], pix);
            let off = MASK_OFFSET[c];
            let mut lossc = 0f64;
            let mrow = &mut mrow_buf[..t.w];
            for y in 0..t.h {
                let raw = &inp.mask1x1[(by * 8 + y) * inp.stride + bx * 8..][..t.w];
                for (dst, &src) in mrow.iter_mut().zip(raw) {
                    *dst = unpack_f16(src);
                }
                lossc += loss_row(self.dct.has_simd(), mrow, &pix[y * t.w..(y + 1) * t.w], off);
            }
            loss += lossc * CHANNEL_MUL[c];
            if c == 0 && nb >= 2 {
                let w = 1.0 + (nb as f32 / 8.0).min(3.0);
                loss *= f64::from(w);
            }
            if c < 2 && loss >= max_loss {
                return f32::INFINITY;
            }
        }
        let loss_scalar = ((loss / size).sqrt().sqrt().sqrt() * size / f64::from(quant)) as f32;
        entropy_term + self.cfg.info_loss_mul * loss_scalar
    }

    /// `estimate` for a tile-relative position, memoised.
    fn est(&self, tile: &mut Tile, acs: Acs, cx: usize, cy: usize, mul: f32) -> f32 {
        self.est_bounded(tile, acs, cx, cy, mul, f32::INFINITY)
    }

    fn est_bounded(&self, tile: &mut Tile, acs: Acs, cx: usize, cy: usize, mul: f32, limit: f32) -> f32 {
        #[cfg(test)]
        let limit = if self.disable_pruning { f32::INFINITY } else { limit };
        let slot = &mut tile.cache[acs.index()][cy * 8 + cx];
        if !slot.is_nan() {
            return *slot;
        }
        let cost = self.estimate(acs, tile.bx + cx, tile.by + cy, mul, limit, &mut tile.scratch);
        // A rejected estimate is only a bound, not a reusable exact cost:
        // a later comparison may have a larger incumbent.
        if cost.is_finite() {
            *slot = cost;
        }
        cost
    }

    /// libjxl's FindBestFirstLevelDivisionForSquare.
    fn divide_square(&self, tile: &mut Tile, blocks: usize, cx: usize, cy: usize, mul_split: f32, mul_square: f32) {
        let half = blocks / 2;
        let (vsplit, hsplit, square) = match blocks {
            2 => (Acs::Dct16x8, Acs::Dct8x16, Acs::Dct16),
            4 => (Acs::Dct32x16, Acs::Dct16x32, Acs::Dct32),
            _ => (Acs::Dct64x32, Acs::Dct32x64, Acs::Dct64),
        };
        if tile.crosses_h(cx, cy, cx + blocks)
            || tile.crosses_h(cx, cy + blocks, cx + blocks)
            || tile.crosses_v(cx, cy, cy + blocks)
            || tile.crosses_v(cx + blocks, cy, cy + blocks)
        {
            return;
        }
        if tile.region_flat(cx, cy, blocks) {
            let e = self.est(tile, square, cx, cy, mul_square);
            tile.set(cx, cy, square);
            tile.set_entropy(cx, cy, square, e);
            return;
        }
        let allow_v = !tile.crosses_v(cx + half, cy, cy + blocks);
        let allow_h = !tile.crosses_h(cx, cy + half, cx + blocks);
        let mut q = [[0f32; 2]; 2];
        for dy in 0..blocks {
            for dx in 0..blocks {
                q[dy / half][dx / half] += tile.entropy[(cy + dy) * 8 + cx + dx];
            }
        }
        let max = f32::MAX;
        let (mut v_left, mut v_right, mut h_top, mut h_bottom) = (max, max, max, max);
        if allow_v {
            if tile.acs[cy * 8 + cx] != vsplit {
                v_left = self.est_bounded(tile, vsplit, cx, cy, mul_split, q[0][0] + q[1][0]);
            }
            if tile.acs[cy * 8 + cx + half] != vsplit {
                v_right = self.est_bounded(tile, vsplit, cx + half, cy, mul_split, q[0][1] + q[1][1]);
            }
        }
        if allow_h {
            if tile.acs[cy * 8 + cx] != hsplit {
                h_top = self.est_bounded(tile, hsplit, cx, cy, mul_split, q[0][0] + q[0][1]);
            }
            if tile.acs[(cy + half) * 8 + cx] != hsplit {
                h_bottom = self.est_bounded(tile, hsplit, cx, cy + half, mul_split, q[1][0] + q[1][1]);
            }
        }
        let cost_v = v_left.min(q[0][0] + q[1][0]) + v_right.min(q[0][1] + q[1][1]);
        let cost_h = h_top.min(q[0][0] + q[0][1]) + h_bottom.min(q[1][0] + q[1][1]);
        let e_square = self.est_bounded(tile, square, cx, cy, mul_square, cost_v.min(cost_h));
        if e_square < cost_v && e_square < cost_h {
            tile.set(cx, cy, square);
            tile.set_entropy(cx, cy, square, e_square);
        } else if cost_v < cost_h {
            if v_left < q[0][0] + q[1][0] {
                tile.set(cx, cy, vsplit);
                tile.set_entropy(cx, cy, vsplit, v_left);
            }
            if v_right < q[0][1] + q[1][1] {
                tile.set(cx + half, cy, vsplit);
                tile.set_entropy(cx + half, cy, vsplit, v_right);
            }
        } else {
            if h_top < q[0][0] + q[0][1] {
                tile.set(cx, cy, hsplit);
                tile.set_entropy(cx, cy, hsplit, h_top);
            }
            if h_bottom < q[1][0] + q[1][1] {
                tile.set(cx, cy + half, hsplit);
                tile.set_entropy(cx, cy + half, hsplit, h_bottom);
            }
        }
    }

    /// libjxl's TryMergeAcs (for tile borders where a square does not fit).
    fn try_merge(&self, tile: &mut Tile, acs: Acs, cx: usize, cy: usize, mul: f32, priority: u8) {
        let (w, h) = acs.blocks();
        let mut current = 0f32;
        for y in cy..cy + h {
            for x in cx..cx + w {
                // Every covered cell must still be a block of its own: the
                // edge loops only test the first cell, so a cell that belongs
                // to a block chosen earlier (e.g. the second half of a 16x8
                // pair in the same 2x2 square) would end up in two varblocks.
                if tile.priority[y * 8 + x] >= priority || !tile.is_first(x, y) {
                    return;
                }
                current += tile.entropy[y * 8 + x];
            }
        }
        let cand = self.est_bounded(tile, acs, cx, cy, mul, current);
        if cand >= current {
            return;
        }
        for y in cy..cy + h {
            for x in cx..cx + w {
                tile.entropy[y * 8 + x] = 0.0;
                tile.priority[y * 8 + x] = priority;
            }
        }
        tile.set(cx, cy, acs);
        tile.entropy[cy * 8 + cx] = cand;
    }

    /// libjxl's FindBest8x8Transform for every block of the tile. Returns the
    /// summed estimate of plain DCT8 and of the chosen transforms.
    fn select_8x8(&self, tile: &mut Tile, small: bool) -> (f32, f32) {
        let inp = self.inp;
        let d = inp.distance;
        let mul8 = 1.0 - 0.4 / (d + 1.4);
        // libjxl's FindBest8x8Transform: (transform, entropy multiplier,
        // lowest effort that tries it). Multipliers are relative to DCT8's 0.8.
        const TRY8: [(Acs, f32, u32); 6] = [
            (Acs::Dct8, 0.8, 0),
            (Acs::Dct4x4, 1.08, 5),
            (Acs::Dct2x2, 0.95, 5),
            (Acs::Dct4x8, 0.859_316_4, 6),
            (Acs::Dct8x4, 0.859_316_4, 6),
            (Acs::Identity, 1.042_754_2, 5),
        ];
        let (mut sum_base, mut sum_best) = (0f32, 0f32);
        for y in 0..tile.h {
            for x in 0..tile.w {
                let mut best = (f32::MAX, Acs::Dct8);
                let flat = tile.flat[y * 8 + x];
                for &(acs, m, min_effort) in &TRY8 {
                    if inp.effort < min_effort || (acs != Acs::Dct8 && (!small || flat)) {
                        continue;
                    }
                    let mut mul = m / TRY8[0].1;
                    // libjxl also favours Identity at high quality; with
                    // SSIMULACRA2 as the yardstick that only cost size, so
                    // only DCT2x2 gets the bonus.
                    if acs == Acs::Dct2x2 && d < 5.0 {
                        mul -= 0.4 * ((5.0 - d) / 5.0).powi(2);
                    }
                    if !matches!(acs, Acs::Dct8 | Acs::Dct2x2 | Acs::Identity) && d > 4.0 {
                        let k = if d < 12.0 { 8.0 / (d - 4.0) } else { 1.0 };
                        mul += 0.5 * k;
                    }
                    let e = self.est_bounded(tile, acs, x, y, mul, best.0);
                    if e < best.0 {
                        best = (e, acs);
                    }
                }
                sum_base += self.est(tile, Acs::Dct8, x, y, 1.0);
                sum_best += best.0;
                tile.set(x, y, best.1);
                tile.entropy[y * 8 + x] = best.0 * mul8;
            }
        }
        (sum_base, sum_best)
    }

    fn find_flat(&self, tile: &mut Tile) {
        let inp = self.inp;
        for y in 0..tile.h {
            for x in 0..tile.w {
                let o = (tile.by + y) * 8 * inp.stride + (tile.bx + x) * 8;
                let mut val = [0f32; 3];
                let mut flat = true;
                for c in 0..3 {
                    let p = inp.planes[c];
                    let first = p[o];
                    val[c] = first;
                    for r in 0..8 {
                        if p[o + r * inp.stride..][..8].iter().any(|&v| v != first) {
                            flat = false;
                            break;
                        }
                    }
                    if !flat {
                        break;
                    }
                }
                tile.flat[y * 8 + x] = flat;
                tile.flat_val[y * 8 + x] = val;
            }
        }
    }

    /// Decide the transforms of the 8x8-block tile at (bx, by); `out` is
    /// tile-local with row stride `out_stride`, origins are absolute.
    pub fn tile(&self, bx: usize, by: usize, out: &mut [BlockAcs], out_stride: usize) {
        let mut tile = self.new_tile(bx, by);
        let (w, h) = (tile.w, tile.h);
        let inp = self.inp;
        if tile.region_flat(0, 0, 8) {
            // A constant 64x64 tile: one DCT64 carries only its DC.
            for y in 0..8 {
                for x in 0..8 {
                    out[y * out_stride + x] = BlockAcs { acs: Acs::Dct64, ox: bx as u32, oy: by as u32 };
                }
            }
            SCRATCH.with(|c| *c.borrow_mut() = std::mem::take(&mut tile.scratch));
            return;
        }
        self.select_8x8(&mut tile, self.small);
        const MUL_16X8: f32 = 0.8439;
        const MUL_16X16: f32 = 0.9346;
        const MUL_16X32: f32 = 1.039;
        const MUL_32X32: f32 = 1.032;
        const MUL_64: f32 = 1.569;
        // 16x8 / 8x16 / 16x16 on aligned 2x2 squares, rectangles at the edges.
        for cy in (0..h).step_by(2) {
            for cx in (0..w).step_by(2) {
                if cy + 1 < h && cx + 1 < w {
                    self.divide_square(&mut tile, 2, cx, cy, MUL_16X8, MUL_16X16);
                }
            }
        }
        for cy in (0..h.saturating_sub(1)).step_by(2) {
            for cx in 0..w {
                if !(cx + 1 < w) && tile.is_first(cx, cy) {
                    self.try_merge(&mut tile, Acs::Dct16x8, cx, cy, MUL_16X8, 2);
                }
            }
        }
        for cy in 0..h {
            for cx in (0..w.saturating_sub(1)).step_by(2) {
                if !(cy + 1 < h) && tile.is_first(cx, cy) {
                    self.try_merge(&mut tile, Acs::Dct8x16, cx, cy, MUL_16X8, 2);
                }
            }
        }
        // 32x16 / 16x32 / 32x32 on aligned 4x4 squares.
        for cy in (0..h).step_by(4) {
            for cx in (0..w).step_by(4) {
                if cy + 3 < h && cx + 3 < w {
                    self.divide_square(&mut tile, 4, cx, cy, MUL_16X32, MUL_32X32);
                }
            }
        }
        // 64x32 / 32x64 / 64x64 on a full tile.
        // Below effort 8 the 64-sample transforms are not searched: on photos
        // they are rarely chosen and cost ~9% of encode time at equal quality.
        if w == 8 && h == 8 && inp.effort >= 8 {
            self.divide_square(&mut tile, 8, 0, 0, MUL_64, MUL_64);
        }
        if inp.effort >= 8 {
            for cy in 0..h.saturating_sub(1) {
                for cx in 0..w.saturating_sub(1) {
                    if (cy | cx) % 2 != 0 {
                        self.divide_square(&mut tile, 2, cx, cy, MUL_16X8, MUL_16X16);
                    }
                }
            }
            let step = if inp.effort >= 9 { 1 } else { 2 };
            for cy in (0..h.saturating_sub(3)).step_by(step) {
                for cx in (0..w.saturating_sub(3)).step_by(step) {
                    if (cy | cx) % 4 != 0 {
                        self.divide_square(&mut tile, 4, cx, cy, MUL_16X32, MUL_32X32);
                    }
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let (ox, oy) = tile.origin[y * 8 + x];
                out[y * out_stride + x] =
                    BlockAcs { acs: tile.acs[y * 8 + x], ox: (bx + ox as usize) as u32, oy: (by + oy as usize) as u32 };
            }
        }
        SCRATCH.with(|c| *c.borrow_mut() = std::mem::take(&mut tile.scratch));
    }
}

/// libjxl's AdjustQuantField: a varblock uses (roughly) the maximum quant of
/// the blocks it covers.
pub fn adjust_quant_field(acs: &[BlockAcs], bw: usize, distance: f32, field: &mut [f32]) {
    let mut mixer = 1.0f32;
    if distance > 1.541_38 {
        mixer = (1.0 - (distance - 1.541_38) * 0.563_91).max(0.0);
    }
    for (i, b) in acs.iter().enumerate() {
        let (x, y) = (i % bw, i / bw);
        if (b.ox as usize, b.oy as usize) != (x, y) || b.acs == Acs::Dct8 {
            continue;
        }
        let (w, h) = b.acs.blocks();
        let mut max = field[i];
        let mut mean = 0f32;
        for iy in 0..h {
            for ix in 0..w {
                let v = field[(y + iy) * bw + x + ix];
                mean += v;
                max = max.max(v);
            }
        }
        mean /= (w * h) as f32;
        if w * h >= 4 {
            max = max * mixer + (1.0 - mixer) * mean;
        }
        for iy in 0..h {
            for ix in 0..w {
                field[(y + iy) * bw + x + ix] = max;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }

    #[test]
    fn simd_kernels_match_scalar() {
        if !Dct::new().has_simd() {
            return;
        }
        let mut seed = 7;
        for n in [64usize, 128, 256, 1024] {
            let mut rnd = |scale: f32| -> Vec<f32> { (0..n).map(|_| lcg(&mut seed) * scale).collect() };
            let (c0, c1, wt, iw) = (rnd(9.0), rnd(9.0), rnd(1.0), rnd(1.0));
            let (mut e_a, mut e_b) = (vec![0f32; n], vec![0f32; n]);
            let a = quant_stage(true, &c0, &c1, 0.25, &wt, &iw, 1.7, &mut e_a);
            let b = quant_stage(false, &c0, &c1, 0.25, &wt, &iw, 1.7, &mut e_b);
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() <= 1e-4 * b.1.abs().max(1.0));
            for (x, y) in e_a.iter().zip(&e_b) {
                assert!((x - y).abs() <= 1e-4 * y.abs().max(1.0));
            }
            let (m, p) = (rnd(3.0), rnd(0.4));
            let (la, lb) = (loss_row(true, &m, &p, 4.0), loss_row(false, &m, &p, 4.0));
            assert!((la - lb).abs() <= 1e-5 * lb.abs().max(1.0));
        }
    }

    #[test]
    fn bounded_search_and_probe_cache_preserve_tile_choices() {
        let (bw, bh) = (25usize, 49usize);
        let stride = bw * 8;
        let planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
            (0..stride * bh * 8)
                .map(|i| {
                    let x = i % stride;
                    let y = i / stride;
                    ((x / 13 + y / 17 + c) % 7) as f32 * 0.03 + ((i * 37 + c * 11) % 101) as f32 * 0.0001
                })
                .collect()
        });
        let quant: Vec<f32> = (0..bw * bh).map(|i| 0.2 + (i % 19) as f32 * 0.11).collect();
        let mask: Vec<u16> = (0..stride * bh * 8).map(|i| crate::bit_writer::pack_f16(0.1 + (i % 31) as f32)).collect();
        let tables = Tables::new();
        let dct = Dct::new();
        for effort in [5, 7, 9] {
            for distance in [0.3, 1.0, 8.0] {
                let input = SearchInput {
                    planes: [&planes[0], &planes[1], &planes[2]],
                    stride,
                    bw,
                    bh,
                    quant: &quant,
                    mask1x1: &mask,
                    cmap: [0.0, 0.0, 1.0],
                    distance,
                    effort,
                };
                let mut cached = Search::new(&input, &tables, &dct);
                let mut plain = Search::new(&input, &tables, &dct);
                let mut serial = Search::new(&input, &tables, &dct);
                plain.disable_pruning = true;
                serial.disable_pruning = true;
                // Rejected costs must not poison the memoised exact costs.
                let mut tile = cached.new_tile(0, 0);
                assert!(cached.est_bounded(&mut tile, Acs::Dct8, 0, 0, 1.0, 0.0).is_infinite());
                assert!(tile.cache[Acs::Dct8.index()][0].is_nan());
                let exact = cached.est(&mut tile, Acs::Dct8, 0, 0, 1.0);
                assert!(exact.is_finite());
                cached.release_tile(tile);
                assert_eq!(cached.probe_small(4), serial.probe_small(1));
                assert!(cached.probe_cache.len() <= 2 * PROBE_TILES);
                for small in [false, true] {
                    cached.set_small(small);
                    plain.set_small(small);
                    for by in (0..bh).step_by(8) {
                        for bx in (0..bw).step_by(8) {
                            let init = BlockAcs { acs: Acs::Dct8, ox: 0, oy: 0 };
                            let mut expected = [init; 64];
                            let mut actual = expected;
                            plain.tile(bx, by, &mut expected, 8);
                            cached.tile(bx, by, &mut actual, 8);
                            assert_eq!(actual, expected, "e{effort} d{distance} small={small} ({bx},{by})");
                        }
                    }
                }
            }
        }
    }
}
