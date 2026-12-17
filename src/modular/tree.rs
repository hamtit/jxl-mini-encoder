//! Meta-adaptive (MA) context trees: tokenisation of channels with a tree,
//! tree serialisation and a greedy entropy-driven tree learner.

use super::Channel;
use super::predict::{
    MAX_PREV_CHANNELS, NUM_PROPS, Neighbors, Predictor, Weighted, base_props_masked, prev_channel_props,
    prev_channel_props_inner,
};
use crate::bit_writer::BitWriter;
use crate::entropy::{CodeOptions, HybridUint, Token, pack_signed, write_stream};
use crate::parallel::{par_map, par_tasks};

#[derive(Clone, Copy, Debug)]
pub enum Node {
    /// `prop > val` goes to `left`, otherwise to `right`.
    Split {
        prop: u8,
        val: i32,
        left: u32,
        right: u32,
    },
    Leaf {
        pred: Predictor,
        ctx: u32,
    },
}

/// A learned tree in breadth-first serialisation order, which also numbers
/// the leaf contexts. Tokenisation-only specialisations may have a different
/// node order but retain the learned tree's context numbers.
#[derive(Clone, Debug)]
pub struct Tree {
    nodes: Vec<Node>,
    num_leaves: u32,
    uses_wp: bool,
    max_prev: usize,
    used_props: u32,
}

/// Recursive form used while building.
enum Build {
    Split {
        prop: u8,
        val: i32,
        /// Predictor of the node if it ends up as a leaf.
        pred: Predictor,
        left: Box<Build>,
        right: Box<Build>,
    },
    Leaf(Predictor),
}

impl Tree {
    pub fn single(pred: Predictor) -> Self {
        Tree::from_build(Build::Leaf(pred))
    }

    fn from_build(root: Build) -> Self {
        let mut nodes = Vec::new();
        let mut queue = std::collections::VecDeque::from([root]);
        let mut next_child = 1u32;
        let mut num_leaves = 0;
        let mut uses_wp = false;
        let mut max_prev = 0;
        let mut used_props = 0u32;
        while let Some(b) = queue.pop_front() {
            match b {
                Build::Split { prop, val, left, right, .. } => {
                    nodes.push(Node::Split { prop, val, left: next_child, right: next_child + 1 });
                    next_child += 2;
                    used_props |= 1u32 << prop;
                    uses_wp |= prop == 15;
                    if prop as usize >= 16 {
                        max_prev = max_prev.max((prop as usize - 16) / 4 + 1);
                    }
                    queue.push_back(*left);
                    queue.push_back(*right);
                }
                Build::Leaf(pred) => {
                    uses_wp |= pred == Predictor::Weighted;
                    nodes.push(Node::Leaf { pred, ctx: num_leaves });
                    num_leaves += 1;
                }
            }
        }
        Tree { nodes, num_leaves, uses_wp, max_prev, used_props }
    }

    pub fn num_leaves(&self) -> usize {
        self.num_leaves as usize
    }

    /// Work around a jxl-oxide (0.12) decoder bug, keeping the stream valid.
    ///
    /// When the tree of a channel reduces to splits on one previous-channel
    /// property (16 and up) whose leaves all use the same predictor, jxl-oxide
    /// decodes the channel through a lookup-table fast path that is set up
    /// without the previous channels, so it reads that property as 0, picks
    /// the wrong contexts and rejects the image ("ANS stream verification
    /// failed"). libjxl decodes such streams correctly.
    ///
    /// For those trees only, add a root split that always goes left (`y > -1`):
    /// the table is then no longer the root and jxl-oxide uses its general
    /// path. It costs a few bits and an unused context; other trees are kept
    /// as they are, so their output does not change.
    fn avoid_jxl_oxide_prev_channel_tables(self, streams: &[(u32, Vec<&Channel>)]) -> Self {
        let hazard = streams.iter().any(|(stream, channels)| {
            (0..channels.len()).any(|i| {
                let (w, h) = (channels[i].w, channels[i].h);
                let prev = channels[..i].iter().filter(|c| (c.w, c.h) == (w, h)).count();
                w != 0 && h != 0 && self.is_jxl_oxide_prev_channel_table(i as i32, *stream as i32, prev)
            })
        });
        if !hazard {
            return self;
        }
        let root = self.to_build(0);
        Tree::from_build(Build::Split {
            prop: 2,
            val: -1,
            pred: Predictor::Gradient,
            left: Box::new(root),
            right: Box::new(Build::Leaf(Predictor::Gradient)),
        })
    }

    /// Whether jxl-oxide would decode channel `channel` of `stream`, with `prev`
    /// earlier channels of the same size, through its table fast path keyed on
    /// a previous-channel property (see `avoid_jxl_oxide_prev_channel_tables`).
    /// Conservative: it ignores jxl-oxide's limit on the table's value span.
    fn is_jxl_oxide_prev_channel_table(&self, channel: i32, stream: i32, prev: usize) -> bool {
        // Follow splits jxl-oxide resolves per channel: the channel and stream
        // properties, and properties of previous channels that do not exist
        // (their value is 0).
        let resolve = |mut i: usize| loop {
            match self.nodes[i] {
                Node::Split { prop, val, left, right }
                    if prop <= 1 || (prop >= 16 && (prop as usize - 16) / 4 >= prev) =>
                {
                    let v = match prop {
                        0 => channel,
                        1 => stream,
                        _ => 0,
                    };
                    i = if v > val { left } else { right } as usize;
                }
                _ => return i,
            }
        };
        let root = resolve(0);
        let Node::Split { prop, .. } = self.nodes[root] else { return false };
        if prop < 16 {
            return false;
        }
        let mut stack = vec![root];
        let mut leaves = 0;
        let mut first_pred = None;
        while let Some(i) = stack.pop() {
            match self.nodes[i] {
                Node::Split { prop: p, left, right, .. } if p == prop => {
                    stack.push(resolve(left as usize));
                    stack.push(resolve(right as usize));
                }
                // A split on another property makes jxl-oxide fall back to its general path.
                Node::Split { .. } => return false,
                Node::Leaf { pred, .. } => {
                    leaves += 1;
                    if *first_pred.get_or_insert(pred) != pred {
                        return false;
                    }
                }
            }
        }
        // jxl-oxide only builds a table from at least four ranges.
        leaves >= 4
    }

    /// The subtree at node `i` in building form.
    fn to_build(&self, i: usize) -> Build {
        match self.nodes[i] {
            Node::Split { prop, val, left, right } => Build::Split {
                prop,
                val,
                pred: Predictor::Gradient,
                left: Box::new(self.to_build(left as usize)),
                right: Box::new(self.to_build(right as usize)),
            },
            Node::Leaf { pred, .. } => Build::Leaf(pred),
        }
    }

    #[inline(always)]
    fn leaf(&self, props: &[i32; NUM_PROPS]) -> (Predictor, u32) {
        let mut i = 0usize;
        loop {
            match self.nodes[i] {
                Node::Split { prop, val, left, right } => {
                    i = if props[prop as usize] > val { left } else { right } as usize;
                }
                Node::Leaf { pred, ctx } => return (pred, ctx),
            }
        }
    }

    /// Resolve properties that are constant for a whole channel. In particular,
    /// a weighted predictor in another channel must not make this one maintain
    /// weighted-predictor state. Leaf context numbers remain those of the
    /// original, serialised tree.
    fn specialize(&self, channel: i32, stream: i32) -> std::borrow::Cow<'_, Self> {
        if !self.nodes.iter().any(|n| matches!(n, Node::Split { prop: 0 | 1, .. })) {
            return std::borrow::Cow::Borrowed(self);
        }
        fn copy(tree: &Tree, i: usize, channel: i32, stream: i32, out: &mut Vec<Node>) -> u32 {
            if let Node::Split { prop: 0 | 1, val, left, right } = tree.nodes[i] {
                let prop = match tree.nodes[i] {
                    Node::Split { prop: 0, .. } => channel,
                    _ => stream,
                };
                return copy(tree, if prop > val { left } else { right } as usize, channel, stream, out);
            }
            let index = out.len() as u32;
            out.push(tree.nodes[i]);
            if let Node::Split { prop, val, left, right } = tree.nodes[i] {
                let left = copy(tree, left as usize, channel, stream, out);
                let right = copy(tree, right as usize, channel, stream, out);
                out[index as usize] = Node::Split { prop, val, left, right };
            }
            index
        }
        let mut nodes = Vec::new();
        copy(self, 0, channel, stream, &mut nodes);
        let mut uses_wp = false;
        let mut max_prev = 0usize;
        let mut used_props = 0u32;
        for n in &nodes {
            match *n {
                Node::Split { prop, .. } => {
                    used_props |= 1u32 << prop;
                    uses_wp |= prop == 15;
                    if prop as usize >= 16 {
                        max_prev = max_prev.max((prop as usize - 16) / 4 + 1);
                    }
                }
                Node::Leaf { pred, .. } => {
                    uses_wp |= pred == Predictor::Weighted;
                }
            }
        }
        std::borrow::Cow::Owned(Self { nodes, num_leaves: self.num_leaves, uses_wp, max_prev, used_props })
    }

    /// Serialise the tree with its own entropy code.
    pub fn write(&self, w: &mut BitWriter) {
        let mut tokens = Vec::with_capacity(self.nodes.len() * 2);
        for n in &self.nodes {
            match *n {
                Node::Split { prop, val, .. } => {
                    tokens.push(Token::new(1, u32::from(prop) + 1));
                    tokens.push(Token::new(0, pack_signed(val)));
                }
                Node::Leaf { pred, .. } => {
                    tokens.push(Token::new(1, 0));
                    tokens.push(Token::new(2, pred as u32));
                    tokens.push(Token::new(3, 0)); // offset
                    tokens.push(Token::new(4, 0)); // multiplier log
                    tokens.push(Token::new(5, 0)); // multiplier bits
                }
            }
        }
        write_stream(&tokens, 6, CodeOptions { max_clusters: 6, ..CodeOptions::default() }, w);
    }

    /// Tokenise a list of channels forming one modular stream.
    /// `tokenize` with the channels of one stream coded concurrently.
    pub fn tokenize_par(&self, channels: &[&Channel], stream: u32, threads: usize) -> Vec<Token> {
        let mut out = Vec::new();
        if threads <= 1 || channels.len() < 2 {
            self.tokenize(channels, stream, &mut out);
            return out;
        }
        let parts = par_map(channels.len(), threads, |i| {
            let mut t = Vec::new();
            self.tokenize_one(channels, i, stream, &mut t);
            t
        });
        for p in parts {
            out.extend(p);
        }
        out
    }

    pub fn tokenize(&self, channels: &[&Channel], stream: u32, out: &mut Vec<Token>) {
        for i in 0..channels.len() {
            self.tokenize_one(channels, i, stream, out);
        }
    }

    fn tokenize_one(&self, channels: &[&Channel], i: usize, stream: u32, out: &mut Vec<Token>) {
        let ch = channels[i];
        if ch.w == 0 || ch.h == 0 {
            return;
        }
        let tree = self.specialize(i as i32, stream as i32);
        let prev = previous_same_size(channels, i, tree.max_prev);
        visit(ch, i as i32, stream as i32, &prev, tree.uses_wp, tree.used_props, |props, nb, wp, v| {
            let (pred, ctx) = tree.leaf(props);
            let p = pred.predict(nb, wp);
            out.push(Token::new(ctx, pack_signed(v.wrapping_sub(p))));
        });
    }
}

/// Earlier channels with the same dimensions, most recent first.
fn previous_same_size<'a>(channels: &[&'a Channel], i: usize, max_prev: usize) -> Vec<&'a Channel> {
    let ch = channels[i];
    channels[..i].iter().rev().filter(|c| c.w == ch.w && c.h == ch.h).take(max_prev).copied().collect()
}

/// Walk a channel in raster order, computing only properties present in
/// `used_props` and (optionally) the weighted prediction for every sample.
fn visit(
    ch: &Channel,
    index: i32,
    stream: i32,
    prev: &[&Channel],
    use_wp: bool,
    used_props: u32,
    mut f: impl FnMut(&[i32; NUM_PROPS], &Neighbors, i64, i32),
) {
    let w = ch.w;
    let mut wp = use_wp.then(|| Weighted::new(w));
    let mut props = [0i32; NUM_PROPS];
    props[0] = index;
    props[1] = stream;
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn step_border<F: FnMut(&[i32; NUM_PROPS], &Neighbors, i64, i32)>(
        x: usize,
        y: usize,
        w: usize,
        cur: &[i32],
        above: Option<&[i32]>,
        above2: Option<&[i32]>,
        prev: &[&Channel],
        used_props: u32,
        prev_grad: &mut i32,
        wp: &mut Option<Weighted>,
        props: &mut [i32; NUM_PROPS],
        f: &mut F,
    ) {
        let nb = Neighbors::at(x, cur, above, above2, w);
        let wpp = wp.as_ref().map(|wp| wp.predict(&nb));
        let max_err = wpp.as_ref().map_or(0, |p| p.max_error);
        *prev_grad = base_props_masked(props, x, &nb, *prev_grad, max_err, used_props);
        for (k, p) in prev.iter().enumerate() {
            if (used_props >> (16 + 4 * k)) & 0xF != 0 {
                prev_channel_props(props, k, &p.data, w, x, y);
            }
        }
        let v = cur[x];
        f(props, &nb, wpp.as_ref().map_or(0, |p| p.prediction), v);
        if let (Some(wp), Some(p)) = (wp.as_mut(), wpp.as_ref()) {
            wp.record(p, v);
        }
    }
    for y in 0..ch.h {
        props[2] = y as i32;
        let cur = &ch.data[y * w..(y + 1) * w];
        let above = (y > 0).then(|| &ch.data[(y - 1) * w..y * w]);
        let above2 = (y > 1).then(|| &ch.data[(y - 2) * w..(y - 1) * w]);
        let mut prev_grad = 0;
        if y < 2 || w < 5 {
            for x in 0..w {
                step_border(x, y, w, cur, above, above2, prev, used_props, &mut prev_grad, &mut wp, &mut props, &mut f);
            }
        } else {
            let (ab, ab2) = (above.unwrap(), above2.unwrap());
            for x in 0..2 {
                step_border(x, y, w, cur, above, above2, prev, used_props, &mut prev_grad, &mut wp, &mut props, &mut f);
            }
            for x in 2..w - 2 {
                let nb = Neighbors::inner(x, cur, ab, ab2);
                let wpp = wp.as_ref().map(|wp| wp.predict(&nb));
                let max_err = wpp.as_ref().map_or(0, |p| p.max_error);
                prev_grad = base_props_masked(&mut props, x, &nb, prev_grad, max_err, used_props);
                for (k, p) in prev.iter().enumerate() {
                    if (used_props >> (16 + 4 * k)) & 0xF != 0 {
                        let pcur = &p.data[y * w..(y + 1) * w];
                        let pab = &p.data[(y - 1) * w..y * w];
                        prev_channel_props_inner(&mut props, k, pcur, pab, x);
                    }
                }
                let v = cur[x];
                f(&props, &nb, wpp.as_ref().map_or(0, |p| p.prediction), v);
                if let (Some(wp), Some(p)) = (wp.as_mut(), wpp.as_ref()) {
                    wp.record(p, v);
                }
            }
            for x in w - 2..w {
                step_border(x, y, w, cur, above, above2, prev, used_props, &mut prev_grad, &mut wp, &mut props, &mut f);
            }
        }
    }
}

/// Sample every `stride`-th pixel starting from `start + 1`, computing properties and
/// residual tokens only on sampled pixels. When `!need_wp`, jumps directly by `stride`
/// without touching non-sampled pixels.
#[allow(clippy::too_many_arguments)]
fn sample_channel<const N: usize>(
    ch: &Channel,
    index: i32,
    stream: i32,
    prev: &[&Channel],
    need_wp: bool,
    used_props: u32,
    start: usize,
    stride: usize,
    opts: &LearnOptions,
    npred: usize,
    out: &mut [Sample<N>],
) {
    if out.is_empty() {
        return;
    }
    let w = ch.w;
    let h = ch.h;
    let mut props = [0i32; NUM_PROPS];
    props[0] = index;
    props[1] = stream;
    let need_p8 = (used_props & (1 << 8)) != 0;

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn emit_sample<const N: usize>(
        ch: &Channel,
        prev: &[&Channel],
        used_props: u32,
        need_p8: bool,
        opts: &LearnOptions,
        npred: usize,
        x: usize,
        y: usize,
        cur: &[i32],
        above: Option<&[i32]>,
        above2: Option<&[i32]>,
        nb: &Neighbors,
        wp_pred: i64,
        wp_max_err: i32,
        props: &mut [i32; NUM_PROPS],
        s: &mut Sample<N>,
    ) {
        let w = ch.w;
        props[2] = y as i32;
        let prev_grad = if x == 0 || !need_p8 {
            0
        } else {
            let pnb = if y >= 2 && x >= 3 && x + 1 < w {
                Neighbors::inner(x - 1, cur, above.unwrap(), above2.unwrap())
            } else {
                Neighbors::at(x - 1, cur, above, above2, w)
            };
            pnb.w.wrapping_sub(pnb.nw).wrapping_add(pnb.n)
        };
        base_props_masked(props, x, nb, prev_grad, wp_max_err, used_props);
        let inner = y >= 2 && x >= 2 && x + 2 < w;
        for (k, p) in prev.iter().enumerate() {
            if (used_props >> (16 + 4 * k)) & 0xF != 0 {
                if inner {
                    let pcur = &p.data[y * w..(y + 1) * w];
                    let pab = &p.data[(y - 1) * w..y * w];
                    prev_channel_props_inner(props, k, pcur, pab, x);
                } else {
                    prev_channel_props(props, k, &p.data, w, x, y);
                }
            }
        }
        let v = cur[x];
        for (dst, &p) in s.props.iter_mut().zip(&opts.props) {
            *dst = props[p as usize];
        }
        for (kk, p) in opts.predictors.iter().take(npred).enumerate() {
            let (t, e) = residual_token(v.wrapping_sub(p.predict(nb, wp_pred)));
            s.tok[kk] = t;
            s.extra[kk] = e;
        }
    }

    if !need_wp {
        let rem = (start + 1) % stride;
        let mut idx = if rem == 0 { 0 } else { stride - rem };
        for s in out.iter_mut() {
            let y = idx / w;
            let x = idx % w;
            let cur = &ch.data[y * w..(y + 1) * w];
            let above = (y > 0).then(|| &ch.data[(y - 1) * w..y * w]);
            let above2 = (y > 1).then(|| &ch.data[(y - 2) * w..(y - 1) * w]);
            let nb = if y >= 2 && x >= 2 && x + 2 < w {
                Neighbors::inner(x, cur, above.unwrap(), above2.unwrap())
            } else {
                Neighbors::at(x, cur, above, above2, w)
            };
            emit_sample(ch, prev, used_props, need_p8, opts, npred, x, y, cur, above, above2, &nb, 0, 0, &mut props, s);
            idx += stride;
        }
        return;
    }

    let mut wp = Weighted::new(w);
    let mut counter = start;
    let mut out_k = 0;
    for y in 0..h {
        let cur = &ch.data[y * w..(y + 1) * w];
        let above = (y > 0).then(|| &ch.data[(y - 1) * w..y * w]);
        let above2 = (y > 1).then(|| &ch.data[(y - 2) * w..(y - 1) * w]);
        if y < 2 || w < 5 {
            for x in 0..w {
                let nb = Neighbors::at(x, cur, above, above2, w);
                let wpp = wp.predict(&nb);
                counter += 1;
                if counter.is_multiple_of(stride) {
                    emit_sample(
                        ch,
                        prev,
                        used_props,
                        need_p8,
                        opts,
                        npred,
                        x,
                        y,
                        cur,
                        above,
                        above2,
                        &nb,
                        wpp.prediction,
                        wpp.max_error,
                        &mut props,
                        &mut out[out_k],
                    );
                    out_k += 1;
                }
                wp.record(&wpp, cur[x]);
            }
        } else {
            let (ab, ab2) = (above.unwrap(), above2.unwrap());
            for x in 0..2 {
                let nb = Neighbors::at(x, cur, above, above2, w);
                let wpp = wp.predict(&nb);
                counter += 1;
                if counter.is_multiple_of(stride) {
                    emit_sample(
                        ch,
                        prev,
                        used_props,
                        need_p8,
                        opts,
                        npred,
                        x,
                        y,
                        cur,
                        above,
                        above2,
                        &nb,
                        wpp.prediction,
                        wpp.max_error,
                        &mut props,
                        &mut out[out_k],
                    );
                    out_k += 1;
                }
                wp.record(&wpp, cur[x]);
            }
            for x in 2..w - 2 {
                let nb = Neighbors::inner(x, cur, ab, ab2);
                let wpp = wp.predict(&nb);
                counter += 1;
                if counter.is_multiple_of(stride) {
                    emit_sample(
                        ch,
                        prev,
                        used_props,
                        need_p8,
                        opts,
                        npred,
                        x,
                        y,
                        cur,
                        above,
                        above2,
                        &nb,
                        wpp.prediction,
                        wpp.max_error,
                        &mut props,
                        &mut out[out_k],
                    );
                    out_k += 1;
                }
                wp.record(&wpp, cur[x]);
            }
            for x in w - 2..w {
                let nb = Neighbors::at(x, cur, above, above2, w);
                let wpp = wp.predict(&nb);
                counter += 1;
                if counter.is_multiple_of(stride) {
                    emit_sample(
                        ch,
                        prev,
                        used_props,
                        need_p8,
                        opts,
                        npred,
                        x,
                        y,
                        cur,
                        above,
                        above2,
                        &nb,
                        wpp.prediction,
                        wpp.max_error,
                        &mut props,
                        &mut out[out_k],
                    );
                    out_k += 1;
                }
                wp.record(&wpp, cur[x]);
            }
        }
    }
    debug_assert_eq!(out_k, out.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(prop: u8, val: i32, left: Build, right: Build) -> Build {
        Build::Split { prop, val, pred: Predictor::Gradient, left: Box::new(left), right: Box::new(right) }
    }

    #[test]
    fn specialized_tokens_match_full_tree() {
        let tree = Tree::from_build(split(
            0,
            1,
            split(
                1,
                2,
                split(19, 0, Build::Leaf(Predictor::Gradient), Build::Leaf(Predictor::AvgAll)),
                Build::Leaf(Predictor::North),
            ),
            split(
                15,
                0,
                Build::Leaf(Predictor::Weighted),
                split(23, 0, Build::Leaf(Predictor::Weighted), Build::Leaf(Predictor::Gradient)),
            ),
        ));
        assert!(tree.uses_wp);
        assert!(!tree.specialize(2, 3).uses_wp);
        assert_eq!(tree.specialize(2, 0).max_prev, 0);
        for (w, h) in [(1, 1), (1, 19), (19, 1), (17, 13)] {
            let channels: Vec<Channel> = (0..4)
                .map(|c| Channel { w, h, data: (0..w * h).map(|i| ((i * 37 + c * 71) % 511) as i32 - 255).collect() })
                .collect();
            let refs: Vec<_> = channels.iter().collect();
            for stream in [0, 3, 91] {
                let mut expected = Vec::new();
                for (i, ch) in channels.iter().enumerate() {
                    let prev = previous_same_size(&refs, i, tree.max_prev);
                    visit(ch, i as i32, stream as i32, &prev, tree.uses_wp, u32::MAX, |props, nb, wp, v| {
                        let (pred, ctx) = tree.leaf(props);
                        expected.push(Token::new(ctx, pack_signed(v.wrapping_sub(pred.predict(nb, wp)))));
                    });
                }
                assert_eq!(tree.tokenize_par(&refs, stream, 1), expected);
                assert_eq!(tree.tokenize_par(&refs, stream, 3), expected);
            }
        }
    }

    #[test]
    fn guards_jxl_oxide_prev_channel_tables() {
        let g = || Build::Leaf(Predictor::Gradient);
        // Four ranges of property 19 (the previous channel's gradient residual),
        // one predictor: jxl-oxide's table fast path, which ignores previous channels.
        let table = || split(19, 0, split(19, 5, g(), g()), split(19, -5, g(), g()));
        let tree = Tree::from_build(table());
        assert!(!tree.is_jxl_oxide_prev_channel_table(0, 0, 0), "no previous channel: the splits resolve");
        assert!(tree.is_jxl_oxide_prev_channel_table(1, 0, 1));
        // Behind a split on the channel it is still a table for channel 1.
        let by_channel = Tree::from_build(split(0, 0, table(), g()));
        assert!(by_channel.is_jxl_oxide_prev_channel_table(1, 0, 1));
        assert!(!by_channel.is_jxl_oxide_prev_channel_table(0, 0, 0));
        // Not a table jxl-oxide takes the fast path for.
        let mixed =
            Tree::from_build(split(19, 0, split(19, 5, g(), g()), split(19, -5, g(), Build::Leaf(Predictor::West))));
        assert!(!mixed.is_jxl_oxide_prev_channel_table(1, 0, 1));
        let other = Tree::from_build(split(19, 0, split(19, 5, g(), g()), split(9, -5, g(), g())));
        assert!(!other.is_jxl_oxide_prev_channel_table(1, 0, 1));
        let three = Tree::from_build(split(19, 0, split(19, 5, g(), g()), g()));
        assert!(!three.is_jxl_oxide_prev_channel_table(1, 0, 1));

        // The guard adds an always-left root split and keeps every prediction.
        let channels: Vec<Channel> = (0..3)
            .map(|c| Channel { w: 19, h: 7, data: (0..19 * 7).map(|i| (i * 37 + c * 71) % 41 - 20).collect() })
            .collect();
        let refs: Vec<_> = channels.iter().collect();
        let guarded = Tree::from_build(table()).avoid_jxl_oxide_prev_channel_tables(&[(1, refs.clone())]);
        assert!(matches!(guarded.nodes[0], Node::Split { prop: 2, val: -1, .. }));
        assert_eq!(guarded.num_leaves(), tree.num_leaves() + 1);
        assert!(!(0..3).any(|c| guarded.is_jxl_oxide_prev_channel_table(c, 1, c as usize)));
        let values = |t: &Tree| t.tokenize_par(&refs, 1, 1).iter().map(|t| t.value()).collect::<Vec<_>>();
        assert_eq!(values(&guarded), values(&tree));
        // Trees without the pattern are returned unchanged.
        let kept = Tree::from_build(mixed.to_build(0)).avoid_jxl_oxide_prev_channel_tables(&[(1, refs.clone())]);
        assert_eq!(kept.nodes.len(), mixed.nodes.len());
    }

    #[test]
    fn constant_planes_use_gradient_tree() {
        let channels: Vec<_> =
            [-91, 0, 255].into_iter().map(|v| Channel { w: 17, h: 13, data: vec![v; 17 * 13] }).collect();
        let refs: Vec<_> = channels.iter().collect();
        let opts = super::super::ModularOptions::for_effort(7, 17 * 13 * 3);
        let tree = learn(&[(0, refs.clone())], opts.learn.as_ref().unwrap());
        assert_eq!(tree.num_leaves(), 1);
        assert!(!tree.uses_wp);
        let tokens = tree.tokenize_par(&refs, 0, 2);
        for (c, plane) in tokens.chunks(17 * 13).enumerate() {
            assert_eq!(plane[0].value(), pack_signed(channels[c].data[0]));
            assert!(plane[1..].iter().all(|t| t.value() == 0));
        }
    }
}

// ---------------------------------------------------------------------------
// Tree learning

/// Learning parameters.
#[derive(Clone, Debug)]
pub struct LearnOptions {
    pub predictors: Vec<Predictor>,
    /// Properties that may be split on.
    pub props: Vec<u8>,
    /// Upper bound on the number of samples used for learning.
    pub max_samples: usize,
    /// Bits a split must save to be kept.
    pub split_cost: f64,
    pub max_leaves: usize,
    /// Worker threads for sampling and split search.
    pub threads: usize,
}

const MAX_TOK: usize = 64;
const MAX_BUCKETS: usize = 32;
/// Smallest node whose split search is spread over threads.
const PAR_SPLIT_MIN: usize = 8192;
/// Smallest pair of children built concurrently.
const PAR_SUBTREE_MIN: usize = 16384;

/// One sampled pixel: its properties and, per candidate predictor, the token
/// and raw-bit count of its residual.
#[derive(Clone, Copy)]
struct Sample<const N: usize> {
    // Only the properties selected by LearnOptions, in the same order.
    props: [i32; N],
    tok: [u8; 4],
    extra: [u8; 4],
}

impl<const N: usize> Default for Sample<N> {
    fn default() -> Self {
        Self { props: [0; N], tok: [0; 4], extra: [0; 4] }
    }
}

fn residual_token(r: i32) -> (u8, u8) {
    let (t, n, _) = HybridUint::DEFAULT.encode(pack_signed(r));
    ((t as usize).min(MAX_TOK - 1) as u8, n as u8)
}

/// `c * log2(c)` for small counts.
const XLOGX_N: usize = 1 << 16;

fn xlogx_table() -> &'static [f32] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..XLOGX_N).map(|c| if c == 0 { 0.0 } else { (c as f64 * (c as f64).log2()) as f32 }).collect()
    })
}

/// `c * log2(c)`, tabulated for small counts.
#[inline]
fn xlogx_t(t: &[f32], c: u32) -> f64 {
    match t.get(c as usize) {
        Some(&v) => f64::from(v),
        None => f64::from(c) * f64::from(c).log2(),
    }
}

#[inline]
fn xlogx(c: u32) -> f64 {
    xlogx_t(xlogx_table(), c)
}

#[derive(Clone)]
struct Hist {
    counts: [u32; MAX_TOK],
    total: u32,
    extra: u64,
}

impl Hist {
    fn new() -> Self {
        Hist { counts: [0; MAX_TOK], total: 0, extra: 0 }
    }
    #[inline]
    fn add(&mut self, tok: u8, extra: u8) {
        self.counts[tok as usize] += 1;
        self.total += 1;
        self.extra += u64::from(extra);
    }
    fn cost(&self) -> f64 {
        self.cost_sub(None, MAX_TOK)
    }
    /// Cost of `self - other`, looking only at the first `ntok` tokens
    /// (all later counts are zero and contribute nothing).
    #[inline]
    fn cost_sub(&self, other: Option<&Hist>, ntok: usize) -> f64 {
        let (total, extra) = match other {
            Some(o) => (self.total - o.total, self.extra - o.extra),
            None => (self.total, self.extra),
        };
        if total == 0 {
            return 0.0;
        }
        let mut bits = extra as f64 + xlogx(total);
        match other {
            Some(o) => {
                for (a, b) in self.counts[..ntok].iter().zip(&o.counts[..ntok]) {
                    bits -= xlogx(a - b);
                }
            }
            None => {
                for &c in &self.counts[..ntok] {
                    bits -= xlogx(c);
                }
            }
        }
        bits
    }
}

/// Learn a tree for the given streams (each a list of channels).
pub fn learn(streams: &[(u32, Vec<&Channel>)], opts: &LearnOptions) -> Tree {
    learn_tree(streams, opts).avoid_jxl_oxide_prev_channel_tables(streams)
}

fn learn_tree(streams: &[(u32, Vec<&Channel>)], opts: &LearnOptions) -> Tree {
    // Constant planes (notably opaque alpha) need only their first sample and
    // zero gradient residuals thereafter. Sampling and weighted-predictor
    // training cannot improve those residuals, but still visit every pixel.
    if streams.iter().all(|(_, channels)| {
        channels.iter().all(|ch| ch.data.first().is_none_or(|first| ch.data.iter().all(|v| v == first)))
    }) {
        return Tree::single(Predictor::Gradient);
    }
    // Bound each sample's stride by the number of properties actually used.
    // Keep a few size classes rather than specializing for every effort.
    match opts.props.len() {
        0..=6 => learn_sized::<6>(streams, opts),
        7..=9 => learn_sized::<9>(streams, opts),
        10..=13 => learn_sized::<13>(streams, opts),
        14..=18 => learn_sized::<18>(streams, opts),
        _ => learn_sized::<NUM_PROPS>(streams, opts),
    }
}

fn learn_sized<const N: usize>(streams: &[(u32, Vec<&Channel>)], opts: &LearnOptions) -> Tree {
    debug_assert!(opts.props.len() <= N);
    let npred = opts.predictors.len().min(4);
    let total_px: usize = streams.iter().flat_map(|(_, c)| c.iter()).map(|c| c.w * c.h).sum();
    if total_px == 0 {
        return Tree::single(opts.predictors[0]);
    }
    let stride = total_px.div_ceil(opts.max_samples.max(1)).max(1);
    let need_wp = opts.predictors.contains(&Predictor::Weighted) || opts.props.contains(&15);
    let uses_prev = opts.props.iter().any(|&p| p >= 16);
    let used_props: u32 = opts.props.iter().fold(0u32, |m, &p| m | (1u32 << p));
    // One unit per (stream, channel); `offset` is the number of pixels
    // before it, so every unit samples exactly the pixels a sequential walk
    // would have.
    let mut units = Vec::new();
    let mut offset = 0usize;
    for (si, (_, chans)) in streams.iter().enumerate() {
        for (i, ch) in chans.iter().enumerate() {
            if ch.w == 0 || ch.h == 0 {
                continue;
            }
            units.push((si, i, offset));
            offset += ch.w * ch.h;
        }
    }
    // The number of samples each unit yields is known up front, so units
    // write straight into their own slice of one buffer.
    let counts: Vec<usize> = units
        .iter()
        .map(|&(si, i, start)| {
            let n = streams[si].1[i].w * streams[si].1[i].h;
            (start + n) / stride - start / stride
        })
        .collect();
    let mut samples = vec![Sample::<N>::default(); counts.iter().sum()];
    let mut rest = samples.as_mut_slice();
    let mut tasks = Vec::with_capacity(units.len());
    for (&unit, &c) in units.iter().zip(&counts) {
        let (head, tail) = rest.split_at_mut(c);
        tasks.push((unit, head));
        rest = tail;
    }
    par_tasks(tasks, opts.threads, |((si, i, start), out)| {
        let (stream, chans) = &streams[si];
        let ch = chans[i];
        let prev = previous_same_size(chans, i, if uses_prev { MAX_PREV_CHANNELS } else { 0 });
        sample_channel(ch, i as i32, *stream as i32, &prev, need_wp, used_props, start, stride, opts, npred, out);
    });
    let scale = stride as f64;
    // Candidate thresholds per property, from quantiles.
    let thresholds: Vec<Vec<i32>> = (0..NUM_PROPS)
        .map(|p| {
            let Some(prop_index) = opts.props.iter().position(|&prop| prop as usize == p) else {
                return Vec::new();
            };
            let step = (samples.len() / 4096).max(1);
            let mut vals: Vec<i32> = samples.iter().step_by(step).map(|s| s.props[prop_index]).collect();
            vals.sort_unstable();
            vals.dedup();
            if vals.len() <= 1 {
                return Vec::new();
            }
            // Split values must leave something on both sides: drop the max.
            vals.pop();
            if vals.len() < MAX_BUCKETS {
                return vals;
            }
            let n = vals.len();
            let mut out: Vec<i32> = (1..MAX_BUCKETS).map(|k| vals[k * n / MAX_BUCKETS]).collect();
            out.dedup();
            out
        })
        .collect();
    let leaves = 1usize;
    let ntok = samples.iter().flat_map(|s| s.tok[..npred].iter()).map(|&t| t as usize + 1).max().unwrap_or(1);
    // Bucket of every sample for every property, packed tightly alongside residual
    // tokens so tree building reads sequential compact rows and drops `samples` early.
    let active: Vec<usize> =
        (0..opts.props.len()).filter(|&pi| !thresholds[opts.props[pi] as usize].is_empty()).collect();
    let mut rows = vec![Row { tok: [0; 4], extra: [0; 4], bk: [0; N] }; samples.len()];
    let fill_chunk = |out: &mut [Row<N>], src: &[Sample<N>]| {
        for (r, s) in out.iter_mut().zip(src) {
            r.tok = s.tok;
            r.extra = s.extra;
            for &pi in &active {
                let th = &thresholds[opts.props[pi] as usize];
                r.bk[pi] = th.partition_point(|&t| t < s.props[pi]) as u8;
            }
        }
    };
    if opts.threads > 1 && samples.len() >= PAR_SPLIT_MIN {
        let chunk = samples.len().div_ceil(opts.threads);
        let tasks: Vec<_> = rows.chunks_mut(chunk).zip(samples.chunks(chunk)).collect();
        par_tasks(tasks, opts.threads, |(out, src)| fill_chunk(out, src));
    } else {
        fill_chunk(&mut rows, &samples);
    }
    drop(samples);
    let lay = StatsLayout::new(opts, &thresholds, ntok, npred, active);
    let ctx = Learner { ntok, thresholds: &thresholds, opts, npred, scale, lay };
    let (root, _) = ctx.build(&mut rows, None, leaves, 0, opts.threads.max(1));
    Tree::from_build(root)
}

/// Smallest node whose children's statistics are derived by subtraction.
const SUB_MIN: usize = 2048;

/// Where each property's bucket statistics live in a [`Stats`]. Section
/// `props.len()` is the whole node (one bucket).
struct StatsLayout {
    /// Properties (indices into `opts.props`) that have split candidates.
    active: Vec<usize>,
    /// Number of buckets per section (0 when the property has no thresholds).
    nb: Vec<usize>,
    cnt: Vec<usize>,
    tot: Vec<usize>,
    ext: Vec<usize>,
    cnt_len: usize,
    tot_len: usize,
    ext_len: usize,
}

impl StatsLayout {
    fn new(opts: &LearnOptions, thresholds: &[Vec<i32>], ntok: usize, np: usize, active: Vec<usize>) -> Self {
        let mut l = StatsLayout {
            active,
            nb: Vec::new(),
            cnt: Vec::new(),
            tot: Vec::new(),
            ext: Vec::new(),
            cnt_len: 0,
            tot_len: 0,
            ext_len: 0,
        };
        for pi in 0..=opts.props.len() {
            let nb = if pi == opts.props.len() {
                1
            } else {
                let th = &thresholds[opts.props[pi] as usize];
                if th.is_empty() { 0 } else { th.len() + 1 }
            };
            l.nb.push(nb);
            l.cnt.push(l.cnt_len);
            l.tot.push(l.tot_len);
            l.ext.push(l.ext_len);
            l.cnt_len += nb * np * ntok;
            l.tot_len += nb;
            l.ext_len += nb * np;
        }
        l
    }
}

/// Token histograms of a node, per property bucket and predictor:
/// `counts[cnt[p] + (b * np + k) * ntok + token]`, `btotal[tot[p] + b]`,
/// `bextra[ext[p] + b * np + k]`.
struct Stats {
    counts: Vec<u32>,
    btotal: Vec<u32>,
    bextra: Vec<u64>,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        for (a, b) in self.counts.iter_mut().zip(&o.counts) {
            *a += b;
        }
        for (a, b) in self.btotal.iter_mut().zip(&o.btotal) {
            *a += b;
        }
        for (a, b) in self.bextra.iter_mut().zip(&o.bextra) {
            *a += b;
        }
    }

    /// `self - o`, where `o` was counted over a subset of `self`'s samples.
    fn minus(mut self, o: &Stats) -> Stats {
        for (a, b) in self.counts.iter_mut().zip(&o.counts) {
            *a -= b;
        }
        for (a, b) in self.btotal.iter_mut().zip(&o.btotal) {
            *a -= b;
        }
        for (a, b) in self.bextra.iter_mut().zip(&o.bextra) {
            *a -= b;
        }
        self
    }
}

#[derive(Clone, Copy)]
struct Row<const N: usize> {
    tok: [u8; 4],
    extra: [u8; 4],
    bk: [u8; N],
}

#[derive(Clone, Copy)]
struct Split {
    cost: f64,
    prop: u8,
    bucket: u8,
    val: i32,
}

struct Learner<'a> {
    /// Number of token values in use (counts beyond are zero).
    ntok: usize,
    thresholds: &'a [Vec<i32>],
    opts: &'a LearnOptions,
    npred: usize,
    scale: f64,
    lay: StatsLayout,
}

impl Learner<'_> {
    fn empty_stats(&self) -> Stats {
        Stats {
            counts: vec![0; self.lay.cnt_len],
            btotal: vec![0; self.lay.tot_len],
            bextra: vec![0; self.lay.ext_len],
        }
    }

    /// Statistics of the samples in `rows`, one sequential pass for all properties.
    fn count_seq<const N: usize>(&self, rows: &[Row<N>]) -> Stats {
        let (np, ntok) = (self.npred, self.ntok);
        let lay = &self.lay;
        let mut st = self.empty_stats();
        let whole = lay.nb.len() - 1;
        for row in rows {
            for &p in &lay.active {
                let b = usize::from(row.bk[p]);
                st.btotal[lay.tot[p] + b] += 1;
                let base = lay.cnt[p] + b * np * ntok;
                let eb = lay.ext[p] + b * np;
                for k in 0..np {
                    st.counts[base + k * ntok + usize::from(row.tok[k])] += 1;
                    st.bextra[eb + k] += u64::from(row.extra[k]);
                }
            }
            st.btotal[lay.tot[whole]] += 1;
            for k in 0..np {
                st.counts[lay.cnt[whole] + k * ntok + usize::from(row.tok[k])] += 1;
                st.bextra[lay.ext[whole] + k] += u64::from(row.extra[k]);
            }
        }
        st
    }

    fn count<const N: usize>(&self, rows: &[Row<N>], threads: usize) -> Stats {
        if threads <= 1 || rows.len() < PAR_SPLIT_MIN {
            return self.count_seq(rows);
        }
        let chunk = rows.len().div_ceil(threads);
        let parts = par_map(rows.len().div_ceil(chunk), threads, |c| {
            self.count_seq(&rows[c * chunk..((c + 1) * chunk).min(rows.len())])
        });
        let mut it = parts.into_iter();
        let mut total = it.next().unwrap();
        for p in it {
            total.add(&p);
        }
        total
    }

    /// Per-predictor token histograms of a node, straight from its rows.
    fn node_hists<const N: usize>(&self, rows: &[Row<N>]) -> Vec<Hist> {
        let mut hists = vec![Hist::new(); self.npred];
        for row in rows {
            for (k, h) in hists.iter_mut().enumerate() {
                h.add(row.tok[k], row.extra[k]);
            }
        }
        hists
    }

    fn hists_of(&self, st: &Stats) -> Vec<Hist> {
        let (np, ntok) = (self.npred, self.ntok);
        let whole = self.lay.nb.len() - 1;
        (0..np)
            .map(|k| {
                let mut h = Hist::new();
                let base = self.lay.cnt[whole] + k * ntok;
                h.counts[..ntok].copy_from_slice(&st.counts[base..base + ntok]);
                h.total = st.btotal[self.lay.tot[whole]];
                h.extra = st.bextra[self.lay.ext[whole] + k];
                h
            })
            .collect()
    }

    /// Best split of property `prop_index` from the node statistics.
    fn best_split_for(&self, st: &Stats, prop_index: usize, prop: u8, hists: &[Hist]) -> Option<Split> {
        let (np, ntok) = (self.npred, self.ntok);
        let th = &self.thresholds[prop as usize];
        if th.is_empty() {
            return None;
        }
        let lay = &self.lay;
        let counts = &st.counts[lay.cnt[prop_index]..];
        let btotal = &st.btotal[lay.tot[prop_index]..];
        let bextra = &st.bextra[lay.ext[prop_index]..];
        let mut best: Option<Split> = None;
        // right = buckets[..=t], left = buckets[t+1..]
        let mut rcounts = [0u32; 4 * MAX_TOK];
        let mut rtotal = 0u32;
        let mut rextra = [0u64; 4];
        let all = hists[0].total;
        let table = xlogx_table();
        for (t, &val) in th.iter().enumerate() {
            if btotal[t] == 0 {
                // Nothing moved to the right side: same split as before.
                continue;
            }
            rtotal += btotal[t];
            for k in 0..np {
                let src = &counts[(t * np + k) * ntok..(t * np + k + 1) * ntok];
                for (a, b) in rcounts[k * ntok..(k + 1) * ntok].iter_mut().zip(src) {
                    *a += b;
                }
                rextra[k] += bextra[t * np + k];
            }
            if rtotal == all {
                continue;
            }
            let mut rc = f64::INFINITY;
            let mut lc = f64::INFINITY;
            for k in 0..np {
                let r = &rcounts[k * ntok..(k + 1) * ntok];
                let mut rbits = rextra[k] as f64 + xlogx_t(table, rtotal);
                for &c in r {
                    rbits -= xlogx_t(table, c);
                }
                rc = rc.min(rbits);
                let h = &hists[k];
                let mut lbits = (h.extra - rextra[k]) as f64 + xlogx_t(table, h.total - rtotal);
                for (a, b) in h.counts[..ntok].iter().zip(r) {
                    lbits -= xlogx_t(table, a - b);
                }
                lc = lc.min(lbits);
            }
            let cost = lc + rc;
            if best.is_none_or(|b| cost < b.cost) {
                best = Some(Split { cost, prop, bucket: t as u8, val });
            }
        }
        best
    }

    /// Build the subtree for `rows`. `leaves` is the number of leaves so far
    /// (depth-first), and the number after this subtree is returned. `stats`
    /// are the node's statistics when the parent already derived them.
    fn build<const N: usize>(
        &self,
        rows: &mut [Row<N>],
        stats: Option<Stats>,
        leaves: usize,
        depth: usize,
        threads: usize,
    ) -> (Build, usize) {
        let leaf = rows.len() < 64 || leaves >= self.opts.max_leaves || depth > 40;
        let (st, hists) = match stats {
            Some(st) => {
                let h = self.hists_of(&st);
                (Some(st), h)
            }
            None if leaf => (None, self.node_hists(rows)),
            None => {
                let st = self.count(rows, threads);
                let h = self.hists_of(&st);
                (Some(st), h)
            }
        };
        // Best predictor for this node.
        let (best_k, node_cost) = hists.iter().map(Hist::cost).enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let pred = self.opts.predictors[best_k];
        if leaf {
            return (Build::Leaf(pred), leaves);
        }
        let st = st.expect("statistics of a split candidate");
        // Find the best split; each side picks its own best predictor.
        let mut best: Option<Split> = None;
        for (k, &prop) in self.opts.props.iter().enumerate() {
            if let Some(c) = self.best_split_for(&st, k, prop, &hists)
                && best.is_none_or(|b| c.cost < b.cost)
            {
                best = Some(c);
            }
        }
        let Some(split) = best else {
            return (Build::Leaf(pred), leaves);
        };
        let gain = (node_cost - split.cost) * self.scale;
        if gain < self.opts.split_cost {
            return (Build::Leaf(pred), leaves);
        }
        // Partition: left (prop > val <=> bucket > split.bucket) first.
        let prop_index = self.opts.props.iter().position(|&p| p == split.prop).unwrap();
        let mut k = 0;
        for j in 0..rows.len() {
            if rows[j].bk[prop_index] > split.bucket {
                rows.swap(j, k);
                k += 1;
            }
        }
        let leaves = leaves + 1;
        let (l, r) = rows.split_at_mut(k);
        // Count the smaller side only; the larger one is the parent minus it.
        let (lst, rst) = if l.len() + r.len() >= SUB_MIN {
            if l.len() <= r.len() {
                let ls = self.count(l, threads);
                let rs = st.minus(&ls);
                (Some(ls), Some(rs))
            } else {
                let rs = self.count(r, threads);
                let ls = st.minus(&rs);
                (Some(ls), Some(rs))
            }
        } else {
            drop(st);
            (None, None)
        };
        let (left, right, after) = if threads > 1 && l.len().min(r.len()) >= PAR_SUBTREE_MIN {
            // Build both sides at once. The right side is built as if the
            // left used no leaf budget (so it may be too large) and is then
            // trimmed to what a depth-first walk would have allowed.
            let (tl, tr) = (threads.div_ceil(2), threads / 2);
            let ((left, after_l), (spec, _)) = std::thread::scope(|sc| {
                let h = sc.spawn(|| self.build(r, rst, leaves, depth + 1, tr));
                let a = self.build(l, lst, leaves, depth + 1, tl);
                (a, h.join().expect("worker panicked"))
            });
            let mut counter = after_l;
            let right = self.trim(spec, &mut counter);
            (left, right, counter)
        } else {
            let (left, after_l) = self.build(l, lst, leaves, depth + 1, threads);
            let (right, after_r) = self.build(r, rst, after_l, depth + 1, threads);
            (left, right, after_r)
        };
        (Build::Split { prop: split.prop, val: split.val, pred, left: Box::new(left), right: Box::new(right) }, after)
    }

    /// Re-apply the leaf limit to a subtree that was built with too much
    /// budget: nodes reached after `counter` hits the limit become leaves.
    fn trim(&self, b: Build, counter: &mut usize) -> Build {
        match b {
            Build::Leaf(p) => Build::Leaf(p),
            Build::Split { prop, val, pred, left, right } => {
                if *counter >= self.opts.max_leaves {
                    return Build::Leaf(pred);
                }
                *counter += 1;
                let left = self.trim(*left, counter);
                let right = self.trim(*right, counter);
                Build::Split { prop, val, pred, left: Box::new(left), right: Box::new(right) }
            }
        }
    }
}
