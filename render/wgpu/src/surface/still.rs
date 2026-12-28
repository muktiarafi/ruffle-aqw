//! AQW build: the part of the stage that doesn't move is drawn once.
//!
//! Every picture used to draw the whole stage: the map, the interface, everyone standing
//! still. In a room most of it is what it was in the picture before (and in the pictures
//! between two game frames nearly all of it), yet it was recorded, validated, translated for
//! the driver and drawn by the GPU again: thousands of draws a picture.
//!
//! Here what has been the same for a while (the STILL commands) is kept as a finished
//! picture, the BASE. A picture then is: the base, with the other commands (the MOVING ones)
//! drawn over it. That is right wherever nothing still lies above something that moves. Where
//! something does (a tree in front of a player, a shade over the whole room), the tiles they
//! share are drawn in full instead: cleared, then every command that touches them, in order,
//! clipped to them. Clipping doesn't change how anything is rasterized, so every pixel is
//! what drawing the whole list makes it.
//!
//! A still command that changes or goes away leaves the base wrong where it was: those tiles
//! are STALE and drawn in full too, until the base is repaired there. That, and taking in
//! commands that have become still, is done in a SURVEY, a few times a second.
//!
//! What a command draws is known by a hash (meshes by id, textures by id and version, the
//! exact transforms and colors), where by its bounds with the margin a layer gets. Commands
//! that can't be known that way (Stage3D, shader blends) always count as moving, everywhere.

use super::always;
use super::commands::LayerRect;
use super::schedule::Area;
use fnv::{FnvHashMap, FnvHashSet};
use std::time::{Duration, Instant};

/// Something still has been the same for at least this long, and a survey comes no sooner.
const SURVEY_AFTER: Duration = Duration::from_millis(100);
const TILE_SHIFT: u32 = 4;
/// Tiles drawn in full are gathered into at most this many rectangles.
const MAX_CLIPS: usize = 12;
/// A list this short isn't worth it.
const MIN_COMMANDS: usize = 150;
/// Where little is saved it isn't looked at again for this long, longer each time.
const QUIET: Duration = Duration::from_millis(500);
const QUIET_DOUBLINGS: u32 = 3;
/// Pictures in a row for which the base was no use, before it's left alone for a while.
const USELESS_PICTURES: u32 = 8;

/// A command, or a mask with everything in it (`start..=end`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Unit {
    pub start: u32,
    pub end: u32,
    /// What it draws, `None` if that can't be told: it then counts as new every time.
    pub hash: Option<u64>,
    pub area: Area,
}

/// Flags for the tiles of a target, a bit each.
#[derive(Default, Clone)]
struct Tiles {
    bits: Vec<u64>,
    /// `u64`s per row.
    words: usize,
    columns: usize,
    rows: usize,
    any: bool,
}

/// The words of a row that columns `x` are in, and which of their bits.
fn masks(x: std::ops::Range<usize>) -> impl Iterator<Item = (usize, u64)> {
    (x.start / 64..x.end.div_ceil(64)).map(move |word| {
        let from = x.start.max(word * 64) - word * 64;
        let to = x.end.min(word * 64 + 64) - word * 64;
        (word, (u64::MAX >> (64 - (to - from))) << from)
    })
}

impl Tiles {
    fn new(width: u32, height: u32) -> Self {
        let columns = (width as usize).div_ceil(1 << TILE_SHIFT);
        let rows = (height as usize).div_ceil(1 << TILE_SHIFT);
        let words = columns.div_ceil(64);
        Self {
            bits: vec![0; words * rows],
            words,
            columns,
            rows,
            any: false,
        }
    }

    fn clear(&mut self) {
        if self.any {
            self.bits.fill(0);
            self.any = false;
        }
    }

    fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    fn get(&self, column: usize, row: usize) -> bool {
        self.bits[row * self.words + column / 64] >> (column % 64) & 1 != 0
    }

    #[inline]
    fn span(&self, area: Area) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        if area.is_empty() {
            return (0..0, 0..0);
        }
        let x = (area.x0 >> TILE_SHIFT) as usize
            ..(((area.x1 - 1) >> TILE_SHIFT) as usize + 1).min(self.columns);
        let y = (area.y0 >> TILE_SHIFT) as usize
            ..(((area.y1 - 1) >> TILE_SHIFT) as usize + 1).min(self.rows);
        if x.is_empty() || y.is_empty() {
            return (0..0, 0..0);
        }
        (x, y)
    }

    #[inline]
    fn mark(&mut self, area: Area) {
        let (x, y) = self.span(area);
        self.any |= !y.is_empty();
        for (word, mask) in masks(x) {
            for row in y.clone() {
                self.bits[row * self.words + word] |= mask;
            }
        }
    }

    /// Whether any tile of `area` is marked.
    #[inline]
    fn touches(&self, area: Area) -> bool {
        if !self.any {
            return false;
        }
        let (x, y) = self.span(area);
        masks(x).any(|(word, mask)| {
            y.clone()
                .any(|row| self.bits[row * self.words + word] & mask != 0)
        })
    }

    /// Marks the tiles of `area` that are marked in `other`.
    #[inline]
    fn mark_shared(&mut self, area: Area, other: &Tiles) {
        if !other.any {
            return;
        }
        let (x, y) = self.span(area);
        for (word, mask) in masks(x) {
            for row in y.clone() {
                let shared = other.bits[row * self.words + word] & mask;
                self.any |= shared != 0;
                self.bits[row * self.words + word] |= shared;
            }
        }
    }

    fn mark_all(&mut self, other: &Tiles) {
        if !other.any {
            return;
        }
        self.any = true;
        for (word, &shared) in self.bits.iter_mut().zip(&other.bits) {
            *word |= shared;
        }
    }

    /// Rectangles that cover every marked tile, at most `most` of them, none overlapping.
    fn rectangles(&self, most: usize, width: u32, height: u32) -> Vec<Area> {
        if !self.any {
            return Vec::new();
        }
        // Runs of tiles, joined with the run above they touch (in tiles; x1, y1 exclusive).
        let mut found: Vec<Area> = Vec::new();
        for row in 0..self.rows {
            if self.bits[row * self.words..(row + 1) * self.words]
                .iter()
                .all(|&word| word == 0)
            {
                continue;
            }
            let mut x = 0;
            while x < self.columns {
                if !self.get(x, row) {
                    x += 1;
                    continue;
                }
                let start = x;
                while x < self.columns && self.get(x, row) {
                    x += 1;
                }
                let run = Area {
                    x0: start as u32,
                    y0: row as u32,
                    x1: x as u32,
                    y1: row as u32 + 1,
                };
                match found
                    .iter_mut()
                    .find(|a| a.y1 >= run.y0 && a.x0 < run.x1 && run.x0 < a.x1)
                {
                    Some(above) => *above = above.union(run),
                    None => found.push(run),
                }
            }
        }
        join(&mut found, most);
        found
            .into_iter()
            .map(|a| Area {
                x0: a.x0 << TILE_SHIFT,
                y0: a.y0 << TILE_SHIFT,
                x1: (a.x1 << TILE_SHIFT).min(width),
                y1: (a.y1 << TILE_SHIFT).min(height),
            })
            .collect()
    }
}

/// What joining two rectangles draws for nothing, in tiles; less than nothing if they overlap.
fn waste(a: Area, b: Area) -> i64 {
    if !a.intersect(b).is_empty() {
        return -1;
    }
    let size = |a: Area| i64::from(a.x1 - a.x0) * i64::from(a.y1 - a.y0);
    size(a.union(b)) - size(a) - size(b)
}

/// Joins the rectangles that overlap, and then the pair that wastes least, while there are more
/// than `most`. Turu: each keeps which one after it goes with it best, and only those a join
/// changes are looked for again. (The same are joined as by going through all pairs for every
/// join, which took 2.3 ms with 192 rectangles and 19 ms with 384 in the Android emulator on an
/// M5, now 0.3 and 1.4 ms; a picture does this two to four times.)
fn join(found: &mut Vec<Area>, most: usize) {
    /// The best to join with `found[i]` of those after it: what it wastes, and which.
    fn best(found: &[Area], i: usize) -> (i64, usize) {
        (i + 1..found.len())
            .map(|j| (waste(found[i], found[j]), j))
            .min()
            .unwrap_or((i64::MAX, usize::MAX))
    }
    let mut bests: Vec<_> = (0..found.len()).map(|i| best(found, i)).collect();
    while let Some((i, &(least, j))) = bests.iter().enumerate().min_by_key(|(_, best)| best.0)
        && j < found.len()
        && (least < 0 || found.len() > most)
    {
        let other = found.swap_remove(j);
        found[i] = found[i].union(other);
        bests.pop();
        // `found[i]` is another now, and so is `found[j]`: what was the last, if that wasn't it.
        let last = found.len();
        for k in 0..last {
            if k == i || k == j || [i, j, last].contains(&bests[k].1) {
                bests[k] = best(found, k);
                continue;
            }
            for changed in [i, j] {
                if k < changed && changed < last {
                    bests[k] = bests[k].min((waste(found[k], found[changed]), changed));
                }
            }
        }
    }
}

/// How one unit takes part in a list to be drawn: whole, or clipped to rectangle `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Part {
    pub unit: u32,
    pub clip: Option<u8>,
}

/// What to draw for a picture.
#[derive(Debug, Default)]
pub(super) struct Picture {
    /// Repairs of the base, first: rectangles to clear in it and what to draw there. (The
    /// whole target, unclipped, for a new base.)
    pub base: Option<(Vec<Area>, Vec<Part>)>,
    /// Rectangles of the frame to clear, and what to draw over the base.
    pub clears: Vec<Area>,
    pub parts: Vec<Part>,
}

/// What was decided for a picture.
#[derive(Debug)]
pub(super) enum Decision {
    /// Draw the whole list as usual (the base stays as it is).
    Whole,
    Over(Picture),
}

#[derive(Clone, Copy)]
struct Entry {
    hash: u64,
    area: Area,
}

/// The base's commands and what is known about the moving ones.
pub(super) struct Still {
    width: u32,
    height: u32,
    integrated: bool,
    /// The still commands in their order; `None`: changed or gone since the last survey.
    entries: Vec<Option<Entry>>,
    /// Where each hash is in `entries` (the first, if it's there more than once).
    index: FnvHashMap<u64, u32>,
    /// Where the base isn't what `entries` draw.
    stale: Tiles,
    moving: Tiles,
    full: Tiles,
    /// The commands that weren't still at the last survey.
    surveyed: FnvHashSet<u64>,
    surveyed_at: Option<Instant>,
    pictures: u32,
    has_base: bool,
    /// How often in a row it was left alone because it saved little, and until when it is.
    poor: u32,
    quiet_until: Option<Instant>,
    /// Pictures in a row that were drawn whole although there is a base.
    useless: u32,
}

impl Still {
    /// (`integrated`: the graphics are the processor's own.)
    pub fn new(width: u32, height: u32, integrated: bool) -> Self {
        Self {
            width,
            height,
            integrated,
            entries: Vec::new(),
            index: FnvHashMap::default(),
            stale: Tiles::new(width, height),
            moving: Tiles::new(width, height),
            full: Tiles::new(width, height),
            surveyed: FnvHashSet::default(),
            surveyed_at: None,
            pictures: 0,
            has_base: false,
            poor: 0,
            quiet_until: None,
            useless: 0,
        }
    }

    /// Whether to look at this picture at all (`commands`: how many it has).
    pub fn wants(&self, commands: usize, now: Instant) -> bool {
        (commands >= MIN_COMMANDS || always())
            && self.quiet_until.is_none_or(|until| now >= until)
            // (Without a base there is nothing to do between two surveys.)
            && (self.has_base || self.due(now))
    }

    fn due(&self, now: Instant) -> bool {
        self.surveyed_at.is_none_or(|at| {
            (self.pictures >= 2 || !self.has_base)
                && (now.saturating_duration_since(at) >= SURVEY_AFTER || always())
        })
    }

    /// One command in how many has to be saved. (Looking at them costs the processor something;
    /// not drawing them saves much more where the GPU is what everything waits for.)
    fn share(&self) -> usize {
        if self.integrated { 8 } else { 3 }
    }

    /// It saves little here: start over, after a while.
    fn rest(&mut self, now: Instant) {
        let poor = self.poor;
        self.forget();
        self.poor = poor + 1;
        if !always() {
            self.quiet_until = Some(now + QUIET * (1 << poor.min(QUIET_DOUBLINGS)));
        }
    }

    /// Where the picture decided last is drawn over the base.
    pub fn touched(&mut self) -> Vec<Area> {
        self.moving.mark_all(&self.full);
        self.moving.rectangles(MAX_CLIPS, self.width, self.height)
    }

    /// The base is gone (its texture was given up): start over.
    pub fn forget(&mut self) {
        *self = Self::new(self.width, self.height, self.integrated);
    }

    /// Finds the entries that are drawn again, in the same order: `matched[unit]`. The entries
    /// that aren't are dropped and their areas become stale.
    fn match_entries(&mut self, units: &[Unit]) -> Vec<bool> {
        let mut matched = vec![false; units.len()];
        // Which entry each unit could be (`u32::MAX`: none).
        let mut at = Vec::new();
        let mut next = 0;
        let mut ordered = true;
        for (i, unit) in units.iter().enumerate() {
            let Some(hash) = unit.hash else {
                at.push(u32::MAX);
                continue;
            };
            while next < self.entries.len() && self.entries[next].is_none() {
                next += 1;
            }
            if self
                .entries
                .get(next)
                .is_some_and(|e| e.is_some_and(|e| e.hash == hash))
            {
                at.push(next as u32);
                next += 1;
                continue;
            }
            let found = self
                .index
                .get(&hash)
                .copied()
                .filter(|&n| self.entries[n as usize].is_some_and(|e| e.hash == hash));
            match found {
                Some(n) if n as usize >= next => {
                    at.push(n);
                    next = n as usize + 1;
                }
                Some(n) => {
                    // It's drawn later than before: which order to keep is found below.
                    ordered = false;
                    at.push(n);
                }
                None => at.push(u32::MAX),
            }
            let _ = i;
        }
        if ordered {
            for (i, &n) in at.iter().enumerate() {
                matched[i] = n != u32::MAX;
            }
        } else {
            for i in longest_increasing(&at) {
                matched[i] = true;
            }
        }
        let mut used = vec![false; self.entries.len()];
        for (i, &n) in at.iter().enumerate() {
            if matched[i] {
                used[n as usize] = true;
            }
        }
        for (entry, used) in self.entries.iter_mut().zip(used) {
            if !used && let Some(gone) = entry.take() {
                self.stale.mark(gone.area);
            }
        }
        matched
    }

    /// Finds what is drawn in full: where the base is wrong, and where something still is above
    /// something that moves. Returns rectangles over that, and how many still commands lie
    /// outside them.
    fn full_areas(&mut self, units: &[Unit], still: &[bool]) -> (Vec<Area>, usize) {
        self.moving.clear();
        self.full.clear();
        self.full.mark_all(&self.stale);
        for (unit, &still) in units.iter().zip(still) {
            if still {
                self.full.mark_shared(unit.area, &self.moving);
            } else {
                self.moving.mark(unit.area);
            }
        }
        let clears = self.full.rectangles(MAX_CLIPS, self.width, self.height);
        for &clear in &clears {
            self.full.mark(clear);
        }
        let saved = units
            .iter()
            .zip(still)
            .filter(|&(unit, &still)| still && !self.full.touches(unit.area))
            .count();
        (clears, saved)
    }

    /// Decides how to draw a picture with these commands.
    pub fn picture(&mut self, units: &[Unit], now: Instant) -> Decision {
        let everything = Area {
            x0: 0,
            y0: 0,
            x1: self.width,
            y1: self.height,
        };
        let due = self.due(now);
        self.pictures += 1;
        let mut still = self.match_entries(units);
        let mut base = None;
        if due {
            let first = self.surveyed_at.is_none();
            self.surveyed_at = Some(now);
            self.pictures = 0;
            let mut seen = FnvHashSet::default();
            let mut added = false;
            let mut wrong = std::mem::replace(&mut self.stale, Tiles::new(self.width, self.height));
            for (unit, still) in units.iter().zip(&mut still) {
                if let Some(hash) = unit.hash
                    && !*still
                    && !unit.area.is_empty()
                {
                    if self.surveyed.contains(&hash) {
                        *still = true;
                        added = true;
                        wrong.mark(unit.area);
                    } else {
                        seen.insert(hash);
                    }
                }
            }
            self.surveyed = seen;
            if added || wrong.any {
                self.entries.clear();
                self.index.clear();
                for (unit, _) in units.iter().zip(&still).filter(|&(_, &still)| still) {
                    let hash = unit.hash.expect("a still command has a hash");
                    self.index.entry(hash).or_insert(self.entries.len() as u32);
                    self.entries.push(Some(Entry {
                        hash,
                        area: unit.area,
                    }));
                }
            }
            let kept = still.iter().filter(|&&still| still).count();
            // What a picture would save with the base repaired.
            let saved = if first {
                0
            } else {
                self.full_areas(units, &still).1
            };
            if !first && (kept == 0 || (saved * self.share() < units.len() && !always())) {
                self.rest(now);
                return Decision::Whole;
            }
            if wrong.any && kept > 0 {
                let whole = !self.has_base || wrong.count() * 2 > wrong.columns * wrong.rows;
                let clears = if whole {
                    vec![everything]
                } else {
                    wrong.rectangles(MAX_CLIPS, self.width, self.height)
                };
                // (They may have been joined to one that is everything: a new base as well.)
                let whole = clears.as_slice() == [everything];
                let mut parts = Vec::new();
                for (n, unit) in units.iter().enumerate() {
                    if !still[n] || unit.area.is_empty() {
                        continue;
                    }
                    if whole {
                        parts.push(Part {
                            unit: n as u32,
                            clip: None,
                        });
                    } else {
                        push_clipped(&mut parts, n, unit.area, &clears);
                    }
                }
                self.has_base = true;
                base = Some((clears, parts));
            }
        }
        if !self.has_base {
            return Decision::Whole;
        }
        let (clears, saved) = self.full_areas(units, &still);
        if base.is_none() && saved * (self.share() + 1) < units.len() && !always() {
            // Most of it would be drawn anyway.
            self.useless += 1;
            if self.useless >= USELESS_PICTURES {
                self.rest(now);
            }
            return Decision::Whole;
        }
        self.useless = 0;
        if base.is_none() {
            self.poor = 0;
        }
        let mut parts = Vec::with_capacity(units.len() - saved);
        for (n, unit) in units.iter().enumerate() {
            if unit.area.is_empty() {
                continue;
            }
            if !still[n] {
                parts.push(Part {
                    unit: n as u32,
                    clip: None,
                });
            } else if self.full.touches(unit.area) {
                push_clipped(&mut parts, n, unit.area, &clears);
            }
        }
        Decision::Over(Picture {
            base,
            clears,
            parts,
        })
    }
}

/// Joins the areas that overlap.
pub(super) fn without_overlaps(mut areas: Vec<Area>) -> Vec<Area> {
    let mut i = 0;
    while i < areas.len() {
        let overlapping = (i + 1..areas.len()).find(|&j| !areas[i].intersect(areas[j]).is_empty());
        match overlapping {
            Some(j) => {
                let other = areas.swap_remove(j);
                areas[i] = areas[i].union(other);
                i = 0;
            }
            None => i += 1,
        }
    }
    areas
}

fn push_clipped(parts: &mut Vec<Part>, unit: usize, area: Area, clips: &[Area]) {
    for (n, &clip) in clips.iter().enumerate() {
        if !area.intersect(clip).is_empty() {
            parts.push(Part {
                unit: unit as u32,
                clip: Some(n as u8),
            });
        }
    }
}

/// The indices of a longest strictly increasing subsequence (`u32::MAX`: not part of it).
fn longest_increasing(values: &[u32]) -> Vec<usize> {
    let mut tails: Vec<usize> = Vec::new();
    let mut before: Vec<usize> = vec![usize::MAX; values.len()];
    for (i, &value) in values.iter().enumerate() {
        if value == u32::MAX {
            continue;
        }
        let place = tails.partition_point(|&t| values[t] < value);
        if place > 0 {
            before[i] = tails[place - 1];
        }
        if place == tails.len() {
            tails.push(i);
        } else {
            tails[place] = i;
        }
    }
    let mut chain = Vec::with_capacity(tails.len());
    let mut i = tails.last().copied().unwrap_or(usize::MAX);
    while i != usize::MAX {
        chain.push(i);
        i = before[i];
    }
    chain.reverse();
    chain
}

/// Mixes words into a hash; for telling commands apart, not for tables under attack.
#[derive(Clone, Copy)]
pub(crate) struct Mixer(u64);

impl Mixer {
    pub fn new(kind: u64) -> Self {
        Self(0x9E37_79B9_7F4A_7C15 ^ kind.wrapping_mul(0xD6E8_FEB8_6659_FD93))
    }

    #[inline]
    pub fn add(&mut self, word: u64) {
        let product = u128::from(self.0 ^ word) * u128::from(0xA076_1D64_78BD_642Fu64);
        self.0 = (product as u64) ^ ((product >> 64) as u64) ^ word.rotate_left(23);
    }

    pub fn finish(mut self) -> u64 {
        self.add(0xE703_7ED1_A0B4_28DB);
        self.0
    }
}

pub(super) fn to_rect(area: Area) -> LayerRect {
    LayerRect {
        x: area.x0,
        y: area.y0,
        width: area.x1 - area.x0,
        height: area.y1 - area.y0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 320;
    const H: u32 = 200;

    /// A command of the model: paints `color` over part of what's there, or mixes with it.
    #[derive(Clone, Copy, PartialEq)]
    struct Paint {
        id: u64,
        area: Area,
        mix: bool,
        known: bool,
    }

    fn paint(canvas: &mut [u64], p: &Paint, clip: Option<Area>) {
        let area = clip.map_or(p.area, |c| c.intersect(p.area));
        if area.is_empty() {
            return;
        }
        for y in area.y0..area.y1 {
            for x in area.x0..area.x1 {
                // (Every third pixel is transparent, as shapes are.)
                if (x + y + p.id as u32) % 3 == 0 {
                    continue;
                }
                let at = &mut canvas[(y * W + x) as usize];
                *at = if p.mix {
                    at.wrapping_mul(31).wrapping_add(p.id)
                } else {
                    p.id
                };
            }
        }
    }

    fn clear(canvas: &mut [u64], area: Area) {
        for y in area.y0..area.y1 {
            for x in area.x0..area.x1 {
                canvas[(y * W + x) as usize] = 0;
            }
        }
    }

    /// Plays a stage of paints that come, go, move and change places, and compares every
    /// picture with drawing the whole list.
    #[test]
    fn pictures_over_the_base_are_the_whole_list() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut random = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32 % n.max(1)
        };
        let (mut over, mut repaired, mut saved) = (0, 0, 0);
        for game in 0..12u32 {
            let mut next_id = 1;
            let mut new = |random: &mut dyn FnMut(u32) -> u32| {
                next_id += 1;
                let (w, h) = if random(12) == 0 {
                    (W, H)
                } else {
                    (4 + random(60), 4 + random(50))
                };
                let (x, y) = (random(W + 1 - w.min(W)), random(H + 1 - h.min(H)));
                Paint {
                    id: next_id,
                    area: Area {
                        x0: x,
                        y0: y,
                        x1: x + w,
                        y1: y + h,
                    },
                    mix: random(2) == 0,
                    known: random(60) != 0,
                }
            };
            let mut stage: Vec<Paint> = (0..80 + random(60)).map(|_| new(&mut random)).collect();
            let mut keeper = Still::new(W, H, game % 2 == 0);
            let mut base = vec![0u64; (W * H) as usize];
            let start = Instant::now();
            for picture in 0..260u32 {
                // A few move every picture, others now and then; some come, go or change order.
                let movers = 1 + game as usize % 7;
                for m in 0..movers {
                    let at = m * 11 % stage.len();
                    stage[at] = new(&mut random);
                }
                if random(4) == 0 {
                    let at = random(stage.len() as u32) as usize;
                    match random(4) {
                        0 => stage.insert(at, new(&mut random)),
                        1 if stage.len() > 60 => drop(stage.remove(at)),
                        2 => {
                            let one = stage.remove(at);
                            stage.insert(random(stage.len() as u32) as usize, one);
                        }
                        _ => stage[at] = new(&mut random),
                    }
                }
                let units: Vec<Unit> = stage
                    .iter()
                    .enumerate()
                    .map(|(i, p)| Unit {
                        start: i as u32,
                        end: i as u32,
                        hash: p.known.then_some(p.id),
                        area: p.area,
                    })
                    .collect();
                let mut expected = vec![0u64; (W * H) as usize];
                for p in &stage {
                    paint(&mut expected, p, None);
                }
                let now = start + Duration::from_millis(u64::from(picture) * 40);
                if !keeper.wants(1000, now) {
                    continue;
                }
                match keeper.picture(&units, now) {
                    Decision::Whole => {}
                    Decision::Over(plan) => {
                        over += 1;
                        if let Some((clears, parts)) = &plan.base {
                            repaired += 1;
                            // (`Surface::draw_stage` takes one that covers everything for a new
                            // base: its parts have no clips.)
                            let all = Area {
                                x0: 0,
                                y0: 0,
                                x1: W,
                                y1: H,
                            };
                            let new = clears.as_slice() == [all];
                            assert!(!new || parts.iter().all(|part| part.clip.is_none()));
                            for &c in clears {
                                clear(&mut base, c);
                            }
                            for part in parts {
                                let clip = part.clip.map(|n| clears[n as usize]);
                                paint(&mut base, &stage[part.unit as usize], clip);
                            }
                        }
                        let mut canvas = base.clone();
                        for &c in &plan.clears {
                            clear(&mut canvas, c);
                        }
                        for part in &plan.parts {
                            let clip = part.clip.map(|n| plan.clears[n as usize]);
                            paint(&mut canvas, &stage[part.unit as usize], clip);
                        }
                        assert!(canvas == expected, "game {game}, picture {picture}");
                        saved += stage.len().saturating_sub(plan.parts.len());
                    }
                }
            }
        }
        assert!(over > 300, "{over}");
        assert!(repaired > 60, "{repaired}");
        assert!(saved > 5_000, "{saved}");
    }

    /// A thin frame around the stage is few tiles, but the one rectangle around it is all of it.
    #[test]
    fn repairs_that_join_to_the_whole_stage_are_a_new_base() {
        let everything = Area {
            x0: 0,
            y0: 0,
            x1: W,
            y1: H,
        };
        let unit = |n: u32, area: Area| Unit {
            start: n,
            end: n,
            hash: Some(u64::from(n) + 1),
            area,
        };
        let mut units: Vec<Unit> = (0..80).map(|n| unit(n, everything)).collect();
        let mut keeper = Still::new(W, H, false);
        let start = Instant::now();
        let mut joined = 0;
        for picture in 0..60u32 {
            if picture == 20 {
                units.push(unit(
                    100,
                    Area {
                        y1: 1,
                        ..everything
                    },
                ));
                units.push(unit(
                    101,
                    Area {
                        x1: 1,
                        ..everything
                    },
                ));
                units.push(unit(
                    102,
                    Area {
                        x0: W - 1,
                        ..everything
                    },
                ));
            }
            let now = start + Duration::from_millis(u64::from(picture) * 100);
            if !keeper.wants(1000, now) {
                continue;
            }
            if let Decision::Over(plan) = keeper.picture(&units, now)
                && let Some((clears, parts)) = plan.base
                && picture >= 20
            {
                assert_eq!(clears, [everything]);
                assert_eq!(parts.len(), units.len());
                assert!(parts.iter().all(|part| part.clip.is_none()));
                joined += 1;
            }
        }
        assert_eq!(joined, 1);
    }

    #[test]
    fn rectangles_cover_every_marked_tile_and_do_not_overlap() {
        let mut seed = 99u64;
        for round in 0..200 {
            let mut tiles = Tiles::new(1920, 1080);
            for _ in 0..1 + round % 40 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let (x, y) = ((seed >> 20) as u32 % 1900, (seed >> 40) as u32 % 1060);
                tiles.mark(Area {
                    x0: x,
                    y0: y,
                    x1: (x + 60).min(1920),
                    y1: (y + 90).min(1080),
                });
            }
            let found = tiles.rectangles(12, 1920, 1080);
            assert!(found.len() <= 12);
            for (i, a) in found.iter().enumerate() {
                assert!(found[i + 1..].iter().all(|b| a.intersect(*b).is_empty()));
            }
            for row in 0..tiles.rows {
                for column in 0..tiles.columns {
                    if tiles.get(column, row) {
                        let (x, y) = (column as u32 * 16, row as u32 * 16);
                        assert!(
                            found
                                .iter()
                                .any(|a| a.x0 <= x && x < a.x1 && a.y0 <= y && y < a.y1)
                        );
                    }
                }
            }
        }
    }

    /// `join` as it was: every pair is looked at again for every join.
    fn join_by_all_pairs(found: &mut Vec<Area>, most: usize) {
        loop {
            let pairs = (0..found.len()).flat_map(|i| (i + 1..found.len()).map(move |j| (i, j)));
            let Some((least, i, j)) = pairs.map(|(i, j)| (waste(found[i], found[j]), i, j)).min()
            else {
                break;
            };
            if least >= 0 && found.len() <= most {
                break;
            }
            let other = found.swap_remove(j);
            found[i] = found[i].union(other);
        }
    }

    #[test]
    fn joining_takes_the_same_pairs_as_looking_at_all_of_them() {
        let mut seed = 7u64;
        let mut random = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32 % n
        };
        for round in 0..240u32 {
            // Few and many, single tiles and bigger ones, that overlap or don't; a third of
            // them in a regular grid, where many pairs waste the same.
            let count = [0, 1, 2, 13, 40, 90][round as usize % 6];
            let size = 1 + round % 5;
            let mut found: Vec<Area> = (0..count)
                .map(|n| {
                    let (x, y) = if round / 6 % 3 == 0 {
                        (n % 10 * 6, n / 10 * 6)
                    } else {
                        (random(110), random(60))
                    };
                    Area {
                        x0: x,
                        y0: y,
                        x1: x + 1 + random(size),
                        y1: y + 1 + random(size),
                    }
                })
                .collect();
            let mut expected = found.clone();
            let most = if round / 6 % 4 == 0 { 3 } else { MAX_CLIPS };
            join(&mut found, most);
            join_by_all_pairs(&mut expected, most);
            assert_eq!(found, expected, "round {round}");
            assert!(found.len() <= most);
        }
    }

    #[test]
    fn increasing_runs_are_the_longest() {
        assert_eq!(
            longest_increasing(&[5, 0, 1, u32::MAX, 2, 4, 3]),
            [1, 2, 4, 6]
        );
        assert!(longest_increasing(&[u32::MAX, u32::MAX]).is_empty());
        assert_eq!(longest_increasing(&[7, 7, 7]).len(), 1);
    }
}
