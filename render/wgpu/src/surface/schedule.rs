//! AQW build: the order the commands of one target are drawn in.
//!
//! An overlay (or any other blend the GPU can't do by itself) reads what is under it, so the
//! render pass has to end before it: the pixels under it are copied, and a new pass begins. In
//! the order of the display list that is a pass for nearly every overlay, and a crowded room
//! has 500 to 1,000 of them in every picture: most of a picture's cost, on the CPU (each pass
//! is recorded, validated and translated) and on small GPUs.
//!
//! But two commands that touch different pixels can be drawn in either order. So each command
//! is given a level: a plain draw goes to the highest level of anything before it that it may
//! overlap; a blend that reads its backdrop goes one level higher than that. A level is one
//! pass: first the backdrops of its blends are copied (nothing in their level touches them
//! before they are drawn), then the blends are drawn, then the level's plain draws, in their
//! old order. The passes are then as many as the longest pile of blends lying on each other,
//! not as many as there are blends. Any two commands that may touch the same pixel keep their
//! order, so every pixel sees the same operations in the same order: the same picture.
//!
//! What a command touches is a rectangle that contains it (the bounds a blend layer is sized
//! by, with the same margin), rounded out to tiles; what isn't known is the whole target. A
//! mask with what it masks is one command (it uses the stencil from its first draw to its
//! last). What can't be moved at all (blends that act on a parent layer, blends inside masks,
//! blends without a page) splits the list: what's before it stays before it.

/// A rectangle in target pixels, clipped to the target; empty if `x0 >= x1` or `y0 >= y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Area {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Area {
    pub const EMPTY: Self = Self {
        x0: 0,
        y0: 0,
        x1: 0,
        y1: 0,
    };

    pub fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }
}

/// What starts at an index of the command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Item {
    /// Draws within the area, up to and including command `end`.
    Draw { end: usize, area: Area },
    /// Reads and writes the area.
    Backdrop { area: Area },
    /// Commands up to and including `end` stay where they are.
    Fixed { end: usize },
}

/// How a command of the new order is to be drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// A plain draw: goes on in the pass there is.
    Draw,
    /// The first blend of a level: its pass begins.
    First,
    /// Another blend of the level: its backdrop is copied before the same pass.
    Next,
    /// Not part of a level: drawn as without a schedule.
    Fixed,
}

/// Tiles are 1 << this pixels a side. The parts of a figure lie close together: with tiles of
/// 32 pixels, blends that don't touch were often taken to, and got a pass each (Yulgar's inn:
/// 272 passes a picture, 214 with these). Smaller ones find little more.
const TILE_SHIFT: u32 = 3;
/// So many tiles of a row are looked at together.
const RUN: usize = 16;
/// The highest level there is room for; a longer pile is split.
const MOST: u8 = u8::MAX - 1;

/// Rounds areas out to 32 pixels, as it was before the tiles were small.
fn coarse() -> bool {
    static COARSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *COARSE.get_or_init(|| std::env::var_os("RUFFLE_NO_SMALL_TILES").is_some())
}

/// `[count]`: all bits of the first `count` tiles of a run.
static MASKS: [[u8; RUN]; RUN + 1] = {
    let mut masks = [[0; RUN]; RUN + 1];
    let mut count = 0;
    while count <= RUN {
        let mut tile = 0;
        while tile < count {
            masks[count][tile] = u8::MAX;
            tile += 1;
        }
        count += 1;
    }
    masks
};

/// The levels of what was drawn so far, per tile (the highest).
#[derive(Default)]
struct Tiles {
    /// Row by row, with a run more at the end of each: a run may begin at any tile.
    levels: Vec<u8>,
    columns: usize,
    rows: usize,
    /// Every tile is at least at this level (what covers all of them only notes it here).
    floor: u8,
    /// The highest level there is.
    top: u8,
    coarse: bool,
}

impl Tiles {
    fn reset(&mut self, width: u32, height: u32) {
        self.columns = (width.max(1) as usize).div_ceil(1 << TILE_SHIFT);
        self.rows = (height.max(1) as usize).div_ceil(1 << TILE_SHIFT);
        self.coarse = coarse();
        self.clear();
    }

    /// Nothing is drawn yet.
    fn clear(&mut self) {
        self.levels.clear();
        self.levels.resize(self.stride() * self.rows, 0);
        (self.floor, self.top) = (0, 0);
    }

    fn stride(&self) -> usize {
        self.columns + RUN
    }

    /// Places a command that covers `area`, `step` levels above what it may overlap, and
    /// returns its level.
    fn place(&mut self, area: Area, step: u8) -> u8 {
        if area.is_empty() {
            return 0;
        }
        let mut x0 = (area.x0 >> TILE_SHIFT) as usize;
        let mut x1 = ((area.x1 - 1) >> TILE_SHIFT) as usize + 1;
        let mut y0 = (area.y0 >> TILE_SHIFT) as usize;
        let mut y1 = ((area.y1 - 1) >> TILE_SHIFT) as usize + 1;
        if self.coarse {
            (x0, y0) = (x0 & !3, y0 & !3);
            (x1, y1) = (x1.next_multiple_of(4), y1.next_multiple_of(4));
        }
        (x1, y1) = (x1.min(self.columns), y1.min(self.rows));
        if x0 >= x1 || y0 >= y1 {
            return 0;
        }
        if (x0, y0, x1, y1) == (0, 0, self.columns, self.rows) {
            self.top += step;
            self.floor = self.top;
            return self.top;
        }
        let stride = self.stride();
        let covered = y0 * stride..y1 * stride;
        // (The runs of a row, the last with the tiles that are left.)
        let runs = (x1 - x0).div_ceil(RUN);
        let last = &MASKS[x1 - x0 - (runs - 1) * RUN];
        let highest_of = |most: &[u8; RUN]| most.iter().fold(0, |a: u8, &b| a.max(b));
        let mut most = [self.floor; RUN];
        for row in self.levels[covered.clone()].chunks_exact(stride) {
            let (row, _) = row[x0..].as_chunks::<RUN>();
            for run in &row[..runs - 1] {
                for tile in 0..RUN {
                    most[tile] = most[tile].max(run[tile]);
                }
            }
            for tile in 0..RUN {
                most[tile] = most[tile].max(row[runs - 1][tile] & last[tile]);
            }
            // (There is nothing higher to find. Not worth asking in a small area.)
            if runs > 2 && highest_of(&most) == self.top {
                break;
            }
        }
        let level = highest_of(&most) + step;
        if level <= self.floor {
            return level;
        }
        self.top = self.top.max(level);
        // (No tile there is above `level`.)
        for row in self.levels[covered].chunks_exact_mut(stride) {
            let (row, _) = row[x0..].as_chunks_mut::<RUN>();
            for run in &mut row[..runs - 1] {
                *run = [level; RUN];
            }
            for tile in 0..RUN {
                row[runs - 1][tile] = row[runs - 1][tile].max(level & last[tile]);
            }
        }
        level
    }
}

/// A command (or a mask with all that's in it) and where it goes.
#[derive(Clone, Copy)]
struct Unit {
    start: u32,
    end: u32,
    /// Twice the level, plus one for a plain draw: a level's blends come before its draws.
    key: u32,
}

/// On a graphics card, merging a pass saves the processor about what moving this many commands
/// costs it.
const COMMANDS_PER_PASS: usize = 100;
/// A list this long whose order wasn't worth changing isn't planned again for a while.
const LONG_LIST: usize = 2048;
const LET_BE: std::time::Duration = std::time::Duration::from_millis(400);

// Turu: single TLS slot to stay within Android Bionic's 128 pthread_key_t limit.
#[derive(Default)]
struct ScheduleTls {
    let_be_until: std::cell::Cell<Option<std::time::Instant>>,
    tiles: std::cell::RefCell<Tiles>,
}

thread_local! {
    static TLS: ScheduleTls = ScheduleTls::default();
}

/// Whether to `plan` the stage's list of `count` commands (see `LET_BE`).
pub(super) fn worth_planning(count: usize) -> bool {
    count < LONG_LIST
        || super::always()
        || TLS.with(|tls| {
            tls.let_be_until
                .get()
                .is_none_or(|until| std::time::Instant::now() >= until)
        })
}

/// The stage's list of `count` commands wasn't worth its plan.
pub(super) fn let_be(count: usize) {
    if count >= LONG_LIST {
        TLS.with(|tls| {
            tls.let_be_until
                .set(Some(std::time::Instant::now() + LET_BE))
        });
    }
}

/// Whether to use an order with that many blends in that many passes. For graphics in the
/// processor every pass less is a gain: there the GPU is what everything waits for.
fn worth_it(count: usize, blends: usize, levels: usize, integrated: bool) -> bool {
    super::always()
        || levels * 5 <= blends * 4
            && (integrated || (blends - levels) * COMMANDS_PER_PASS >= count)
}

/// Works out the new order of `count` commands (`item`: what starts at an index; whether its
/// area matters if it's a draw: before the first blend it doesn't). `None`: it would save too little.
pub(super) fn plan(
    count: usize,
    width: u32,
    height: u32,
    integrated: bool,
    mut item: impl FnMut(usize, bool) -> Item,
) -> Option<Vec<(u32, Step)>> {
    TLS.with(|tls| {
        let mut tiles = tls.tiles.borrow_mut();
        tiles.reset(width, height);
        let mut order = Vec::with_capacity(count);
        let mut window: Vec<Unit> = Vec::with_capacity(count);
        let (mut blends, mut levels) = (0usize, 0usize);
        let mut top = 0u8;
        let mut index = 0;
        while index < count {
            match item(index, top != 0) {
                Item::Draw { end, area } => {
                    let level = if top == 0 { 0 } else { tiles.place(area, 0) };
                    window.push(Unit {
                        start: index as u32,
                        end: end as u32,
                        key: u32::from(level) * 2 + 1,
                    });
                    index = end + 1;
                }
                Item::Backdrop { area } => {
                    if top == MOST {
                        levels += usize::from(top);
                        top = 0;
                        emit(&mut window, &mut order);
                        tiles.clear();
                    }
                    let level = tiles.place(area, 1);
                    if area.is_empty() {
                        // (It draws nothing.)
                        window.push(Unit {
                            start: index as u32,
                            end: index as u32,
                            key: 1,
                        });
                    } else {
                        blends += 1;
                        top = top.max(level);
                        window.push(Unit {
                            start: index as u32,
                            end: index as u32,
                            key: u32::from(level) * 2,
                        });
                    }
                    index += 1;
                }
                Item::Fixed { end } => {
                    levels += usize::from(top);
                    if top != 0 {
                        tiles.clear();
                    }
                    top = 0;
                    emit(&mut window, &mut order);
                    order.extend((index..=end).map(|i| (i as u32, Step::Fixed)));
                    index = end + 1;
                }
            }
        }
        levels += usize::from(top);
        emit(&mut window, &mut order);
        debug_assert_eq!(order.len(), count);
        worth_it(count, blends, levels, integrated).then_some(order)
    })
}

/// Moves the window's units to the new order: by level, and as they came within one.
fn emit(window: &mut Vec<Unit>, order: &mut Vec<(u32, Step)>) {
    // (A counting sort: there are few keys, and thousands of units.)
    let keys = window
        .iter()
        .map(|unit| unit.key as usize + 1)
        .max()
        .unwrap_or(0);
    let mut starts = vec![0u32; keys + 1];
    for unit in window.iter() {
        starts[unit.key as usize + 1] += 1;
    }
    for key in 0..keys {
        starts[key + 1] += starts[key];
    }
    let mut sorted = vec![
        Unit {
            start: 0,
            end: 0,
            key: 0
        };
        window.len()
    ];
    for unit in window.drain(..) {
        let at = &mut starts[unit.key as usize];
        sorted[*at as usize] = unit;
        *at += 1;
    }
    let mut last_blend = u32::MAX;
    for unit in sorted {
        if unit.key % 2 == 0 {
            let step = if last_blend == unit.key {
                Step::Next
            } else {
                Step::First
            };
            last_blend = unit.key;
            order.push((unit.start, step));
        } else {
            order.extend((unit.start..=unit.end).map(|i| (i, Step::Draw)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An item as the renderer gives it: without a draw's area where it doesn't matter.
    fn given(items: &[Item], index: usize, needed: bool) -> Item {
        match items[index] {
            Item::Draw { end, .. } if !needed => Item::Draw {
                end,
                area: Area::EMPTY,
            },
            item => item,
        }
    }

    fn area(x: u32, y: u32, w: u32, h: u32) -> Area {
        Area {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
        }
    }

    #[test]
    fn overlays_that_do_not_touch_share_a_pass() {
        // A row of figures, each a draw, a blend on it, a draw on that.
        let items: Vec<Item> = (0..30)
            .flat_map(|i| {
                let a = area(i * 64, 32, 32, 32);
                let at = i as usize * 3;
                [
                    Item::Draw { end: at, area: a },
                    Item::Backdrop { area: a },
                    Item::Draw {
                        end: at + 2,
                        area: a,
                    },
                ]
            })
            .collect();
        let order = plan(items.len(), 1920, 1080, false, |i, needed| {
            given(&items, i, needed)
        })
        .expect("a plan");
        assert_eq!(order.iter().filter(|o| o.1 == Step::First).count(), 1);
        assert_eq!(order.iter().filter(|o| o.1 == Step::Next).count(), 29);
        let of = |n: usize| (0..30).map(|i| i * 3 + n as u32).collect::<Vec<_>>();
        let expected = [of(0), of(1), of(2)].concat();
        assert_eq!(order.iter().map(|o| o.0).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn few_blends_among_many_draws_are_left_alone_on_a_card() {
        // The 120 player room: 146 passes less, for moving 22 thousand commands.
        assert!(!worth_it(22_000, 480, 334, false));
        assert!(worth_it(22_000, 480, 334, true));
        // A busy Yulgar.
        assert!(worth_it(8_700, 607, 200, false));
        assert!(worth_planning(22_000));
        let_be(300);
        assert!(worth_planning(22_000));
        let_be(22_000);
        assert!(!worth_planning(22_000) && worth_planning(300));
        TLS.with(|tls| tls.let_be_until.set(None));
    }

    #[test]
    fn a_pile_of_overlays_is_left_alone() {
        let items = vec![
            Item::Backdrop {
                area: area(10, 10, 50, 50)
            };
            20
        ];
        assert!(
            plan(items.len(), 640, 480, false, |i, needed| given(
                &items, i, needed
            ))
            .is_none()
        );
    }

    #[test]
    fn a_pile_higher_than_there_are_levels_keeps_its_order() {
        // Two piles side by side.
        let items: Vec<Item> = (0..1500)
            .map(|i| Item::Backdrop {
                area: area(i % 2 * 100, 10, 50, 50),
            })
            .collect();
        let order = plan(items.len(), 640, 480, false, |i, needed| {
            given(&items, i, needed)
        })
        .expect("a plan");
        for side in 0..2 {
            let pile: Vec<u32> = order
                .iter()
                .map(|o| o.0)
                .filter(|i| i % 2 == side)
                .collect();
            assert!(pile.len() == 750 && pile.is_sorted());
        }
        assert!((750..755).contains(&order.iter().filter(|o| o.1 == Step::First).count()));
    }

    #[test]
    fn what_stays_put_splits_the_list_and_groups_stay_whole() {
        let mut items = Vec::new();
        for i in 0..10u32 {
            items.push(Item::Backdrop {
                area: area(i * 40, 0, 16, 16),
            });
        }
        items.push(Item::Fixed { end: 11 });
        items.push(Item::Fixed { end: 11 });
        // A mask of four commands.
        items.push(Item::Draw {
            end: 15,
            area: area(0, 0, 16, 16),
        });
        items.extend([Item::Fixed { end: 99 }; 3]);
        for i in 0..10u32 {
            items.push(Item::Backdrop {
                area: area(i * 40, 0, 16, 16),
            });
        }
        let order = plan(items.len(), 640, 480, false, |i, needed| {
            given(&items, i, needed)
        })
        .expect("a plan");
        let indices: Vec<u32> = order.iter().map(|o| o.0).collect();
        assert_eq!(indices[..16], (0..16).collect::<Vec<_>>());
        assert_eq!(order[10].1, Step::Fixed);
        assert_eq!(
            order[12..16].iter().map(|o| o.1).collect::<Vec<_>>(),
            [Step::Draw; 4]
        );
        assert_eq!(order.iter().filter(|o| o.1 == Step::First).count(), 2);
        // (The blend on the mask and the nine beside it: level one, together.)
        assert_eq!(indices[16..], (16..26).collect::<Vec<_>>());
    }

    /// The runs find the level that looking at every tile finds.
    #[test]
    fn runs_of_tiles_give_what_each_tile_would() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32 % n
        };
        for round in 0..60 {
            let (width, height) = (1 + random(900), 1 + random(700));
            let mut tiles = Tiles::default();
            tiles.reset(width, height);
            tiles.coarse = round % 2 == 1;
            let size = if tiles.coarse { 32 } else { 1 << TILE_SHIFT };
            let columns = width.div_ceil(size);
            let mut plain = vec![0u8; (columns * height.div_ceil(size)) as usize];
            for _ in 0..600 {
                let most = [12, 90, 900][random(3) as usize];
                let a = area(
                    random(width),
                    random(height),
                    1 + random(most),
                    1 + random(most),
                )
                .intersect(area(0, 0, width, height));
                let step = u8::from(random(3) == 0);
                let covered: Vec<usize> = (a.y0 / size..a.y1.div_ceil(size))
                    .flat_map(|y| {
                        (a.x0 / size..a.x1.div_ceil(size)).map(move |x| (y * columns + x) as usize)
                    })
                    .collect();
                let level = covered.iter().map(|&at| plain[at]).max().unwrap_or(0) + step;
                covered.iter().for_each(|&at| plain[at] = level);
                assert_eq!(tiles.place(a, step), level, "{a:?} of {width} x {height}");
            }
        }
    }

    /// Many random lists: any two commands that overlap keep their order, a blend is never in
    /// the pass of something under it, and every command is there once.
    #[test]
    fn overlapping_commands_keep_their_order() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut random = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32 % n
        };
        let mut planned = 0;
        for round in 0..400 {
            let count = 5 + random(120) as usize;
            let size = 20 + random(200);
            let mut items = Vec::new();
            while items.len() < count {
                let at = items.len();
                let a = area(
                    random(1200),
                    random(700),
                    1 + random(size),
                    1 + random(size),
                );
                match random(20) {
                    0 if round % 3 == 0 => items.push(Item::Fixed { end: at }),
                    1 => {
                        let end = at + random(4) as usize;
                        items.extend(vec![Item::Draw { end, area: a }; end - at + 1]);
                    }
                    2..=8 => items.push(Item::Backdrop { area: a }),
                    _ => items.push(Item::Draw { end: at, area: a }),
                }
            }
            let Some(order) = plan(items.len(), 1300, 800, true, |i, needed| {
                given(&items, i, needed)
            }) else {
                continue;
            };
            planned += 1;
            let mut sorted: Vec<u32> = order.iter().map(|o| o.0).collect();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..items.len() as u32).collect::<Vec<_>>());
            // The pass each is drawn in (a blend's pass begins with the copies).
            let mut pass = 0;
            let mut places = vec![(0, 0); items.len()];
            for (at, &(index, step)) in order.iter().enumerate() {
                if matches!(step, Step::First | Step::Fixed) {
                    pass += 1;
                }
                places[index as usize] = (at, pass);
            }
            let overlaps = |a: Area, b: Area| !a.intersect(b).is_empty();
            for (i, first) in items.iter().enumerate() {
                for (j, second) in items.iter().enumerate().skip(i + 1) {
                    let of = |item: &Item| match *item {
                        Item::Draw { area, .. } | Item::Backdrop { area } => area,
                        Item::Fixed { .. } => area(0, 0, 1300, 800),
                    };
                    if !overlaps(of(first), of(second)) {
                        continue;
                    }
                    assert!(
                        places[i].0 < places[j].0,
                        "{i} {first:?} after {j} {second:?}"
                    );
                    if matches!(second, Item::Backdrop { .. }) {
                        assert!(places[i].1 < places[j].1, "{j} reads {i}'s pass");
                    }
                }
            }
        }
        assert!(planned > 200, "{planned}");
    }
}
