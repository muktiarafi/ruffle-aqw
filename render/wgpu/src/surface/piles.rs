//! AQW build: blending a whole pile of layers in one pass.
//!
//! A blend like Overlay reads what is under it, so each one used to need a pass of its own:
//! copy the backdrop, draw, wait. Blends that don't touch share a pass (see `super::schedule`),
//! but AQW's armors are drawn with dozens of overlays and multiplies ON each other, a few shapes
//! of the next body part between them: one outfit alone was 40 to 80 passes a picture.
//!
//! The layers are in atlas pages already. So the picture is divided into tiles, each tile gets
//! the list of the layers over it, and one shader (`shader_source`) takes the backdrop and
//! applies the tile's list in order, rounding to 8 bits after each layer as the target would.
//! Plain draws between two blends are drawn into a layer of their own (a group) and join the
//! list: with Flash-style edges (one sample a pixel) drawing shapes over each other and then
//! over the backdrop is the same as drawing them on it one by one, but for the last bit.
//!
//! `plan` works out the passes. In each, the tiles are blended first, then come plain draws.

use super::schedule::Area;
use std::ops::Range;

const TILE_SHIFT: u32 = 4;
/// Width and height of a tile in pixels.
pub(super) const TILE: u32 = 1 << TILE_SHIFT;
/// The backdrop is copied in rectangles made of cells of so many tiles each way.
const CELL_SHIFT: usize = 2;
/// Rectangles of the backdrop this many cells apart are copied as one.
const CELL_GAP: usize = 3;
/// The highest state of a tile there is room for; more passes than that start over.
const MOST: u8 = 250;
/// The largest group, in pixels each way.
const GROUP_SIDE: u32 = 768;

/// Whether to draw in piles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wanted {
    Never,
    Always,
    /// See `super::pile_choice`.
    IfQuicker,
}

/// `RUFFLE_NO_PILES` blends one layer after the other, `RUFFLE_PILES` in piles whatever that
/// costs, for comparisons.
pub(crate) fn wanted() -> Wanted {
    static WANTED: std::sync::OnceLock<Wanted> = std::sync::OnceLock::new();
    *WANTED.get_or_init(|| {
        if std::env::var_os("RUFFLE_NO_PILES").is_some() {
            Wanted::Never
        } else if std::env::var_os("RUFFLE_PILES").is_some() {
            Wanted::Always
        } else {
            Wanted::IfQuicker
        }
    })
}

/// What starts at a command.
#[derive(Clone, Copy, Debug)]
pub(super) enum Part {
    /// Commands up to `end` that draw in `area`: the part of `whole` inside `clip`. With
    /// `group`, they can be drawn into a layer with others of the same clip.
    Draw {
        end: u32,
        area: Area,
        whole: Area,
        group: bool,
        clip: Option<Area>,
    },
    /// A layer from an atlas page. `reads`: its blend reads what is under it.
    Layer { area: Area, reads: bool },
    /// Commands up to `end` that stay where they are in the list.
    Fixed { end: u32 },
}

/// What to do next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Op {
    /// Draw these commands (or composite this one layer).
    Draw { start: u32, end: u32 },
    /// Copy `Plan::copies` of the backdrop, then blend `Plan::tiles` in a new pass.
    Pile {
        tiles: Range<u32>,
        copies: Range<u32>,
    },
}

/// Commands to draw into a layer of their own, which is then known by `start`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Group {
    pub start: u32,
    pub end: u32,
    /// Where they draw, clip or not (the layer is the same whatever part of it is needed).
    pub whole: Area,
}

#[derive(Debug, Default)]
pub(super) struct Plan {
    pub ops: Vec<Op>,
    pub groups: Vec<Group>,
    /// The layers in piles, by their command. (Number 0 isn't one.)
    pub layers: Vec<u32>,
    /// Per tile: its corner in pixels (y in the upper half), and the first of its `links`.
    pub tiles: Vec<[u32; 2]>,
    /// The lists of the tiles, four layers at a time.
    pub links: Vec<Link>,
    pub copies: Vec<Area>,
}

/// Four layers in a tile's list (their numbers, 0 where it ends), and the link after it (0: none).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Link {
    layers: [u16; 4],
    next: u32,
    /// (What the shader reads at once.)
    unused: u32,
}

/// The most commands of a list that has piles: a link has 16 bits for a layer.
const MOST_PARTS: usize = u16::MAX as usize;

/// A tile in a pass, and the first link of its list.
struct Spot {
    tile: u32,
    pass: u8,
    first: u32,
}

/// A tile's state is 0 before anything is blended there, odd while a pile grows in it (in pass
/// `(state + 1) / 2`), and even once something plain is drawn over that pile (in that pass).
#[derive(Default)]
struct Grid {
    columns: usize,
    rows: usize,
    state: Vec<u8>,
    /// Where the next layer goes in the tile's list: a link, and which of its four.
    tail: Vec<(u32, u32)>,
    /// The last command that reads what is under it here.
    last_reader: Vec<u32>,
    /// The last group that put an entry here.
    stamp: Vec<u32>,
}

impl Grid {
    fn reset(&mut self, width: u32, height: u32) {
        self.columns = (width.max(1) as usize).div_ceil(TILE as usize);
        self.rows = (height.max(1) as usize).div_ceil(TILE as usize);
        let tiles = self.columns * self.rows;
        fn all<T: Clone>(tiles: usize, of: &mut Vec<T>, value: T) {
            of.clear();
            of.resize(tiles, value);
        }
        all(tiles, &mut self.state, 0);
        all(tiles, &mut self.tail, (0, 0));
        all(tiles, &mut self.last_reader, 0);
        all(tiles, &mut self.stamp, u32::MAX);
    }

    /// The tiles of each row that `area` touches.
    fn tiles(&self, area: Area) -> impl Iterator<Item = Range<usize>> + use<> {
        let (columns, rows) = (self.columns, self.rows);
        let empty = area.is_empty();
        let x0 = (area.x0 >> TILE_SHIFT) as usize;
        let x1 = (area.x1.div_ceil(TILE) as usize).min(columns);
        let y0 = (area.y0 >> TILE_SHIFT) as usize;
        let y1 = (area.y1.div_ceil(TILE) as usize).min(rows);
        (y0..if empty { y0 } else { y1 })
            .filter(move |_| x0 < x1)
            .map(move |y| y * columns + x0..y * columns + x1)
    }

    /// Whether something drawn there by command `index` would come between two blends.
    fn between_blends(&self, area: Area, index: u32) -> bool {
        let (mut pile, mut later) = (0, 0u32);
        for row in self.tiles(area) {
            pile |= self.state[row.clone()].iter().fold(0, |a, &b| a | b & 1);
            later = self.last_reader[row].iter().fold(later, |a, &b| a.max(b));
            if pile != 0 && later > index {
                return true;
            }
        }
        false
    }

    /// Draws in `area` and returns the pass.
    fn draw(&mut self, area: Area) -> u8 {
        let mut state = 0;
        for row in self.tiles(area) {
            state = self.state[row].iter().fold(state, |a, &b| a.max(b));
        }
        let state = state.next_multiple_of(2);
        for row in self.tiles(area) {
            self.state[row].fill(state);
        }
        state / 2
    }
}

/// The planner's buffers, used again by the next picture: made anew, that memory would have to
/// be got from the system every time.
#[derive(Default)]
struct Kept {
    grid: Grid,
    plan: Plan,
    draws: Vec<(u8, u32, u32)>,
    spots: Vec<Spot>,
}

thread_local! {
    static KEPT: std::cell::RefCell<Kept> = std::cell::RefCell::default();
}

impl Plan {
    /// Whether the plan's groups and other layers of so many `pixels` are sure to fit the pages
    /// a pile can read from (`room`), see `gather`.
    pub fn fits(&self, pixels: u64, room: u32) -> bool {
        let area = |area: Area| u64::from(area.x1 - area.x0) * u64::from(area.y1 - area.y0);
        let groups: u64 = self.groups.iter().map(|group| area(group.whole)).sum();
        let page = u64::from(crate::packing::MAX_WIDTH) * u64::from(crate::packing::MAX_HEIGHT);
        // (Pages get about nine tenths full.)
        pixels + groups <= u64::from(pages_to_use(room)) * page * 2 / 3
    }

    /// Leaves the plan's buffers to the next one.
    pub fn done(self) {
        KEPT.with_borrow_mut(|kept| kept.plan = self);
    }
}

struct Planner<'a> {
    parts: &'a [(u32, Part)],
    grid: Grid,
    plan: Plan,
    /// The draws since the last fixed command: their pass, and the commands.
    draws: Vec<(u8, u32, u32)>,
    spots: Vec<Spot>,
    /// The last pass so far.
    top: u8,
    /// Plain draws in a row (numbers of `parts`) that may become a group, where they are in
    /// all, and how much that is by itself.
    run: Vec<u32>,
    run_area: Area,
    run_whole: Area,
    run_pixels: u64,
}

fn pixels(area: Area) -> u64 {
    if area.is_empty() {
        return 0;
    }
    u64::from(area.x1 - area.x0) * u64::from(area.y1 - area.y0)
}

impl Planner<'_> {
    /// Puts a layer on the lists of the tiles of `area` (that it isn't on yet, if it may be).
    fn list(&mut self, layer: u32, area: Area, again: bool) {
        for row in self.grid.tiles(area) {
            for tile in row {
                if again && std::mem::replace(&mut self.grid.stamp[tile], layer) == layer {
                    continue;
                }
                let state = &mut self.grid.state[tile];
                let (link, place) = &mut self.grid.tail[tile];
                if *state & 1 == 0 || *place == 4 {
                    let new = self.plan.links.len() as u32;
                    self.plan.links.push(Link::default());
                    if *state & 1 == 0 {
                        *state += 1;
                        let pass = state.div_ceil(2);
                        self.top = self.top.max(pass);
                        self.spots.push(Spot {
                            tile: tile as u32,
                            pass,
                            first: new,
                        });
                    } else {
                        self.plan.links[*link as usize].next = new;
                    }
                    (*link, *place) = (new, 0);
                }
                self.plan.links[*link as usize].layers[*place as usize] = layer as u16;
                *place += 1;
            }
        }
    }

    fn new_layer(&mut self, command: u32) -> u32 {
        self.plan.layers.push(command);
        self.plan.layers.len() as u32 - 1
    }

    fn draw(&mut self, start: u32, end: u32, area: Area) {
        let pass = if self.top == 0 {
            0
        } else {
            self.grid.draw(area)
        };
        self.draws.push((pass, start, end));
    }

    /// The plain draws in a row end here: a group, or drawn as they are.
    fn end_run(&mut self) {
        let run = std::mem::take(&mut self.run);
        let (Some(&first), Some(&last)) = (run.first(), run.last()) else {
            return;
        };
        let area = std::mem::replace(&mut self.run_area, Area::EMPTY);
        let whole = std::mem::replace(&mut self.run_whole, Area::EMPTY);
        self.run_pixels = 0;
        let start = self.parts[first as usize].0;
        let (_, Part::Draw { end, .. }) = self.parts[last as usize] else {
            unreachable!("only draws are in a run");
        };
        if self.grid.between_blends(area, end) {
            let layer = self.new_layer(start);
            self.plan.groups.push(Group { start, end, whole });
            for part in run {
                if let (_, Part::Draw { area, .. }) = self.parts[part as usize] {
                    self.list(layer, area, true);
                }
            }
        } else {
            for &part in &run {
                if let (start, Part::Draw { end, area, .. }) = self.parts[part as usize] {
                    self.draw(start, end, area);
                }
            }
            self.run = run;
            self.run.clear();
        }
    }

    /// Adds what was planned since the last time to the plan, pass by pass.
    fn emit(&mut self) {
        let passes = usize::from(self.top) + 1;
        let mut draws_before = vec![0u32; passes + 1];
        for &(pass, ..) in &self.draws {
            draws_before[usize::from(pass) + 1] += 1;
        }
        let mut spots_before = vec![0u32; passes + 1];
        for spot in &self.spots {
            spots_before[usize::from(spot.pass) + 1] += 1;
        }
        for pass in 0..passes {
            draws_before[pass + 1] += draws_before[pass];
            spots_before[pass + 1] += spots_before[pass];
        }
        let mut draws = vec![(0, 0); self.draws.len()];
        let mut next = draws_before.clone();
        for &(pass, start, end) in &self.draws {
            let next = &mut next[usize::from(pass)];
            draws[*next as usize] = (start, end);
            *next += 1;
        }
        let mut spots = vec![0u32; self.spots.len()];
        let mut next = spots_before.clone();
        for (number, spot) in self.spots.iter().enumerate() {
            let next = &mut next[usize::from(spot.pass)];
            spots[*next as usize] = number as u32;
            *next += 1;
        }

        let columns = self.grid.columns;
        let cells = (
            columns.div_ceil(1 << CELL_SHIFT),
            self.grid.rows.div_ceil(1 << CELL_SHIFT),
        );
        let mut covered = vec![false; cells.0 * cells.1];
        for pass in 0..passes {
            let range = spots_before[pass] as usize..spots_before[pass + 1] as usize;
            if !range.is_empty() {
                let tiles_from = self.plan.tiles.len() as u32;
                covered.fill(false);
                for &spot in &spots[range] {
                    let spot = &self.spots[spot as usize];
                    let (x, y) = (spot.tile as usize % columns, spot.tile as usize / columns);
                    covered[(y >> CELL_SHIFT) * cells.0 + (x >> CELL_SHIFT)] = true;
                    let corner = x as u32 * TILE | (y as u32 * TILE) << 16;
                    self.plan.tiles.push([corner, spot.first]);
                }
                let copies_from = self.plan.copies.len() as u32;
                rectangles(&covered, cells.0, &mut self.plan.copies);
                self.plan.ops.push(Op::Pile {
                    tiles: tiles_from..self.plan.tiles.len() as u32,
                    copies: copies_from..self.plan.copies.len() as u32,
                });
            }
            let range = draws_before[pass] as usize..draws_before[pass + 1] as usize;
            self.plan.ops.extend(
                draws[range]
                    .iter()
                    .map(|&(start, end)| Op::Draw { start, end }),
            );
        }
        self.draws.clear();
        self.spots.clear();
        if self.top != 0 {
            self.grid.state.fill(0);
        }
        self.top = 0;
    }
}

/// Few rectangles (in pixels) over all the covered cells.
fn rectangles(covered: &[bool], columns: usize, copies: &mut Vec<Area>) {
    let side = TILE << CELL_SHIFT;
    let from = copies.len();
    for (y, row) in covered.chunks_exact(columns).enumerate() {
        let mut x = 0;
        while x < columns {
            if !row[x] {
                x += 1;
                continue;
            }
            let start = x;
            let mut end = x + 1;
            while x < columns && x < end + CELL_GAP {
                if row[x] {
                    end = x + 1;
                }
                x += 1;
            }
            let (x0, x1) = (start as u32 * side, end as u32 * side);
            let (y0, y1) = (y as u32 * side, (y as u32 + 1) * side);
            // (One rectangle with the row above, if that is about as wide there.)
            let above = copies[from..].iter_mut().find(|above| {
                let both = (above.x0.min(x0), above.x1.max(x1));
                above.y1 == y0
                    && above.x0 < x1
                    && x0 < above.x1
                    && (both.1 - both.0) * 2 <= 3 * (above.x1 - above.x0).min(x1 - x0) + 4 * side
            });
            match above {
                Some(above) => {
                    *above = Area {
                        x0: above.x0.min(x0),
                        y0: above.y0,
                        x1: above.x1.max(x1),
                        y1,
                    };
                }
                None => copies.push(Area { x0, y0, x1, y1 }),
            }
        }
    }
}

/// Works out the passes for a list (`parts`: every part of it with its first command).
/// `None` for one that is too long.
pub(super) fn plan(parts: &[(u32, Part)], width: u32, height: u32) -> Option<Plan> {
    if parts.len() >= MOST_PARTS {
        return None;
    }
    let Kept {
        mut grid,
        mut plan,
        mut draws,
        mut spots,
    } = KEPT.take();
    grid.reset(width, height);
    plan.ops.clear();
    plan.groups.clear();
    plan.layers.clear();
    plan.layers.push(u32::MAX);
    plan.tiles.clear();
    plan.links.clear();
    plan.links.push(Link::default());
    plan.copies.clear();
    draws.clear();
    spots.clear();
    for &(index, part) in parts {
        if let Part::Layer { area, reads: true } = part {
            for row in grid.tiles(area) {
                grid.last_reader[row].fill(index);
            }
        }
    }
    let mut planner = Planner {
        parts,
        grid,
        plan,
        draws,
        spots,
        top: 0,
        run: Vec::new(),
        run_area: Area::EMPTY,
        run_whole: Area::EMPTY,
        run_pixels: 0,
    };
    let mut run_clip = None;
    for (number, &(index, part)) in parts.iter().enumerate() {
        match part {
            Part::Draw {
                end,
                area,
                whole,
                group,
                clip,
            } if group && planner.top != 0 => {
                if area.is_empty() {
                    // (It draws nothing: it needn't be anywhere.)
                    if planner.run.is_empty() {
                        planner.draws.push((0, index, end));
                        continue;
                    }
                }
                let both = planner.run_whole.union(whole);
                let fits = clip == run_clip
                    && both.x1.saturating_sub(both.x0) <= GROUP_SIDE
                    && both.y1.saturating_sub(both.y0) <= GROUP_SIDE
                    && pixels(both) <= 2 * (planner.run_pixels + pixels(whole)) + 4096;
                if !planner.run.is_empty() && !fits {
                    planner.end_run();
                }
                run_clip = clip;
                let side =
                    (whole.x1.saturating_sub(whole.x0)).max(whole.y1.saturating_sub(whole.y0));
                if side > GROUP_SIDE {
                    planner.draw(index, end, area);
                    continue;
                }
                planner.run.push(number as u32);
                planner.run_area = planner.run_area.union(area);
                planner.run_whole = planner.run_whole.union(whole);
                planner.run_pixels += pixels(whole);
            }
            Part::Draw { end, area, .. } => {
                planner.end_run();
                planner.draw(index, end, area);
            }
            Part::Layer { area, reads } => {
                planner.end_run();
                if !area.is_empty() && (reads || planner.grid.between_blends(area, index)) {
                    let layer = planner.new_layer(index);
                    planner.list(layer, area, false);
                } else {
                    planner.draw(index, index, area);
                }
            }
            Part::Fixed { end } => {
                planner.end_run();
                planner.emit();
                planner.plan.ops.push(Op::Draw { start: index, end });
            }
        }
        if planner.top >= MOST / 2 {
            planner.end_run();
            planner.emit();
        }
    }
    planner.end_run();
    planner.emit();
    let Planner {
        grid,
        plan,
        draws,
        spots,
        ..
    } = planner;
    KEPT.set(Kept {
        grid,
        plan: Plan::default(),
        draws,
        spots,
    });
    Some(plan)
}

/// Where a layer is drawn, in pixels of the target, and what its page has for that.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LayerData {
    /// Left, top, right, bottom.
    pub rect: [i32; 4],
    /// From there to its place in the page.
    pub to_page: [i32; 2],
    pub page: u32,
    pub mode: u32,
}

impl LayerData {
    /// As the shader takes it: the rectangle's corners, the place of the first in the page and
    /// the page's number, the blend.
    pub fn packed(&self) -> [u32; 4] {
        let [x0, y0, x1, y1] = self.rect;
        if x0 >= x1 || y0 >= y1 {
            return [0; 4];
        }
        let both = |x: i32, y: i32, shift: u32| x as u32 | (y as u32) << shift;
        let in_page = both(x0 + self.to_page[0], y0 + self.to_page[1], 12);
        [
            both(x0, y0, 16),
            both(x1, y1, 16),
            in_page | self.page << 24,
            self.mode,
        ]
    }
}

/// The buffers `Plan`s are uploaded to: links, layers and tiles. (Written by the commands of
/// the picture that reads them, so the pictures under way can share them.)
#[derive(Debug, Default)]
pub(crate) struct Buffers([Option<wgpu::Buffer>; 3]);

impl Buffers {
    /// Uploads into buffer `which`, a bigger one if it has to be.
    pub(super) fn write<T: bytemuck::NoUninit>(
        &mut self,
        which: usize,
        data: &[T],
        device: &wgpu::Device,
        staging_belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let size = bytes.len() as u64;
        let buffer = match &self.0[which] {
            Some(buffer) if buffer.size() >= size => buffer.clone(),
            _ => {
                let usage = match which {
                    2 => wgpu::BufferUsages::VERTEX,
                    _ => wgpu::BufferUsages::STORAGE,
                };
                self.0[which]
                    .insert(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("Pile of blends"),
                        size: size.next_power_of_two().max(16 * 1024),
                        usage: usage | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }))
                    .clone()
            }
        };
        if let Some(size) = wgpu::BufferSize::new(size) {
            crate::utils::staging_write(staging_belt, encoder, &buffer, 0, size)
                .copy_from_slice(bytes);
        }
        buffer
    }
}

/// What a pile's draw needs besides its tiles.
#[derive(Debug)]
pub(crate) struct Drawn {
    pub binds: wgpu::BindGroup,
    pub tiles: wgpu::Buffer,
    /// The pages made by `gather`: not to be used for anything else before the draw.
    #[expect(dead_code)]
    pub gathered: Vec<super::target::PoolOrArcTexture>,
    pub copies: Vec<super::commands::LayerRect>,
}

/// How many atlas pages the shader can read from, with these limits (0: no piles at all).
pub(crate) fn page_count(limits: &wgpu::Limits) -> u32 {
    if limits.max_storage_buffers_per_shader_stage < 2 {
        return 0;
    }
    (limits.max_sampled_textures_per_shader_stage - 1).min(47)
}

/// How many of them a picture may use. `RUFFLE_TEST_PILE_PAGES` makes it fewer, to test `gather`.
pub(super) fn pages_to_use(room: u32) -> u32 {
    static FEWER: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let fewer = FEWER.get_or_init(|| {
        std::env::var("RUFFLE_TEST_PILE_PAGES")
            .ok()
            .and_then(|pages| pages.parse().ok())
    });
    fewer.map_or(room, |fewer| room.min(fewer.max(1)))
}

/// A layer on its way to another page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    pub page: usize,
    pub from: (u32, u32),
    /// Counted from the first new page.
    pub new_page: usize,
    pub to: (u32, u32),
    pub size: (u32, u32),
}

/// See `gather`.
#[derive(Debug, Default)]
pub(super) struct Gathered {
    /// Which of the pages stay.
    pub kept: Vec<bool>,
    /// How many new pages, each of `packing::MAX_WIDTH` x `packing::MAX_HEIGHT`.
    pub new_pages: usize,
    pub moves: Vec<Move>,
}

/// Leaves the layers on at most `room` pages: those of the pages with the least on them move to
/// new pages, which come after the ones that stay.
pub(super) fn gather(layers: &mut [LayerData], pages: usize, room: usize) -> Gathered {
    let size = |layer: &LayerData| {
        let [x0, y0, x1, y1] = layer.rect;
        ((x1 - x0).max(0) as u32, (y1 - y0).max(0) as u32)
    };
    let mut pixels = vec![(0u64, 0usize); pages];
    for (page, pixels) in pixels.iter_mut().enumerate() {
        pixels.1 = page;
    }
    for layer in layers.iter() {
        let (width, height) = size(layer);
        pixels[layer.page as usize].0 += u64::from(width) * u64::from(height);
    }
    pixels.sort_unstable();
    let mut leaving = (pages.saturating_sub(room) + 1).min(pages);
    let (kept, moving, slots, new_pages) = loop {
        let mut kept = vec![true; pages];
        for &(_, page) in &pixels[..leaving] {
            kept[page] = false;
        }
        let moving: Vec<usize> = (0..layers.len())
            .filter(|&index| {
                let (width, height) = size(&layers[index]);
                !kept[layers[index].page as usize] && width > 0 && height > 0
            })
            .collect();
        let sizes: Vec<(u32, u32)> = moving.iter().map(|&index| size(&layers[index])).collect();
        let mut slots = Vec::with_capacity(moving.len());
        let mut new_pages = 0;
        while slots.len() < sizes.len() {
            let (count, _, positions) = crate::packing::pack(&sizes[slots.len()..], usize::MAX);
            slots.extend(positions[..count].iter().map(|&to| (new_pages, to)));
            new_pages += 1;
        }
        if pages - leaving + new_pages <= room || leaving == pages {
            break (kept, moving, slots, new_pages);
        }
        leaving += 1;
    };
    let mut numbers = vec![0; pages];
    let mut stay = 0;
    for (number, &kept) in numbers.iter_mut().zip(&kept) {
        *number = stay;
        stay += u32::from(kept);
    }
    for layer in layers.iter_mut() {
        // (The others get theirs below.)
        if kept[layer.page as usize] {
            layer.page = numbers[layer.page as usize];
        }
    }
    let mut gathered = Gathered {
        kept,
        new_pages: new_pages.min(room - stay as usize),
        moves: Vec::with_capacity(moving.len()),
    };
    for (&index, &(new_page, to)) in moving.iter().zip(&slots) {
        let layer = &mut layers[index];
        if new_page >= gathered.new_pages {
            // (`Plan::fits` sees to it that there's always room.)
            *layer = LayerData::default();
            continue;
        }
        let [x0, y0, ..] = layer.rect;
        gathered.moves.push(Move {
            page: layer.page as usize,
            from: (
                (x0 + layer.to_page[0]) as u32,
                (y0 + layer.to_page[1]) as u32,
            ),
            new_page,
            to,
            size: size(layer),
        });
        layer.to_page = [to.0 as i32 - x0, to.1 as i32 - y0];
        layer.page = stay + new_page as u32;
    }
    gathered
}

/// The numbers of the blend modes in the shader.
pub(super) fn mode_of(blend: &crate::blend::BlendType) -> Option<u32> {
    use crate::blend::{BlendType, ComplexBlend, TrivialBlend};
    Some(match blend {
        BlendType::Trivial(TrivialBlend::Normal) => 0,
        BlendType::Trivial(TrivialBlend::Add) => 1,
        BlendType::Trivial(TrivialBlend::Subtract) => 2,
        BlendType::Trivial(TrivialBlend::Screen) => 3,
        BlendType::Trivial(TrivialBlend::MultiplyOntoOpaque) => 4,
        BlendType::Complex(ComplexBlend::Multiply) => 4,
        BlendType::Complex(ComplexBlend::Lighten) => 5,
        BlendType::Complex(ComplexBlend::Darken) => 6,
        BlendType::Complex(ComplexBlend::Difference) => 7,
        BlendType::Complex(ComplexBlend::Invert) => 8,
        BlendType::Complex(ComplexBlend::Overlay)
        | BlendType::Trivial(TrivialBlend::NativeOverlay) => 9,
        BlendType::Complex(ComplexBlend::HardLight)
        | BlendType::Trivial(TrivialBlend::NativeHardLight) => 10,
        BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase) | BlendType::Shader(_) => {
            return None;
        }
    })
}

/// The shader of a pile, for a target that is opaque (its alpha is 1 and stays it). The blends
/// are those of `shaders/blend` and `TrivialBlend::blend_state`.
pub(crate) fn shader_source(pages: u32) -> String {
    use std::fmt::Write;
    let mut source = include_str!("../../shaders/blend/pile.wgsl").replace("\r\n", "\n");
    let mut textures = String::new();
    let mut cases = String::new();
    for page in 0..pages {
        let _ = writeln!(
            textures,
            "@group(2) @binding({}) var page_{page}: texture_2d<f32>;",
            page + 3
        );
        let _ = writeln!(
            cases,
            "        case {page}u: {{ return textureLoad(page_{page}, at, 0); }}"
        );
    }
    source = source.replacen("// PAGES", &textures, 1);
    source.replacen("// CASES", &cases, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathered_layers_are_where_they_say() {
        let mut seed = 12345u32;
        let mut random = move |below: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % below
        };
        for (pages, room) in [(5, 5), (12, 4), (60, 47), (100, 47), (300, 40), (9, 1)] {
            // (Number 0 is no layer.)
            let mut layers = vec![LayerData::default()];
            for _ in 0..pages * 4 {
                let (x, y) = (random(500) as i32, random(300) as i32);
                let (width, height) = (random(180) as i32, 1 + random(90) as i32);
                layers.push(LayerData {
                    rect: [x, y, x + width, y + height],
                    to_page: [random(1000) as i32, random(500) as i32],
                    page: random(pages as u32),
                    mode: random(10),
                });
            }
            let before = layers.clone();
            let gathered = gather(&mut layers, pages, room);
            let stay: Vec<usize> = (0..pages).filter(|&page| gathered.kept[page]).collect();
            assert!(
                stay.len() + gathered.new_pages <= room,
                "{pages} pages in {room}"
            );
            for (now, was) in layers.iter().zip(&before) {
                assert_eq!((now.rect, now.mode), (was.rect, was.mode));
                if was.packed()[..2] == [0, 0] {
                    continue;
                }
                let place = |layer: &LayerData| {
                    (
                        (layer.rect[0] + layer.to_page[0]) as u32,
                        (layer.rect[1] + layer.to_page[1]) as u32,
                    )
                };
                if let Some(&page) = stay.get(now.page as usize) {
                    assert_eq!((page as u32, place(now)), (was.page, place(was)));
                } else {
                    let moved = gathered.moves.iter().find(|m| {
                        (stay.len() + m.new_page, m.to) == (now.page as usize, place(now))
                    });
                    let moved = moved.expect("something was copied there");
                    assert_eq!((moved.page as u32, moved.from), (was.page, place(was)));
                    let size = (was.rect[2] - was.rect[0], was.rect[3] - was.rect[1]);
                    assert_eq!((moved.size.0 as i32, moved.size.1 as i32), size);
                    assert!(moved.to.0 + moved.size.0 <= crate::packing::MAX_WIDTH);
                    assert!(moved.to.1 + moved.size.1 <= crate::packing::MAX_HEIGHT);
                }
            }
        }
    }

    fn area(x0: u32, y0: u32, x1: u32, y1: u32) -> Area {
        Area { x0, y0, x1, y1 }
    }

    fn draw(area: Area) -> Part {
        Part::Draw {
            end: 0,
            area,
            whole: area,
            group: true,
            clip: None,
        }
    }

    /// What every tile shows after a plan: the parts drawn there, in order.
    fn played(parts: &[(u32, Part)], width: u32, height: u32) -> (Vec<Vec<u32>>, Plan) {
        let plan = plan(parts, width, height).unwrap();
        let columns = (width as usize).div_ceil(TILE as usize);
        let rows = (height as usize).div_ceil(TILE as usize);
        let mut grid = Grid::default();
        grid.reset(width, height);
        let mut shown = vec![Vec::new(); columns * rows];
        let area_of = |index: u32| match parts[index as usize].1 {
            Part::Draw { area, .. } | Part::Layer { area, .. } => area,
            Part::Fixed { .. } => Area {
                x0: 0,
                y0: 0,
                x1: width,
                y1: height,
            },
        };
        for op in &plan.ops {
            match op {
                Op::Draw { start, end } => {
                    for index in *start..=*end {
                        for row in grid.tiles(area_of(index)) {
                            row.for_each(|tile| shown[tile].push(index));
                        }
                    }
                }
                Op::Pile { tiles, copies } => {
                    for &[corner, first] in &plan.tiles[tiles.start as usize..tiles.end as usize] {
                        let (x, y) = (corner & 0xffff, corner >> 16);
                        assert!(
                            plan.copies[copies.start as usize..copies.end as usize]
                                .iter()
                                .any(|c| c.x0 <= x && x < c.x1 && c.y0 <= y && y < c.y1),
                            "a tile without its backdrop"
                        );
                        let tile = (y / TILE) as usize * columns + (x / TILE) as usize;
                        let mut layers = Vec::new();
                        let mut next = first as usize;
                        assert_ne!(next, 0, "a tile without layers");
                        while next != 0 {
                            layers.extend(plan.links[next].layers);
                            next = plan.links[next].next as usize;
                        }
                        // (Only the last link has room left, at its end.)
                        let count = layers.iter().position(|&l| l == 0).unwrap_or(layers.len());
                        assert!(
                            layers[count..].iter().all(|&l| l == 0) && layers.len() - count < 4
                        );
                        for &layer in &layers[..count] {
                            let command = plan.layers[layer as usize];
                            match plan.groups.iter().find(|g| g.start == command) {
                                Some(group) => {
                                    for index in group.start..=group.end {
                                        if grid.tiles(area_of(index)).any(|row| row.contains(&tile))
                                        {
                                            shown[tile].push(index);
                                        }
                                    }
                                }
                                None => shown[tile].push(command),
                            }
                        }
                    }
                }
            }
        }
        (shown, plan)
    }

    fn piles(plan: &Plan) -> usize {
        plan.ops
            .iter()
            .filter(|op| matches!(op, Op::Pile { .. }))
            .count()
    }

    /// What every tile must show: everything that touches it, in the order of the list.
    fn check(parts: &[(u32, Part)], width: u32, height: u32) -> Plan {
        let (shown, plan) = played(parts, width, height);
        let mut grid = Grid::default();
        grid.reset(width, height);
        let mut expected = vec![Vec::new(); shown.len()];
        for &(index, part) in parts {
            let area = match part {
                Part::Draw { area, .. } | Part::Layer { area, .. } => area,
                Part::Fixed { .. } => Area {
                    x0: 0,
                    y0: 0,
                    x1: width,
                    y1: height,
                },
            };
            for row in grid.tiles(area) {
                row.for_each(|tile| expected[tile].push(index));
            }
        }
        assert_eq!(shown, expected);
        plan
    }

    fn numbered(parts: impl IntoIterator<Item = Part>) -> Vec<(u32, Part)> {
        parts
            .into_iter()
            .enumerate()
            .map(|(index, part)| {
                let index = index as u32;
                (
                    index,
                    match part {
                        Part::Draw {
                            area,
                            whole,
                            group,
                            clip,
                            ..
                        } => Part::Draw {
                            end: index,
                            area,
                            whole,
                            group,
                            clip,
                        },
                        Part::Fixed { .. } => Part::Fixed { end: index },
                        layer => layer,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn a_pile_with_shapes_between_is_one_pass() {
        let here = area(40, 40, 100, 100);
        let blend = Part::Layer {
            area: here,
            reads: true,
        };
        let parts = numbered([
            draw(here),
            blend,
            blend,
            draw(here),
            draw(area(50, 50, 70, 70)),
            blend,
            Part::Layer {
                area: here,
                reads: false,
            },
            blend,
            draw(here),
        ]);
        let plan = check(&parts, 200, 200);
        assert_eq!(piles(&plan), 1);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!((plan.groups[0].start, plan.groups[0].end), (3, 4));
        // (What is on top of it all is drawn as it is.)
        assert_eq!(plan.ops.last(), Some(&Op::Draw { start: 8, end: 8 }));
    }

    #[test]
    fn what_cannot_be_a_layer_splits_the_pile() {
        let here = area(40, 40, 100, 100);
        let blend = Part::Layer {
            area: here,
            reads: true,
        };
        let solid = Part::Draw {
            end: 0,
            area: here,
            whole: here,
            group: false,
            clip: None,
        };
        let plan = check(
            &numbered([blend, solid, blend, Part::Fixed { end: 0 }, blend]),
            200,
            200,
        );
        assert_eq!(piles(&plan), 3);
    }

    #[test]
    fn groups_have_one_clip() {
        let here = area(40, 40, 100, 100);
        let blend = Part::Layer {
            area: here,
            reads: true,
        };
        let clipped = |x| Part::Draw {
            end: 0,
            area: here,
            whole: here,
            group: true,
            clip: Some(area(x, 0, 200, 200)),
        };
        let plan = check(
            &numbered([blend, clipped(0), clipped(0), clipped(8), blend]),
            200,
            200,
        );
        assert_eq!(plan.groups.len(), 2);
        assert_eq!(piles(&plan), 1);
    }

    /// Any list ends up drawn in its own order, tile by tile.
    #[test]
    fn every_tile_keeps_its_order() {
        let mut seed = 12345u32;
        let mut next = move |below: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % below
        };
        for round in 0..200 {
            let (width, height) = (100 + next(700), 100 + next(500));
            let count = 1 + next(120);
            let parts = numbered((0..count).map(|_| {
                let (x, y) = (next(width), next(height));
                let here = area(
                    x,
                    y,
                    (x + next(150)).min(width),
                    (y + next(150)).min(height),
                );
                match next(20) {
                    0..8 => draw(here),
                    8 => Part::Draw {
                        end: 0,
                        area: here,
                        whole: here,
                        group: false,
                        clip: None,
                    },
                    9..12 => Part::Layer {
                        area: here,
                        reads: false,
                    },
                    12 if round % 4 == 0 => Part::Fixed { end: 0 },
                    _ => Part::Layer {
                        area: here,
                        reads: true,
                    },
                }
            }));
            check(&parts, width, height);
        }
    }

    /// A pile higher than there is room for goes on in a second one.
    #[test]
    fn more_passes_than_there_are_states() {
        let here = area(0, 0, 60, 60);
        let solid = Part::Draw {
            end: 0,
            area: here,
            whole: here,
            group: false,
            clip: None,
        };
        let parts = numbered((0..700).map(|i| match i % 2 {
            0 => Part::Layer {
                area: here,
                reads: true,
            },
            _ => solid,
        }));
        assert_eq!(piles(&check(&parts, 100, 100)), 350);
    }

    #[test]
    fn the_shader_validates() {
        let common = include_str!("../../shaders/common.wgsl");
        for pages in [15, 47] {
            let full = format!("{common}\n{}", shader_source(pages));
            let module = naga::front::wgsl::parse_str(&full)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&full)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }
}
