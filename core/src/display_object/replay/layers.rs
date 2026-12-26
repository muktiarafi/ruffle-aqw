//! AQW build (Mugetsu): what is inside cached pictures (objects with filters, `cacheAsBitmap`),
//! drawn from a recording of it.
//!
//! A cached picture is drawn again whenever its object turns or changes its size, even if
//! nothing in it did: a cape swaying in the wind, a weapon with a glow in a moving arm. Each
//! time everything in it was walked, in every picture with frame interpolation on, and
//! measured (`cache_reduction` needs its bounds, also when the picture is kept). One cape of
//! 2,500 shapes in four such pictures took longer than all the rest of a crowded room.
//!
//! So its walk is recorded as the stage's is (see the module above), as a program of its own
//! whose outermost transform is given anew each time (`Program::draw_inside`), and what its
//! bounds are made of is written down as a plain list (`Outline`). Both stay good for as long
//! as nothing in it changes (`Note::inside_changed_since`), from one SWF frame to the next.
//! What draws and measures comes out exactly the same: `RUFFLE_REPLAY_VERIFY` walks and
//! measures again after every use and compares.
//!
//! `RUFFLE_NO_LAYER_REPLAY` walks them every time, for comparisons.

use super::*;
use crate::display_object::TDisplayObjectContainer;
use fnv::FnvHashMap;
use ruffle_render::filters::Filter;
use std::collections::hash_map::Entry;
use swf::Rectangle;

/// SWF frames after which a recording that wasn't drawn from is given up (its object stood
/// still, so its picture was kept).
const KEPT_FRAMES: u64 = 30;

/// With interpolation, what changes in every frame is recorded when at least this many pictures
/// are drawn a frame. (With fewer, recording it costs what it saves.)
const PICTURES: u32 = 3;

fn enabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (Without lean render's marks nobody would know when something in one changed.)
    lean_tracking() && !switch(&OFF, "RUFFLE_NO_LAYER_REPLAY") && ENABLED.load(Ordering::Relaxed)
}

/// The recordings of the cached pictures on stage.
#[derive(Collect, Default)]
#[collect(no_drop)]
pub struct Layers<'gc> {
    /// By the object's address (which its layer keeps from being given to another one).
    found: FnvHashMap<usize, Layer<'gc>>,
    /// The generation of what is recorded in this picture (0: nothing was yet).
    generation: u32,
    /// The SWF frame of the last picture, how many it has had, and how many the one before had.
    frame: u64,
    pictures: u32,
    pictures_before: u32,
}

#[derive(Collect)]
#[collect(no_drop)]
struct Layer<'gc> {
    object: DisplayObject<'gc>,
    /// Nothing in it changed since this generation was begun, or it's recorded anew.
    #[collect(require_static)]
    generation: u32,
    #[collect(require_static)]
    edge_mode: EdgeMode,
    program: Option<Program<'gc>>,
    #[collect(require_static)]
    outline: Option<Outline>,
    /// It can't be recorded, or measured from a list, as it is.
    no_program: bool,
    no_outline: bool,
    /// The SWF frame it was made in, was last asked for in, and was last drawn from the program
    /// in (and whether it was in the one before that as well).
    made: u64,
    used: u64,
    drawn: u64,
    drawn_before: bool,
}

impl<'gc> Layer<'gc> {
    fn new(object: DisplayObject<'gc>, generation: u32) -> Self {
        Self {
            object,
            generation,
            edge_mode: ruffle_render::tessellator::edge_mode(),
            program: None,
            outline: None,
            no_program: false,
            no_outline: false,
            made: interp::frame(),
            used: interp::frame(),
            drawn: 0,
            drawn_before: false,
        }
    }

    /// The objects in it are about to be walked again (or never): their trackers hear in which
    /// frames they were drawn without being visited.
    fn give_up(&mut self) {
        if let Some(program) = self.program.take() {
            for object in &program.node_objects[1..] {
                object.base().interp.catch_up(self.drawn, self.drawn_before);
            }
        }
    }

    /// Its program is drawn from (or recorded) in this frame.
    fn note_drawn(&mut self) {
        let frame = interp::frame();
        if self.drawn != frame {
            self.drawn_before = self.drawn + 1 == frame;
            self.drawn = frame;
        }
    }
}

impl<'gc> Layers<'gc> {
    /// A picture is about to be drawn.
    fn begin(&mut self) {
        self.generation = 0;
        let frame = interp::frame();
        if self.frame != frame {
            self.pictures_before = if self.frame + 1 == frame {
                self.pictures
            } else {
                0
            };
            self.pictures = 0;
            self.frame = frame;
            // (Two frames: the last picture was the last frame's.)
            self.found.retain(|_, layer| layer.used + 2 > frame);
            for layer in self.found.values_mut() {
                if layer.program.is_some() && layer.drawn + KEPT_FRAMES < frame {
                    layer.give_up();
                }
            }
        }
        self.pictures += 1;
    }

    /// The layer of `object`, empty if something in it changed since it was recorded.
    fn layer(&mut self, object: DisplayObject<'gc>) -> &mut Layer<'gc> {
        // (Newer than every mark made so far, and as old as any that is made from now on.)
        let generation = &mut self.generation;
        let mut newest = || {
            if *generation == 0 {
                *generation = next_generation();
            }
            *generation
        };
        let layer = match self.found.entry(object.as_ptr() as usize) {
            Entry::Vacant(entry) => entry.insert(Layer::new(object, newest())),
            Entry::Occupied(entry) => {
                let layer = entry.into_mut();
                if object
                    .base()
                    .render_note
                    .inside_changed_since(layer.generation)
                    || layer.edge_mode != ruffle_render::tessellator::edge_mode()
                {
                    layer.give_up();
                    *layer = Layer::new(object, newest());
                }
                layer
            }
        };
        layer.used = interp::frame();
        layer
    }

    /// Whether recording `layer`, just made or found, pays.
    fn pays(made: u64, pictures_before: u32) -> bool {
        made != interp::frame() || (interp::active() && pictures_before >= PICTURES)
    }
}

impl<'gc> Saved<'gc> {
    /// The recordings of the cached pictures, for the picture about to be drawn (`put_layers`
    /// gives them back).
    pub fn take_layers(&mut self) -> Option<Box<Layers<'gc>>> {
        if !enabled() {
            self.1 = None;
            return None;
        }
        let mut layers = self.1.take().unwrap_or_default();
        layers.begin();
        Some(layers)
    }

    pub fn put_layers(&mut self, layers: Option<Box<Layers<'gc>>>) {
        self.1 = layers;
    }
}

/// Draws what is in the cached object `object` (its `render_self`) into `context.commands`,
/// which is empty, inside the current transform: from its recording if it has one, else by
/// walking it (recorded if that pays).
pub(crate) fn draw<'gc>(object: DisplayObject<'gc>, context: &mut RenderContext<'_, 'gc>) {
    // (What is drawn in a window may have been taken out of it and put back: see
    // `scroll_window`. A dry walk changes nothing.)
    let recordable = matches!(
        object,
        DisplayObject::MovieClip(_)
            | DisplayObject::Graphic(_)
            | DisplayObject::Bitmap(_)
            | DisplayObject::LoaderDisplay(_)
    );
    if !recordable || interp::dry() || crate::display_object::scroll_window::in_window() {
        object.render_self(context);
        return;
    }
    let Some(mut layers) = context.layers.take() else {
        object.render_self(context);
        return;
    };
    let pictures_before = layers.pictures_before;
    let layer = layers.layer(object);
    let pays = !layer.no_program && Layers::pays(layer.made, pictures_before);
    if let Some(mut program) = layer.program.take() {
        if layer.drawn != interp::frame() {
            // Nothing in it changed in this frame, so nothing moves in it any more.
            program.settle();
        }
        // (Given back first: a cached object in it is drawn from its own.)
        context.layers = Some(layers);
        let root = context.transform_stack.transform();
        let result = program.draw_inside(context, &root);
        let mut layers = context.layers.take().expect("the recordings");
        let layer = layers.found.get_mut(&(object.as_ptr() as usize));
        let layer = layer.expect("the layer just drawn");
        if result.is_ok() {
            layer.program = Some(program);
            layer.note_drawn();
            count_layer(DRAWN);
            context.layers = Some(layers);
            if crate::display_object::self_check::replay_verify() {
                verify(object, context);
            }
            return;
        }
        // (Its size changed: a drawing in it must be made again.)
        layer.program = Some(program);
        layer.give_up();
        context.commands = CommandList::new();
        context.layers = Some(layers);
        count_layer(GAVE_UP);
    } else {
        context.layers = Some(layers);
    }
    count_layer(WALKED);
    if !pays {
        object.render_self(context);
        return;
    }
    let root = context.transform_stack.transform();
    let mut recorder = Recorder::inside(object, root);
    let mut recording = RenderContext {
        recorder: Some(&mut recorder),
        layers: context.layers.take(),
        renderer: &mut *context.renderer,
        commands: std::mem::take(&mut context.commands),
        cache_draws: &mut *context.cache_draws,
        gc_context: context.gc_context,
        library: &mut *context.library,
        ui: context.ui,
        transform_stack: &mut *context.transform_stack,
        is_offscreen: context.is_offscreen,
        use_bitmap_cache: context.use_bitmap_cache,
        stage: context.stage,
        stencil_mask_depth: context.stencil_mask_depth,
        alpha_or_shader_blend_depth: context.alpha_or_shader_blend_depth,
    };
    object.render_self(&mut recording);
    let layers = recording.layers.take();
    context.commands = std::mem::take(&mut recording.commands);
    context.layers = layers;
    recorder.pop_node(&context.commands);
    let waits = recorder.stand_in;
    let result = recorder.finish(&context.commands);
    let Some(layers) = &mut context.layers else {
        return;
    };
    let Some(layer) = layers.found.get_mut(&(object.as_ptr() as usize)) else {
        return;
    };
    match result {
        Ok(program) => {
            layer.program = Some(program);
            layer.note_drawn();
        }
        Err(why) => {
            // (While a shape in it is still being made: again with the next picture.)
            layer.no_program = !waits;
            tracing::debug!("a cached picture isn't recorded: {why}");
        }
    }
}

/// `RUFFLE_REPLAY_VERIFY`: `object`'s contents were just drawn from their recording; they're
/// walked as well (dry), and compared.
fn verify<'gc>(object: DisplayObject<'gc>, context: &mut RenderContext<'_, 'gc>) {
    use crate::display_object::self_check;
    let layers = context.layers.take();
    let drawn = std::mem::take(&mut context.commands);
    let caches = context.cache_draws.len();
    interp::dry_begin();
    object.render_self(context);
    interp::dry_end();
    context.cache_draws.truncate(caches);
    let walked = std::mem::replace(&mut context.commands, drawn);
    context.layers = layers;
    if let Some(what) = difference(&context.commands.commands, &walked.commands) {
        self_check::replay_found(format!(
            "what is in a cached picture was not drawn as a walk draws it: {what}; in {}",
            self_check::where_is(object)
        ));
    }
    self_check::replay_compared(false, 1);
}

/// The bounds of the cached object `object` (without its own filters) drawn with `matrix`: what
/// `render_bounds_with_transform` says.
pub(crate) fn bounds<'gc>(
    layers: Option<&mut Layers<'gc>>,
    object: DisplayObject<'gc>,
    matrix: &Matrix,
    view: &Matrix,
) -> Rectangle<Twips> {
    let measure = || object.render_bounds_with_transform(matrix, false, view);
    let Some(layers) = layers.filter(|_| !interp::dry()) else {
        return measure();
    };
    let pictures_before = layers.pictures_before;
    let layer = layers.layer(object);
    if layer.outline.is_none() && !layer.no_outline && Layers::pays(layer.made, pictures_before) {
        layer.outline = Outline::of(object);
        layer.no_outline = layer.outline.is_none();
    }
    let Some(outline) = &layer.outline else {
        return measure();
    };
    let bounds = outline.measure(matrix, view);
    if crate::display_object::self_check::replay_verify() {
        let walked = measure();
        if walked != bounds {
            crate::display_object::self_check::replay_found(format!(
                "a cached picture was measured as {bounds:?}, it is {walked:?}: {}",
                crate::display_object::self_check::where_is(object)
            ));
        }
    }
    bounds
}

/// What an object's bounds are made of: it and all that is in it, in order, each followed by
/// what is in it.
struct Outline {
    parts: Vec<Part>,
    /// Those that can be at an edge (see `Rim`), if that leaves out enough of them.
    rim: Option<Rim>,
}

#[derive(Clone)]
struct Part {
    matrix: Matrix,
    /// Its own bounds, and those of what is in it up to (not including) part `end`, are grown
    /// by its filters.
    bounds: Rectangle<Twips>,
    filters: Option<Box<[Filter]>>,
    end: u32,
}

/// The parts whose corners aren't all well inside the smallest convex shape around all of
/// them: whichever way the object is turned, sized or slanted, only those can be at an edge of
/// its bounds.
///
/// "Well inside" is by `depth` twips of the object's own at least. Each level a part is in
/// rounds its place on screen to a twip, so two of them can come out up to `slack` twips nearer
/// to each other than they are: the rim is only used where `depth` is more than that on screen
/// (else, the object nearly flat or tiny, all parts are measured).
struct Rim {
    parts: Vec<Part>,
    depth: f64,
    slack: f64,
}

impl Outline {
    /// `None`: something in it says itself how big it is, not always the same (a text field
    /// that fits its text, a button).
    fn of(object: DisplayObject<'_>) -> Option<Self> {
        let mut parts = Vec::new();
        // (Its own transform and filters aren't used.)
        Self::add(object, false, &mut parts).then(|| Self::new(parts))
    }

    fn new(parts: Vec<Part>) -> Self {
        let rim = Rim::of(&parts);
        Self { parts, rim }
    }

    fn add(object: DisplayObject<'_>, with_filters: bool, parts: &mut Vec<Part>) -> bool {
        if !matches!(
            object,
            DisplayObject::MovieClip(_)
                | DisplayObject::Graphic(_)
                | DisplayObject::MorphShape(_)
                | DisplayObject::Bitmap(_)
                | DisplayObject::LoaderDisplay(_)
        ) {
            return false;
        }
        let at = parts.len();
        let filters = with_filters
            .then(|| object.filters().to_vec())
            .filter(|filters| !filters.is_empty());
        parts.push(Part {
            matrix: object.base().matrix(),
            bounds: object.self_bounds(crate::display_object::BoundsMode::Engine),
            filters: filters.map(Vec::into_boxed_slice),
            end: 0,
        });
        if let Some(container) = object.as_container() {
            for child in container.iter_render_list() {
                if !Self::add(child, true, parts) {
                    return false;
                }
            }
        }
        let part = &parts[at];
        if parts.len() == at + 1 && at > 0 && !part.bounds.is_valid() && part.filters.is_none() {
            // (Nothing in it: adds nothing.)
            parts.pop();
        } else {
            parts[at].end = parts.len() as u32;
        }
        true
    }

    fn measure(&self, matrix: &Matrix, view: &Matrix) -> Rectangle<Twips> {
        let parts = match &self.rim {
            Some(rim) if rim.holds(matrix) => &rim.parts,
            _ => &self.parts,
        };
        Self::part(parts, 0, matrix, view)
    }

    /// `render_bounds_with_transform` of part `at`.
    fn part(parts: &[Part], at: usize, matrix: &Matrix, view: &Matrix) -> Rectangle<Twips> {
        let part = &parts[at];
        let mut bounds = *matrix * part.bounds;
        let mut next = at + 1;
        while next < part.end as usize {
            let inner = &parts[next];
            let matrix = *matrix * inner.matrix;
            bounds = bounds.union(
                &if inner.end as usize == next + 1 && inner.filters.is_none() {
                    matrix * inner.bounds
                } else {
                    Self::part(parts, next, &matrix, view)
                },
            );
            next = inner.end as usize;
        }
        for filter in part.filters.iter().flatten() {
            let mut filter = filter.clone();
            filter.scale(view.a, view.d);
            bounds = crate::display_object::render_filter_dest_rect(&filter, bounds);
        }
        bounds
    }
}

impl Rim {
    /// Fewer parts than this are measured as they are.
    const PARTS: usize = 24;

    fn of(parts: &[Part]) -> Option<Self> {
        // (A filter grows what is in it by a fixed number of pixels, however it's turned.)
        if parts.len() < Self::PARTS || parts.iter().any(|part| part.filters.is_some()) {
            return None;
        }
        // Each part's corners, in the object's own coordinates.
        let mut corners: Vec<[(f64, f64); 4]> = Vec::with_capacity(parts.len());
        let mut inside: Vec<(u32, [f64; 6])> = Vec::new();
        let mut levels = 0;
        for (at, part) in parts.iter().enumerate() {
            while inside.last().is_some_and(|&(end, _)| end <= at as u32) {
                inside.pop();
            }
            let own = match inside.last() {
                None => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                Some(&(_, [a, b, c, d, tx, ty])) => {
                    let m = &part.matrix;
                    let (ma, mb) = (f64::from(m.a), f64::from(m.b));
                    let (mc, md) = (f64::from(m.c), f64::from(m.d));
                    let (x, y) = (f64::from(m.tx.get()), f64::from(m.ty.get()));
                    [
                        a * ma + c * mb,
                        b * ma + d * mb,
                        a * mc + c * md,
                        b * mc + d * md,
                        a * x + c * y + tx,
                        b * x + d * y + ty,
                    ]
                }
            };
            inside.push((part.end, own));
            levels = levels.max(inside.len());
            let [a, b, c, d, tx, ty] = own;
            let corner = |x: Twips, y: Twips| {
                let (x, y) = (f64::from(x.get()), f64::from(y.get()));
                (a * x + c * y + tx, b * x + d * y + ty)
            };
            let own = &part.bounds;
            corners.push(if own.is_valid() {
                [
                    corner(own.x_min, own.y_min),
                    corner(own.x_max, own.y_min),
                    corner(own.x_min, own.y_max),
                    corner(own.x_max, own.y_max),
                ]
            } else {
                [(f64::NAN, 0.0); 4]
            });
        }
        let points: Vec<(f64, f64)> = corners
            .iter()
            .flatten()
            .copied()
            .filter(|(x, _)| !x.is_nan())
            .collect();
        if points
            .iter()
            .any(|(x, y)| !(x.abs() < 1e8 && y.abs() < 1e8))
        {
            return None;
        }
        let around = hull(points);
        let widest = around
            .iter()
            .flat_map(|a| around.iter().map(move |b| (a.0 - b.0).hypot(a.1 - b.1)))
            .fold(0.0, f64::max);
        let depth = (widest / 50.0).max(60.0);
        let edges: Vec<_> = (0..around.len())
            .map(|i| {
                // (A point's distance from the edge, on the inside.)
                let (a, b) = (around[i], around[(i + 1) % around.len()]);
                let (x, y) = (b.0 - a.0, b.1 - a.1);
                let long = x.hypot(y);
                (a, (-y / long, x / long))
            })
            .collect();
        if edges.len() < 3 {
            return None;
        }
        let well_inside = |&(x, y): &(f64, f64)| {
            edges
                .iter()
                .all(|&((ax, ay), (nx, ny))| (x - ax) * nx + (y - ay) * ny >= depth)
        };
        let kept: Vec<bool> = corners
            .iter()
            .map(|part| !part[0].0.is_nan() && !part.iter().all(well_inside))
            .collect();
        // The kept ones, with all they're in.
        let mut rim: Vec<Part> = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        for (at, part) in parts.iter().enumerate() {
            if at > 0 && !kept[at..part.end as usize].contains(&true) {
                continue;
            }
            // (What is before it is done: it ends here.)
            while open.last().is_some_and(|&o| rim[o].end <= at as u32) {
                let done = open.pop().expect("a part");
                rim[done].end = rim.len() as u32;
            }
            open.push(rim.len());
            rim.push(Part {
                bounds: if kept[at] {
                    part.bounds
                } else {
                    Rectangle::default()
                },
                ..part.clone()
            });
        }
        while let Some(done) = open.pop() {
            rim[done].end = rim.len() as u32;
        }
        (rim.len() * 4 < parts.len() * 3).then_some(Self {
            parts: rim,
            depth,
            // Half a twip for each level's place, for its corner's, and the rounding of the
            // numbers themselves; for both of the two parts compared.
            slack: 2.0 * (0.5 * (levels as f64 + 1.0) + 1.0),
        })
    }

    /// Whether the parts left out are inside the others drawn with `matrix`.
    fn holds(&self, matrix: &Matrix) -> bool {
        let long = |x: f32, y: f32| f64::from(x).hypot(f64::from(y));
        // (How far apart on screen, across and down, two things are that are a twip apart in
        // the object, along the line that counts: at least.)
        let least = long(matrix.a, matrix.c).min(long(matrix.b, matrix.d));
        let most = long(matrix.a, matrix.c).max(long(matrix.b, matrix.d));
        // (Much bigger than on any screen, the numbers get too coarse.)
        self.depth * least > self.slack && most < 100.0
    }
}

/// The corners of the smallest convex shape around `points`, in order.
fn hull(mut points: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    // (Turning left all the way round.)
    let turns = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0) > 0.0
    };
    let mut around: Vec<(f64, f64)> = Vec::new();
    for half in 0..2 {
        let first = around.len();
        let mut add = |point: (f64, f64)| {
            while around.len() >= first + 2
                && !turns(around[around.len() - 2], around[around.len() - 1], point)
            {
                around.pop();
            }
            around.push(point);
        };
        if half == 0 {
            points.iter().for_each(|&p| add(p));
        } else {
            points.iter().rev().for_each(|&p| add(p));
        }
        around.pop();
    }
    around
}

const DRAWN: usize = 0;
const WALKED: usize = 1;
const GAVE_UP: usize = 2;

// Turu: counts live in `super::TLS` (`layers_counts`) to share one pthread_key_t on Android.
fn count_layer(which: usize) {
    super::TLS.with(|tls| {
        let mut now = tls.layers_counts.get();
        now[which] += 1;
        tls.layers_counts.set(now);
    });
}

/// For the log: how many times what's in a cached picture was drawn from its recording, was
/// walked, and couldn't be drawn from the recording it had, since this was last asked.
pub(super) fn take_counts() -> [u64; 3] {
    super::TLS.with(|tls| tls.layers_counts.replace([0; 3]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clips in clips with shapes in them, placed at random; measured from the list and from
    /// its rim at all kinds of angles and sizes: the same.
    #[test]
    fn the_rim_measures_what_all_parts_do() {
        let mut seed = 11u64;
        let mut random = |low: f64, high: f64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            low + (seed >> 40) as f64 / (1u64 << 24) as f64 * (high - low)
        };
        fn turned(angle: f64, x: f64, y: f64, slant: f64, tx: f64, ty: f64) -> Matrix {
            Matrix {
                a: (angle.cos() * x) as f32,
                b: (angle.sin() * x) as f32,
                c: (-(angle + slant).sin() * y) as f32,
                d: ((angle + slant).cos() * y) as f32,
                tx: Twips::new(tx as i32),
                ty: Twips::new(ty as i32),
            }
        }
        let view = Matrix::IDENTITY;
        let (mut pruned, mut held, mut measured) = (0, 0, 0);
        for _ in 0..60 {
            let mut parts = vec![Part {
                matrix: Matrix::IDENTITY,
                bounds: Rectangle::default(),
                filters: None,
                end: 0,
            }];
            // (Up to four clips deep.)
            let mut open = vec![0usize];
            for _ in 0..random(30.0, 400.0) as usize {
                let clip = open.len() < 5 && random(0.0, 1.0) < 0.3;
                let far = 6000.0 / open.len() as f64;
                let matrix = turned(
                    random(0.0, 6.3),
                    random(0.2, 1.6),
                    random(-1.6, 1.6),
                    random(-0.3, 0.3),
                    random(-far, far),
                    random(-far, far),
                );
                let (x, y) = (random(-800.0, 0.0), random(-800.0, 0.0));
                let bounds = if clip && random(0.0, 1.0) < 0.8 {
                    Rectangle::default()
                } else {
                    Rectangle {
                        x_min: Twips::new(x as i32),
                        y_min: Twips::new(y as i32),
                        x_max: Twips::new((x + random(1.0, 1500.0)) as i32),
                        y_max: Twips::new((y + random(1.0, 1500.0)) as i32),
                    }
                };
                parts.push(Part {
                    matrix,
                    bounds,
                    filters: None,
                    end: parts.len() as u32 + 1,
                });
                if clip {
                    open.push(parts.len() - 1);
                } else if open.len() > 1 && random(0.0, 1.0) < 0.15 {
                    let done = open.pop().unwrap();
                    parts[done].end = parts.len() as u32;
                }
            }
            for done in open {
                parts[done].end = parts.len() as u32;
            }
            let outline = Outline::new(parts);
            let Some(rim) = &outline.rim else {
                continue;
            };
            pruned += 1;
            assert_eq!(rim.parts[0].end as usize, rim.parts.len());
            for _ in 0..400 {
                let size = 10f64.powf(random(-2.5, 1.2));
                let matrix = turned(
                    random(0.0, 6.3),
                    size * random(0.05, 1.0),
                    size,
                    random(-1.2, 1.2),
                    random(-30_000.0, 30_000.0),
                    random(-30_000.0, 30_000.0),
                );
                measured += 1;
                held += usize::from(rim.holds(&matrix));
                assert_eq!(
                    outline.measure(&matrix, &view),
                    Outline::part(&outline.parts, 0, &matrix, &view)
                );
            }
        }
        assert!(
            pruned > 30 && held * 3 > measured && held < measured,
            "{pruned} {held} {measured}"
        );
    }
}
