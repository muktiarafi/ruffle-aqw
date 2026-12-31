use crate::avm1::Object as Avm1Object;
use crate::avm2::{
    Activation as Avm2Activation, Avm2, ClassObject as Avm2ClassObject,
    StageObject as Avm2StageObject,
};
use crate::context::{RenderContext, UpdateContext};
use crate::display_object::{BoundsMode, DisplayObjectBase};
use crate::drawing::Drawing;
use crate::library::MovieLibrarySource;
use crate::prelude::*;
use crate::tag_utils::SwfMovie;
use crate::tessellation_cache::{Measure, TessellationCache};
use crate::vminterface::Instantiator;
use core::fmt;
use gc_arena::barrier::unlock;
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_common::utils::HasPrefixField;
use ruffle_render::backend::ShapeHandle;
use ruffle_render::commands::CommandHandler;
use ruffle_render::matrix::Matrix;
use ruffle_render::transform::Transform;
use std::cell::{OnceCell, RefCell, RefMut};
use std::rc::Rc;
use std::sync::Arc;

#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct Graphic<'gc>(Gc<'gc, GraphicData<'gc>>);

impl fmt::Debug for Graphic<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graphic")
            .field("ptr", &Gc::as_ptr(self.0))
            .finish()
    }
}

#[derive(Clone, Collect, HasPrefixField)]
#[collect(no_drop)]
#[repr(C, align(8))]
pub struct GraphicData<'gc> {
    base: DisplayObjectBase<'gc>,
    shared: Lock<Gc<'gc, GraphicShared<'gc>>>,
    class: Lock<Option<Avm2ClassObject<'gc>>>,
    avm2_object: Lock<Option<Avm2StageObject<'gc>>>,
    /// This is lazily allocated on demand, to make `GraphicData` smaller in the common case.
    #[collect(require_static)]
    drawing: OnceCell<Box<RefCell<Drawing>>>,
}

/// AQW build: a shape as its movie's library holds it: what all its instances share.
///
/// The library held a whole `Graphic` of each shape, only ever used to copy it: a display
/// object with its transform, filters and cached picture, all of them empty, for every shape
/// of every file loaded. AQW keeps the files of a session (thousands of them) until the next
/// login.
#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
pub struct GraphicSymbol<'gc>(Gc<'gc, GraphicShared<'gc>>);

impl fmt::Debug for GraphicSymbol<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphicSymbol")
            .field("ptr", &Gc::as_ptr(self.0))
            .finish()
    }
}

impl<'gc> GraphicSymbol<'gc> {
    /// The data that every instance points to, used to tell whether the symbol (and so its
    /// movie's library) is still in use.
    pub fn aqw_shared(self) -> Gc<'gc, ()> {
        Gc::erase(self.0)
    }

    /// Construct a shape from its associated `Shape` tag.
    /// AQW build: `swf_shape` may be shared with other graphics (see `shared_shapes`).
    pub fn from_swf_tag(
        context: &mut UpdateContext<'gc>,
        swf_shape: Arc<shared_shapes::LazyShape>,
        movie: SwfMovie<'gc>,
    ) -> Self {
        // AQW build: tessellated when first drawn, at the scale it's drawn at (see
        // `deferred_shapes`).
        let shared = GraphicShared {
            id: swf_shape.id,
            shape_bounds: swf_shape.shape_bounds.clone(),
            edge_bounds: swf_shape.edge_bounds.clone(),
            shape: swf_shape,
            movie,
            scaled_handle: OnceCell::new(),
            sliced: Default::default(),
            class: Lock::new(None),
        };

        Self(Gc::new(context.gc(), shared))
    }

    pub fn set_avm2_class(self, mc: &Mutation<'gc>, class: Avm2ClassObject<'gc>) {
        unlock!(Gc::write(mc, self.0), GraphicShared, class).set(Some(class));
    }

    pub fn instantiate(self, mc: &Mutation<'gc>) -> Graphic<'gc> {
        Graphic(Gc::new(
            mc,
            GraphicData {
                base: Default::default(),
                shared: Lock::new(self.0),
                class: Lock::new(self.0.class.get()),
                avm2_object: Lock::new(None),
                drawing: OnceCell::new(),
            },
        ))
    }
}

impl<'gc> Graphic<'gc> {
    /// Construct an empty `Graphic`.
    pub fn empty(context: &mut UpdateContext<'gc>) -> Self {
        let shared = GraphicShared {
            id: 0,
            shape_bounds: Default::default(),
            edge_bounds: Default::default(),
            shape: shared_shapes::LazyShape::kept(swf::Shape {
                version: 32,
                id: 0,
                shape_bounds: Default::default(),
                edge_bounds: Default::default(),
                flags: swf::ShapeFlag::empty(),
                styles: swf::ShapeStyles {
                    fill_styles: Vec::new(),
                    line_styles: Vec::new(),
                },
                shape: Vec::new(),
            }),
            movie: *context.root_swf,
            scaled_handle: OnceCell::new(),
            sliced: Default::default(),
            class: Lock::new(None),
        };

        Graphic(Gc::new(
            context.gc(),
            GraphicData {
                base: Default::default(),
                shared: Lock::new(Gc::new(context.gc(), shared)),
                class: Lock::new(None),
                avm2_object: Lock::new(None),
                drawing: OnceCell::new(),
            },
        ))
    }

    pub fn drawing_mut(&self) -> RefMut<'_, Drawing> {
        // AQW build: its bounds may change (see `display_object::pick_notes`).
        super::pick_notes::mark_from(self.parent());
        // (And what it draws: see `replay::lean_render`.)
        super::replay::mark_dirty(&self.base());
        self.0.drawing.get_or_init(Default::default).borrow_mut()
    }

    /// AQW build: draws its drawing (if it has one), for frame interpolation's replays.
    pub(crate) fn render_drawing(self, context: &mut RenderContext) {
        if let Some(drawing) = self.0.drawing.get() {
            drawing.borrow().render(context);
        }
    }

    fn set_shared(self, mc: &Mutation<'gc>, shared: Gc<'gc, GraphicShared<'gc>>) {
        unlock!(Gc::write(mc, self.0), GraphicData, shared).set(shared);
    }

    /// The tessellation of `shape` at about `current_scale`, from `cache` or made now (or
    /// queued, see `deferred_shapes`).
    pub(crate) fn handle_for(
        context: &mut RenderContext<'_, 'gc>,
        // (Only asked for where the shape must be made.)
        movie: impl FnOnce(&crate::library::Library<'gc>) -> Option<SwfMovie<'gc>>,
        shape: &Arc<shared_shapes::LazyShape>,
        cache: &Rc<RefCell<TessellationCache>>,
        current_scale: Measure,
    ) -> Option<ShapeHandle> {
        let mut current_scale = current_scale.at_least_min_size(&shape.shape_bounds, shape.records);
        // Since graphics are created from a shared shape, we may be able to reuse a
        // cached tessellation from another instance at a similar scale.
        let found = cache.borrow_mut().find_near_and_touch(&mut current_scale);
        if let Some(handle) = found {
            // AQW build: a tessellation still being made in the background (see
            // `deferred_shapes`) can only be drawn in a frame, where it's swapped in when done
            // (or left out). Anywhere else (`BitmapData.draw`: a snapshot, kept as it is) it's
            // made now.
            if deferred_shapes::is_placeholder(&handle) && !deferred_shapes::is_active() {
                let movie = movie(context.library)?;
                if let Some(queued) = deferred_shapes::queue_for_draw(
                    Some(movie),
                    || ruffle_render::backend::ShapeJob::Lazy(shape.clone()),
                    current_scale,
                    cache,
                ) {
                    cache.borrow_mut().replace(&handle, Some(queued.clone()));
                    return Some(queued);
                }
                let library = context.library.library_for_movie(movie)?;
                let made = context.renderer.register_shape_stretched(
                    (&*shape.get()).into(),
                    &MovieLibrarySource { library },
                    current_scale.scale,
                    current_scale.stretch,
                );
                cache.borrow_mut().replace(&handle, Some(made.clone()));
                return Some(made);
            }
            // Found a cached handle at a similar scale; reuse it.
            return Some(handle);
        }

        // Retessellate at the new scale
        let movie = movie(context.library)?;
        let library = context.library.library_for_movie(movie)?;
        let new_handle = if deferred_shapes::is_active() {
            // (Its parse, if it isn't held any more, is read by the worker.)
            let job = ruffle_render::backend::ShapeJob::Lazy(shape.clone());
            deferred_shapes::queue(movie, shape.id, job, current_scale, cache.clone(), true)
        } else if let Some(queued) = deferred_shapes::queue_for_draw(
            Some(movie),
            || ruffle_render::backend::ShapeJob::Lazy(shape.clone()),
            current_scale,
            cache,
        ) {
            queued
        } else {
            context.renderer.register_shape_stretched(
                (&*shape.get()).into(),
                &MovieLibrarySource { library },
                current_scale.scale,
                current_scale.stretch,
            )
        };

        let mut cache = cache.borrow_mut();
        tracing::debug!(
            "Graphic id={} retessellated: new_scale={:.2}, cache_size={}",
            shape.id,
            current_scale.scale,
            cache.len()
        );
        cache.insert(current_scale, new_handle.clone());
        Some(new_handle)
    }

    /// AQW build: 9-slice scaling. When this shape's parent has a scaling grid
    /// (`scale9Grid`, the SWF's DefineScalingGrid) and is scaled (no rotation or skew), Flash
    /// keeps the parts outside the grid at their size: corners aren't scaled, the side parts
    /// only along the side, the center normally. Returns the sliced shape's handle and the
    /// matrix to draw it with (the parent's scale is in the shape's points instead).
    fn sliced_handle(self, context: &mut RenderContext<'_, 'gc>) -> Option<(ShapeHandle, Matrix)> {
        let parent = self.parent()?;
        let grid = parent.scaling_grid();
        if grid.width() <= Twips::ZERO || grid.height() <= Twips::ZERO {
            return None;
        }
        let parent_matrix = parent.base().matrix();
        if parent_matrix.b != 0.0
            || parent_matrix.c != 0.0
            || parent_matrix.a <= 0.0
            || parent_matrix.d <= 0.0
            || (parent_matrix.a == 1.0 && parent_matrix.d == 1.0)
        {
            return None;
        }
        let slicing = scale9::Slicing::new(
            parent.bounds(BoundsMode::Engine),
            grid,
            parent_matrix.a.into(),
            parent_matrix.d.into(),
        )?;
        let child_matrix = self.base().matrix();
        // world = (parent's parent) * parent * child; drawn with (parent's parent) * the
        // parent's translation, as the sliced points already contain the parent's scale.
        let matrix = context.transform_stack.transform().matrix
            * child_matrix.inverse()?
            * Matrix::scale(1.0 / parent_matrix.a, 1.0 / parent_matrix.d);
        let current_scale = Measure::of(&matrix);

        let shared = self.0.shared.get();
        let key = scale9::Key::new(&child_matrix, &slicing);
        let (shape, cache) = {
            let mut sliced = shared.sliced.borrow_mut();
            let entry = match sliced.iter().position(|entry| entry.0 == key) {
                Some(index) => sliced.remove(index),
                None => {
                    if sliced.len() >= scale9::CACHE_SIZE {
                        sliced.remove(0);
                    }
                    (
                        key,
                        shared_shapes::LazyShape::kept(scale9::slice_shape(
                            &shared.shape.get(),
                            &child_matrix,
                            &slicing,
                        )),
                        TessellationCache::new_shared(),
                    )
                }
            };
            // Most recently used last.
            let found = (entry.1.clone(), entry.2.clone());
            sliced.push(entry);
            found
        };
        let handle = Self::handle_for(
            context,
            |_| Some(shared.movie),
            &shape,
            &cache,
            current_scale,
        )?;
        Some((handle, matrix))
    }
}

impl<'gc> TDisplayObject<'gc> for Graphic<'gc> {
    fn base(self) -> Gc<'gc, DisplayObjectBase<'gc>> {
        HasPrefixField::as_prefix_gc(self.0)
    }

    fn id(self) -> CharacterId {
        self.0.shared.get().id
    }

    fn self_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        let include_strokes = mode.includes_strokes();

        if let Some(drawing) = self.0.drawing.get() {
            drawing.borrow().self_bounds(include_strokes)
        } else if include_strokes {
            self.0.shared.get().shape_bounds
        } else {
            self.0.shared.get().edge_bounds
        }
    }

    fn construct_frame(self, context: &mut UpdateContext<'gc>) {
        // AQW build: check `object2` first. `movie()` clones an `Arc` (two atomic ops), and
        // every goto re-runs this for every shape on stage, almost all already constructed.
        if self.object2().is_none() && self.movie().is_action_script_3() {
            let class_object = self
                .0
                .class
                .get()
                .unwrap_or_else(|| context.avm2.classes().shape);

            let mut activation = Avm2Activation::from_nothing(context);

            match Avm2StageObject::for_display_object_childless(
                &mut activation,
                self.into(),
                class_object,
            ) {
                Ok(object) => self.set_object2(activation.context, object),
                Err(err) => {
                    Avm2::uncaught_error(
                        &mut activation,
                        Some(self.into()),
                        err,
                        "Error running AVM2 construction for shape",
                    );
                }
            }

            self.on_construction_complete(context);
        }
    }

    fn replace_with(self, context: &mut UpdateContext<'gc>, id: CharacterId) {
        // Static assets like Graphics can replace themselves via a PlaceObject tag with PlaceObjectAction::Replace.
        // This does not create a new instance, but instead swaps out the underlying static data to point to the new art.
        if let Some(new_graphic) = context
            .library
            .library_for_movie_mut(self.movie())
            .get_graphic(id)
        {
            self.set_shared(context.gc(), new_graphic.0);
        } else {
            tracing::warn!("PlaceObject: expected Graphic at character ID {}", id);
        }
        self.invalidate_cached_bitmap();
    }

    fn render_self(self, context: &mut RenderContext<'_, 'gc>) {
        if !context.is_offscreen
            && !self.world_bounds(BoundsMode::Engine).intersects(
                &crate::display_object::interp::cull_bounds(context.stage.view_bounds()),
            )
        {
            // Off-screen; culled
            return;
        }

        if let Some(drawing) = self.0.drawing.get() {
            drawing.borrow().render(context);
            // AQW build: recorded for frame interpolation's next pictures (see `replay`).
            if let Some(recorder) = context.recorder.as_deref_mut() {
                recorder.drawing(&context.commands, self.into());
            }
        } else if self.0.shared.get().shape.records != 0 {
            let transform = context.transform_stack.transform();

            if let Some((handle, matrix)) = self.sliced_handle(context) {
                context.commands.render_shape(
                    handle,
                    Transform {
                        matrix,
                        ..transform
                    },
                );
                return;
            }

            // Calculate the current scale from the transform, to determine if
            // we can reuse a cached tessellation or need to retessellate.
            let current_scale = Measure::of(&transform.matrix);

            // The shape has survived culling and needs its first ordinary
            // mesh. Use the same cache for instances, deferred work and replay.
            let shared = self.0.shared.get();
            let cache = shared.mesh_cache();
            if let Some(handle) = Self::handle_for(
                context,
                |_| Some(shared.movie),
                &shared.shape,
                cache,
                current_scale,
            ) {
                context.commands.render_shape(handle, transform);
                // AQW build: recorded for frame interpolation's next pictures (see `replay`).
                if let Some(recorder) = context.recorder.as_deref_mut()
                    && recorder.recording()
                {
                    recorder.shape(
                        &context.commands,
                        crate::library::Library::movie_addr(shared.movie),
                        shared.shape.clone(),
                        cache.clone(),
                    );
                }
            }
        }
    }

    fn hit_test_shape(
        self,
        _context: &mut UpdateContext<'gc>,
        point: Point<Twips>,
        options: HitTestOptions,
    ) -> bool {
        // Transform point to local coordinates and test.
        if (!options.contains(HitTestOptions::SKIP_INVISIBLE) || self.visible())
            && self.world_bounds(BoundsMode::Engine).contains(point)
        {
            let Some(local_matrix) = self.global_to_local_matrix() else {
                return false;
            };
            let point = local_matrix * point;
            if let Some(drawing) = self.0.drawing.get() {
                if drawing.borrow().hit_test(point, &local_matrix) {
                    return true;
                }
            } else {
                let shape = self.0.shared.get().shape.get_for_pick();
                return ruffle_render::shape_utils::shape_hit_test(&shape, point, &local_matrix);
            }
        }

        false
    }

    fn post_instantiation(
        self,
        context: &mut UpdateContext<'gc>,
        _init_object: Option<Avm1Object<'gc>>,
        _instantiated_by: Instantiator,
        _run_frame: bool,
    ) {
        if self.movie().is_action_script_3() {
            self.set_default_instance_name(context);
        }
    }

    fn movie(self) -> SwfMovie<'gc> {
        self.0.shared.get().movie
    }

    fn object1(self) -> Option<Avm1Object<'gc>> {
        None
    }

    fn object2(self) -> Option<Avm2StageObject<'gc>> {
        self.0.avm2_object.get()
    }

    fn set_object2(self, context: &mut UpdateContext<'gc>, to: Avm2StageObject<'gc>) {
        let mc = context.gc();
        unlock!(Gc::write(mc, self.0), GraphicData, avm2_object).set(Some(to));
    }

    fn as_drawing(&self) -> Option<RefMut<'_, Drawing>> {
        Some(self.drawing_mut())
    }
}

/// Data shared between all instances of a Graphic.
#[derive(Collect)]
#[collect(no_drop)]
struct GraphicShared<'gc> {
    movie: SwfMovie<'gc>,
    id: CharacterId,

    /// AQW build: its parse is only held while it is used (see `shared_shapes::LazyShape`).
    #[collect(require_static)]
    shape: Arc<shared_shapes::LazyShape>,

    #[collect(require_static)]
    shape_bounds: Rectangle<Twips>,

    #[collect(require_static)]
    edge_bounds: Rectangle<Twips>,

    /// Only allocate and register a tessellation cache when drawn. Library
    /// symbols can remain unused for the whole lifetime of a loaded movie.
    #[collect(require_static)]
    scaled_handle: OnceCell<Rc<RefCell<TessellationCache>>>,
    /// AQW build: 9-slice scaled versions of the shape, least recently used first (see
    /// `Graphic::sliced_handle`).
    #[collect(require_static)]
    sliced: RefCell<Vec<scale9::Entry>>,

    /// The class of the symbol's instances (see `GraphicSymbol`).
    class: Lock<Option<Avm2ClassObject<'gc>>>,
}

impl GraphicShared<'_> {
    fn mesh_cache(&self) -> &Rc<RefCell<TessellationCache>> {
        self.scaled_handle
            .get_or_init(TessellationCache::new_shared)
    }
}

#[test]
fn instances_share_one_lazy_mesh_cache() {
    let player = crate::player::PlayerBuilder::new()
        .with_movie(crate::aqw_bench::root_movie())
        .build();
    let mut player = player.lock().unwrap();
    player.mutate_with_update_context(|context| {
        let symbol = GraphicSymbol(Graphic::empty(context).0.shared.get());
        let copy = symbol.instantiate(context.gc());
        let original = symbol.0;
        let instance = copy.0.shared.get();
        assert!(original.scaled_handle.get().is_none());
        let cache = instance.mesh_cache();
        assert!(Rc::ptr_eq(cache, original.mesh_cache()));
    });
}

/// AQW build: parsed shapes shared between identical shape tags.
///
/// AQW loads a gear file once for every player wearing it (1,763 SWFs loaded for 596
/// distinct URLs in a busy session), and each copy parsed its shapes again: a parsed shape
/// is several times the size of its tag (one record per edge), and those were the biggest
/// part of the heap that wasn't AS3 data (290 MB of 2.2 GB counted). A shape tag whose bytes
/// are the same as one parsed before, still in use, gets that parse (read-only; everything
/// per copy, the movie, its library and its tessellations, stays per graphic). Lazy shapes
/// keep the source available for an exact comparison on a possible hit.
pub mod shared_shapes {
    use ruffle_common::tag_utils::SwfSlice;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::hash::Hasher;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, PoisonError, Weak};

    // Source hash, second hash for eager parses, length, DefineShape version,
    // and whether the containing SWF permits smoothed bitmap fills.
    type Key = (u64, u64, usize, u8, bool);

    /// A shape tag's parse, held only while it is used.
    ///
    /// The parsed outlines were the largest single part of the heap in a crowded room (a
    /// census of 2026-11-19: about 150 MB of 466, 254 files loaded), and nearly all of them
    /// are never looked at again once the shape has its mesh: only a tessellation at a new
    /// size and a precise hit test read them. With `RUFFLE_LAZY_SHAPES`, a parse nobody asked
    /// for during `KEEP_TICKS` sweeps (about 15 seconds of frames) is dropped, on a thread of
    /// its own, and `get` reads the tag again from the movie's data. What a frame needs
    /// without the parse (id, bounds, record count, bitmap ids) is kept here. A background
    /// tessellation reads it on its worker thread (`ShapeJob::Lazy`), not in the frame; a
    /// shape that was hit-tested keeps its parse for some minutes (the mouse comes back to what
    /// it was over; Turu: not for good, in a session of days that is every shape the mouse ever
    /// crossed). Without the switch, and for shapes made in memory, the parse is always
    /// held, as before.
    pub struct LazyShape {
        pub id: swf::CharacterId,
        pub shape_bounds: swf::Rectangle<swf::Twips>,
        pub edge_bounds: swf::Rectangle<swf::Twips>,
        /// How many records its parse has.
        pub records: usize,
        bitmap_ids: Box<[swf::CharacterId]>,
        /// The tag's body and the DefineShape version; none for a shape made in memory.
        source: Option<(SwfSlice, u8)>,
        parsed: Mutex<Option<Arc<swf::Shape>>>,
        /// `TICK` at its last use (after a hit test, `PICK_TICKS` later than that), or `KEPT`.
        used: AtomicU32,
        this: Weak<LazyShape>,
    }

    /// `LazyShape::used` of a parse that is never dropped.
    const KEPT: u32 = u32::MAX;
    /// Frames between two sweeps.
    const SWEEP_FRAMES: u32 = 64;
    /// Sweeps a parse is held for after its last use.
    const KEEP_TICKS: u32 = 6;
    /// Turu: how many sweeps longer a parse is held for after a hit test (about 5 minutes).
    const PICK_TICKS: u32 = 112;

    /// (`SWEEP_FRAMES`, `KEEP_TICKS`); with `RUFFLE_TEST_LAZY_SHAPES_EAGER` (testing) a parse
    /// is dropped in the frame after its last use, so that nearly every use reads the tag
    /// again.
    fn pace() -> (u32, u32) {
        static EAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *EAGER.get_or_init(|| std::env::var_os("RUFFLE_TEST_LAZY_SHAPES_EAGER").is_some()) {
            (1, 1)
        } else {
            (SWEEP_FRAMES, KEEP_TICKS)
        }
    }

    /// Sweeps so far.
    static TICK: AtomicU32 = AtomicU32::new(0);
    /// The lazy shapes that hold a parse which may be dropped.
    static HELD: Mutex<Vec<Weak<LazyShape>>> = Mutex::new(Vec::new());
    /// Parses dropped, parses read again, for the perf log.
    static DROPPED: AtomicU64 = AtomicU64::new(0);
    static READ_AGAIN: AtomicU64 = AtomicU64::new(0);
    /// Of those, the ones read on the thread that runs the frames (a hit test, a tessellation
    /// outside a frame's background batch); the rest were read by a worker.
    static READ_IN_FRAME: AtomicU64 = AtomicU64::new(0);
    /// Times a hit test made a lazy shape's parse be held for longer.
    static PICKED: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Copy)]
    struct LazyOptions {
        verify: bool,
        trace_scan: bool,
    }

    // Scanning happens during load, before any worker receives a shape.
    // Publish timing from the periodic memory report, outside the scan loop.
    #[derive(Default)]
    struct ScanTimes {
        tags: u64,
        records: u64,
        total: std::time::Duration,
        longest: std::time::Duration,
    }

    // Turu: single TLS slot for `shared_shapes` to stay within Android Bionic's 128 pthread_key_t limit.
    struct SharedShapesTls {
        /// Whether this thread runs the frames (it calls `sweep`).
        runs_frames: Cell<bool>,
        scan_times: Cell<ScanTimes>,
        sweep_calls: Cell<u32>,
        shapes: RefCell<HashMap<Key, Weak<LazyShape>>>,
        /// Entry count at which entries whose shape is gone are removed.
        next_prune: Cell<usize>,
        /// (Shape tags parsed, shape tags given an existing parse), for the perf log.
        counts: Cell<(u64, u64)>,
    }

    impl Default for SharedShapesTls {
        fn default() -> Self {
            Self {
                runs_frames: Cell::new(false),
                scan_times: Cell::new(ScanTimes::default()),
                sweep_calls: Cell::new(0),
                shapes: RefCell::new(HashMap::new()),
                next_prune: Cell::new(1024),
                counts: Cell::new((0, 0)),
            }
        }
    }

    thread_local! {
        static TLS: SharedShapesTls = SharedShapesTls::default();
    }

    #[cold]
    fn record_scan(elapsed: std::time::Duration, records: usize) {
        TLS.with(|tls| {
            let mut batch = tls.scan_times.take();
            batch.tags += 1;
            batch.records += records as u64;
            batch.total += elapsed;
            batch.longest = batch.longest.max(elapsed);
            tls.scan_times.set(batch);
        });
    }

    /// Whether parses are dropped when idle (`RUFFLE_LAZY_SHAPES`; `=verify` also reads every
    /// new shape's tag again at once and compares the two parses).
    fn lazy() -> Option<LazyOptions> {
        static MODE: std::sync::OnceLock<Option<LazyOptions>> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var_os("RUFFLE_LAZY_SHAPES").map(|value| LazyOptions {
                verify: value == "verify",
                trace_scan: std::env::var_os("RUFFLE_TRACE_SHAPES").is_some(),
            })
        })
    }

    impl LazyShape {
        /// A shape whose parse is held from the start.
        fn holding(shape: swf::Shape, source: Option<(SwfSlice, u8)>) -> Arc<Self> {
            let held = source.is_some();
            let lazy = Arc::new_cyclic(|this| LazyShape {
                id: shape.id,
                shape_bounds: shape.shape_bounds.clone(),
                edge_bounds: shape.edge_bounds.clone(),
                records: shape.shape.len(),
                bitmap_ids: ruffle_render::backend::shape_bitmap_ids(&shape).into(),
                source,
                parsed: Mutex::new(Some(Arc::new(shape))),
                used: AtomicU32::new(if held {
                    TICK.load(Ordering::Relaxed)
                } else {
                    KEPT
                }),
                this: this.clone(),
            });
            if held {
                HELD.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(lazy.this.clone());
            }
            lazy
        }

        /// A shape made in memory (or with the switch off): its parse is always held.
        pub fn kept(shape: swf::Shape) -> Arc<Self> {
            Self::holding(shape, None)
        }

        /// A shape tag's. `slice` is the tag's body; `parse` reads it whole. With the switch
        /// the tag is only scanned here (`Reader::scan_define_shape`: nothing of it stays
        /// allocated), and its parse is made when first asked for: for nearly every shape
        /// by the background tessellation of its first picture, on a worker thread, whose
        /// memory is not the main thread's. A parse made at load sat between the long-lived
        /// objects made around it and left holes in their pages when it was dropped
        /// (measured: the live bytes went down by 100 MB, the working set by nothing).
        pub fn of_tag(
            version: u8,
            slice: impl FnOnce() -> SwfSlice,
            parse: impl FnOnce() -> swf::error::Result<swf::Shape>,
        ) -> swf::error::Result<Arc<Self>> {
            let Some(options) = lazy() else {
                return Ok(Self::kept(parse()?));
            };
            let slice = slice();
            if slice.is_empty() {
                // (Not inside its movie's data: nothing to read it from again.)
                return Ok(Self::kept(parse()?));
            }
            let start = options.trace_scan.then(std::time::Instant::now);
            let summary = slice.read_from(0).scan_define_shape(version)?;
            if let Some(start) = start {
                record_scan(start.elapsed(), summary.records);
            }
            if options.verify {
                let shape = parse()?;
                let same = summary.id == shape.id
                    && summary.shape_bounds == shape.shape_bounds
                    && summary.edge_bounds == shape.edge_bounds
                    && summary.records == shape.shape.len()
                    && summary.bitmap_ids == ruffle_render::backend::shape_bitmap_ids(&shape)
                    && slice
                        .read_from(0)
                        .read_define_shape_with_capacity(version, summary.records)
                        .ok()
                        .as_ref()
                        == Some(&shape);
                if !same {
                    tracing::error!(
                        target: "ruffle_aqw_perf",
                        "LAZY SHAPES VERIFY: shape {} scanned or read again from its tag is not what was parsed",
                        shape.id
                    );
                }
            }
            Ok(Arc::new_cyclic(|this| LazyShape {
                id: summary.id,
                shape_bounds: summary.shape_bounds,
                edge_bounds: summary.edge_bounds,
                records: summary.records,
                bitmap_ids: summary.bitmap_ids.into(),
                source: Some((slice, version)),
                parsed: Mutex::new(None),
                used: AtomicU32::new(TICK.load(Ordering::Relaxed)),
                this: this.clone(),
            }))
        }

        fn read(&self) -> swf::Shape {
            let empty = || swf::Shape {
                version: 1,
                id: self.id,
                shape_bounds: self.shape_bounds.clone(),
                edge_bounds: self.edge_bounds.clone(),
                flags: swf::ShapeFlag::empty(),
                styles: swf::ShapeStyles {
                    fill_styles: Vec::new(),
                    line_styles: Vec::new(),
                },
                shape: Vec::new(),
            };
            let Some((slice, version)) = &self.source else {
                return empty();
            };
            slice
                .read_from(0)
                .read_define_shape_with_capacity(*version, self.records)
                .unwrap_or_else(|error| {
                    // (It was read from these bytes before.)
                    tracing::error!("shape {} could not be read again: {error}", self.id);
                    empty()
                })
        }

        /// The parse: the one held, or read from the tag again (and then held for a while).
        pub fn get(&self) -> Arc<swf::Shape> {
            // (Never earlier: a hit test may have set it ahead, and `KEPT` is the latest.)
            self.used
                .fetch_max(TICK.load(Ordering::Relaxed), Ordering::Relaxed);
            let shape = {
                let mut parsed = self.parsed.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(shape) = parsed.as_ref() {
                    return shape.clone();
                }
                let shape = Arc::new(self.read());
                *parsed = Some(shape.clone());
                shape
            };
            READ_AGAIN.fetch_add(1, Ordering::Relaxed);
            if TLS.with(|tls| tls.runs_frames.get()) {
                READ_IN_FRAME.fetch_add(1, Ordering::Relaxed);
            }
            if self.used.load(Ordering::Relaxed) != KEPT {
                HELD.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(self.this.clone());
            }
            shape
        }

        /// The parse for a hit test, held for longer (`PICK_TICKS`): what the mouse was over
        /// once it is over again, and a hit test runs in the frame.
        ///
        /// Turu: Mugetsu holds it for good.
        pub fn get_for_pick(&self) -> Arc<swf::Shape> {
            let now = TICK.load(Ordering::Relaxed);
            if self.used.fetch_max(now + PICK_TICKS, Ordering::Relaxed) <= now {
                PICKED.fetch_add(1, Ordering::Relaxed);
            }
            self.get()
        }
    }

    impl ruffle_render::backend::LazyShapeSource for LazyShape {
        /// For a background tessellation: the parse that is held, or one read now that
        /// nobody else gets. The worker uses it and frees it itself, at once: held for a
        /// while and then freed by another thread, such parses left the workers' pages full
        /// of holes for the meshes they go on making (measured: 1 % fewer pictures a second
        /// in a room with shape tweens, in 8 runs of 8).
        fn shape(&self) -> Arc<swf::Shape> {
            let held = self
                .parsed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            held.unwrap_or_else(|| {
                READ_AGAIN.fetch_add(1, Ordering::Relaxed);
                if TLS.with(|tls| tls.runs_frames.get()) {
                    READ_IN_FRAME.fetch_add(1, Ordering::Relaxed);
                }
                Arc::new(self.read())
            })
        }

        fn record_count_and_bounds(&self) -> (usize, &swf::Rectangle<swf::Twips>) {
            (self.records, &self.shape_bounds)
        }

        fn bitmap_ids(&self) -> &[swf::CharacterId] {
            &self.bitmap_ids
        }
    }

    /// Once a frame: every `SWEEP_FRAMES`th call drops the parses not used for `KEEP_TICKS`
    /// sweeps. What is dropped is freed on a thread of its own (a room's shapes are hundreds
    /// of thousands of small blocks).
    pub fn sweep() {
        TLS.with(|tls| tls.runs_frames.set(true));
        let (sweep_frames, keep_ticks) = pace();
        if lazy().is_none()
            || TLS.with(|tls| tls.sweep_calls.replace(tls.sweep_calls.get() + 1)) % sweep_frames
                != 0
        {
            return;
        }
        TICK.fetch_add(1, Ordering::Relaxed);
        drop_unused(keep_ticks);
    }

    /// Turu: drops every parse that can be read again, however lately it was used: memory is
    /// short (`tessellation_cache::evict_unused`), and a paused player sweeps nothing.
    pub fn drop_all() {
        drop_unused(0);
    }

    /// Drops the parses not used for `keep_ticks` sweeps; with 0, all but the `KEPT` ones.
    fn drop_unused(keep_ticks: u32) {
        let now = TICK.load(Ordering::Relaxed);
        let mut dropped = Vec::new();
        HELD.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|lazy| {
                let Some(lazy) = lazy.upgrade() else {
                    return false;
                };
                let used = lazy.used.load(Ordering::Relaxed);
                if used == KEPT {
                    return false;
                }
                if now.saturating_sub(used) < keep_ticks {
                    return true;
                }
                let parse = lazy
                    .parsed
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                dropped.extend(parse);
                false
            });
        if dropped.is_empty() {
            return;
        }
        DROPPED.fetch_add(dropped.len() as u64, Ordering::Relaxed);
        #[cfg(not(target_family = "wasm"))]
        {
            static DROPPER: std::sync::OnceLock<
                Option<std::sync::mpsc::Sender<Vec<Arc<swf::Shape>>>>,
            > = std::sync::OnceLock::new();
            let dropper = DROPPER.get_or_init(|| {
                let (sender, receiver) = std::sync::mpsc::channel::<Vec<Arc<swf::Shape>>>();
                std::thread::Builder::new()
                    .name("shape-parses".into())
                    .spawn(move || {
                        for parses in receiver {
                            drop(parses);
                        }
                    })
                    .ok()
                    .map(|_| sender)
            });
            if let Some(dropper) = dropper {
                let _ = dropper.send(dropped);
            }
        }
    }

    /// (Parses dropped when idle, parses made from a tag after its load, of those on the
    /// frames' thread, parses held now that may be dropped, hit tests that made one be
    /// held for longer), for the perf log.
    pub fn lazy_counts() -> (u64, u64, u64, usize, u64) {
        if lazy().is_some_and(|options| options.trace_scan) {
            let batch = TLS.with(|tls| tls.scan_times.take());
            if batch.tags != 0 {
                tracing::info!(
                    target: "ruffle_aqw_perf",
                    "shape scans since last report: {} tags, {} records, {:.3} ms total, {:.3} ms longest",
                    batch.tags,
                    batch.records,
                    batch.total.as_secs_f64() * 1000.0,
                    batch.longest.as_secs_f64() * 1000.0,
                );
            }
        }
        (
            DROPPED.load(Ordering::Relaxed),
            READ_AGAIN.load(Ordering::Relaxed),
            READ_IN_FRAME.load(Ordering::Relaxed),
            HELD.lock().unwrap_or_else(PoisonError::into_inner).len(),
            PICKED.load(Ordering::Relaxed),
        )
    }

    fn key(bytes: &[u8], version: u8, swf_version: u8, check_source: bool) -> Key {
        let mut sip = std::hash::DefaultHasher::new();
        sip.write(bytes);
        let second = if check_source {
            0
        } else {
            // Eager shapes do not hold the movie's bytes. Keep both hashes here.
            let mut fnv = fnv::FnvHasher::default();
            fnv.write(bytes);
            fnv.finish()
        };
        // Reader::read_fill_style changes bitmap smoothing at SWF 8, including
        // fills inside line styles and new style tables. Later versions can share.
        (sip.finish(), second, bytes.len(), version, swf_version >= 8)
    }

    fn source_matches(source: Option<&(SwfSlice, u8)>, bytes: &[u8]) -> bool {
        source.is_some_and(|(slice, _)| slice.data() == bytes)
    }

    /// The parse of a shape tag (`bytes`, of DefineShape `version`): one made before for the
    /// same bytes if it's still in use, otherwise `parse()`'s. `slice`: `bytes` as a slice of
    /// its movie's data, to read the tag again later (see `LazyShape`).
    pub fn parsed(
        bytes: &[u8],
        version: u8,
        swf_version: u8,
        slice: impl FnOnce() -> SwfSlice,
        parse: impl FnOnce() -> swf::error::Result<swf::Shape>,
    ) -> swf::error::Result<Arc<LazyShape>> {
        // `RUFFLE_NO_SHARED_PARSES`: every tag parsed on its own, as before (A/B). (Not
        // `RUFFLE_NO_SHARED_SHAPES`: that is the GPU-side switch, one buffer per shape, and
        // part of safe mode.)
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("RUFFLE_NO_SHARED_PARSES").is_some()) {
            TLS.with(|tls| {
                let (parsed, reused) = tls.counts.get();
                tls.counts.set((parsed + 1, reused));
            });
            return LazyShape::of_tag(version, slice, parse);
        }
        let check_source = lazy().is_some();
        let key = key(bytes, version, swf_version, check_source);
        if let Some(shape) = TLS.with(|tls| tls.shapes.borrow().get(&key).and_then(Weak::upgrade))
            && (!check_source || source_matches(shape.source.as_ref(), bytes))
        {
            TLS.with(|tls| {
                let (parsed, reused) = tls.counts.get();
                tls.counts.set((parsed, reused + 1));
            });
            return Ok(shape);
        }
        let shape = LazyShape::of_tag(version, slice, parse)?;
        TLS.with(|tls| {
            let mut shapes = tls.shapes.borrow_mut();
            // A tag outside the movie data falls back to an eager parse. There
            // are no original bytes to verify against a later lazy lookup.
            if !check_source || shape.source.is_some() {
                if shapes.len() >= tls.next_prune.get() {
                    shapes.retain(|_, shape| shape.strong_count() > 0);
                    tls.next_prune.set((shapes.len() * 2).max(1024));
                }
                shapes.insert(key, Arc::downgrade(&shape));
            }
            let (parsed, reused) = tls.counts.get();
            tls.counts.set((parsed + 1, reused));
        });
        Ok(shape)
    }

    /// Diagnostic only. Visit live shared sources without parsing them, changing
    /// their last-use marks, or keeping another registry of movie buffers.
    pub(crate) fn visit_sources(mut visit: impl FnMut(&SwfSlice)) {
        TLS.with(|tls| {
            let shapes = tls.shapes.borrow();
            for weak in shapes.values() {
                if let Some(shape) = weak.upgrade()
                    && let Some((source, _)) = &shape.source
                {
                    visit(source);
                }
            }
        });
    }

    #[test]
    fn shared_shape_keys_follow_bitmap_smoothing_and_tag_version() {
        let bytes = [1, 0, 0, 1, 0x40, 7, 0, 0, 0, 0x10, 0];
        let smoothed = |swf_version| {
            let mut reader = swf::read::Reader::new(&bytes, swf_version);
            let shape = reader.read_define_shape(1).unwrap();
            matches!(
                &shape.styles.fill_styles[0],
                swf::FillStyle::Bitmap {
                    is_smoothed: true,
                    ..
                }
            )
        };
        assert!(!smoothed(7));
        assert!(smoothed(8));
        for check in [true, false] {
            let modern = key(&bytes, 1, 8, check);
            assert_ne!(modern, key(&bytes, 1, 7, check));
            assert_ne!(modern, key(&bytes, 2, 8, check));
            assert_eq!(modern, key(&bytes, 1, 32, check));
        }
    }

    #[test]
    fn lazy_shape_hit_requires_exact_source_bytes() {
        gc_arena::arena::rootless_mutate(|mc| {
            let movie = crate::tag_utils::SwfMovie::new(mc, crate::aqw_bench::root_movie());
            let source = (SwfSlice::from(movie), 1);
            let mut bytes = source.0.data().to_vec();
            assert!(source_matches(Some(&source), &bytes));
            bytes[0] ^= 1;
            assert!(!source_matches(Some(&source), &bytes));
            assert!(!source_matches(None, &bytes));
        });
    }

    /// Turu: a parse goes some sweeps after its last use, later after a hit test, and at once
    /// when memory is short. (The only test that moves `TICK`: nothing sweeps in the others.)
    #[test]
    fn idle_parses_are_dropped_also_after_a_hit_test() {
        gc_arena::arena::rootless_mutate(|mc| {
            let movie = crate::tag_utils::SwfMovie::new(mc, crate::aqw_bench::root_movie());
            let bytes = [1, 0, 0, 1, 0x40, 7, 0, 0, 0, 0x10, 0];
            let shape = || {
                swf::read::Reader::new(&bytes, 8)
                    .read_define_shape(1)
                    .unwrap()
            };
            let lazy = || LazyShape::holding(shape(), Some((SwfSlice::from(movie), 1)));
            let held = |lazy: &LazyShape| lazy.parsed.lock().unwrap().is_some();
            let sweeps = |n: u32| {
                TICK.fetch_add(n, Ordering::Relaxed);
                drop_unused(KEEP_TICKS);
            };
            let (drawn, picked, kept) = (lazy(), lazy(), LazyShape::kept(shape()));
            drawn.get();
            picked.get_for_pick();
            // (A draw after the hit test doesn't shorten it.)
            picked.get();
            sweeps(KEEP_TICKS - 1);
            assert!(held(&drawn) && held(&picked));
            sweeps(1);
            assert!(!held(&drawn) && held(&picked));
            sweeps(PICK_TICKS);
            assert!(!held(&picked));

            let picked = lazy();
            picked.get_for_pick();
            drop_all();
            assert!(!held(&picked) && held(&kept));
        });
    }

    /// (Shape tags parsed, shape tags given an existing parse) so far, for the perf log.
    pub fn counts() -> (u64, u64) {
        TLS.with(|tls| tls.counts.get())
    }
}

/// AQW build: tessellating the shapes a frame needs on all cores, in the background.
///
/// A graphic is tessellated at the scale it's drawn at, the first time it's drawn at about
/// that scale (`Graphic::shape_handle`). When a crowded room loads, that's hundreds of shapes in
/// a single render. While `Player::render` builds the frame's commands (`Scope`), a missing
/// tessellation is queued instead and a placeholder handle goes into the commands and the
/// shape's cache; `resolve` then starts the queue on the thread pool
/// (`RenderBackend::start_shapes`, each shape on its own) and swaps the placeholders for the
/// real handles, before the commands reach the renderer. Same meshes, same caching decisions
/// (later instances at a similar scale reuse the pending entry, as they would reuse the
/// finished one).
///
/// The frame waits for its shapes only so long (`set_wait`; the game's player sets it, tests
/// and other renders wait for all): a single very detailed shape takes one core up to 85 ms
/// (a 26,000-record armor), so a room where several players wear it froze for 70-200 ms on
/// entry. A shape not done by then isn't drawn in this frame (its placeholder stays in its
/// cache, so no other instance queues it again); a later frame swaps it in once it's done.
/// Shapes the frame can't do without are always waited for: a mask (missing, it would hide its
/// content or show it unmasked) and a layer erasing or cutting out (Erase, Alpha blends).
/// A cached object's content (cacheAsBitmap: drawn once and kept) used to be waited for too,
/// which on a laptop froze room entry for 70-150 ms per detailed map shape: now a cached
/// object whose shapes aren't ready keeps its last picture (or, drawn into a new texture
/// that has none, is drawn blank: the texture cleared) and is marked, so it's redrawn in the
/// next picture, and again until its shapes are done (see `take_cache_pending`);
/// `RUFFLE_WAIT_CACHED_SHAPES` waits for them as before. Except in a picture that is mostly
/// new (a room just entered, see `entry_hold`): its cached objects drawn for the first time
/// are the map's pieces, and blank they showed as black sections for a moment, so that
/// picture is held for their shapes again, up to a tenth of a second. Renders
/// outside `Player::render` (e.g. `BitmapData.draw`) still tessellate immediately.
/// `RUFFLE_SERIAL_SHAPES` tessellates each shape immediately, one at a time.
///
/// `RUFFLE_SHAPE_BUDGET` (off unless set): a finished tessellation still has to be uploaded
/// to the GPU, on this thread, and every one found finished was uploaded in the frame that
/// found it: when players walk into a room that is hundreds of shapes in one frame (26-34 ms
/// on a fast PC with DirectX 12, 90-175 ms on a laptop's built-in graphics, i.e. the hitch on
/// entering a room). With the switch a frame uploads for a few milliseconds and leaves the
/// rest for the next frames (`READY`); a shape waiting for its upload counts as still being
/// tessellated, so it is drawn a few frames later, as one that was not done in time. Only in
/// frames that do not wait for all their shapes (the game's), and never for a shape the frame
/// cannot do without.
pub mod deferred_shapes {
    use crate::library::{Library, MovieLibrarySource};
    use crate::tag_utils::SwfMovie;
    use crate::tessellation_cache::{Measure, TessellationCache};
    use ruffle_render::backend::null::NullBitmapSource;
    use ruffle_render::backend::{BitmapCacheEntry, RenderBackend, ShapeHandle, ShapeHandleImpl};
    use ruffle_render::bitmap::{
        BitmapHandle, BitmapHandleImpl, BitmapSize, BitmapSource, PixelRegion, SyncHandle,
    };
    use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
    use ruffle_render::quality::StageQuality;
    use std::cell::{Cell, RefCell};
    use std::collections::{HashMap, HashSet};
    use std::rc::Rc;
    use std::sync::{Arc, Weak};
    use std::time::{Duration, Instant};
    use swf::BlendMode;

    /// Stands in for a tessellation that isn't done yet. Never reaches a renderer.
    #[derive(Debug)]
    struct Placeholder;

    impl ShapeHandleImpl for Placeholder {}

    // One record per placeholder for this resolve. Only Pending entries are
    // dependencies. Finished(None) removes a draw without keeping a cache waiting.
    enum Resolution {
        Pending(u64),
        Finished(Option<ShapeHandle>),
    }

    type Resolutions = fnv::FnvHashMap<*const (), Resolution>;

    /// Common cache entries wait for very few shapes. Large entries and their
    /// ancestors can accumulate hundreds. Keep first-seen order in both cases.
    #[derive(Default)]
    struct CacheTickets {
        ids: smallvec::SmallVec<[u64; 2]>,
        index: Option<Box<fnv::FnvHashSet<u64>>>,
    }

    impl CacheTickets {
        fn insert(&mut self, ticket: u64) {
            if self.ids.len() >= 32 && self.index.is_none() {
                self.index = Some(Box::new(self.ids.iter().copied().collect()));
            }
            let new = match &mut self.index {
                Some(index) => index.insert(ticket),
                None => !self.ids.contains(&ticket),
            };
            if new {
                self.ids.push(ticket);
            }
        }

        fn merge(&mut self, other: &Self) {
            if self.ids.is_empty() {
                // The child's tickets are already unique. Delay building an index
                // until another child actually needs to merge into this entry.
                self.ids.extend_from_slice(&other.ids);
            } else {
                for &ticket in &other.ids {
                    self.insert(ticket);
                }
            }
        }
    }

    struct Job {
        /// The movie by its address (see `Library::movie_addr`): a job can outlive the render
        /// it was queued in, and this is a thread-local.
        movie: usize,
        /// The shape's character id.
        id: swf::CharacterId,
        shape: ruffle_render::backend::ShapeJob,
        scale: Measure,
        target: Target,
        placeholder: ShapeHandle,
        /// Whether the frame it's queued in waits for it (as long as it waits for any). Not
        /// for one that's known to take longer than that (a very detailed tween's frame).
        wait: bool,
    }

    /// Who holds a job's placeholder and gets its handle.
    enum Target {
        Cache(Rc<RefCell<TessellationCache>>),
        InBetween(Rc<InBetween>),
    }

    impl Job {
        fn finish(&self, handle: Option<ShapeHandle>, micros: u64) {
            match &self.target {
                Target::Cache(cache) => cache.borrow_mut().replace(&self.placeholder, handle),
                Target::InBetween(shape) => {
                    shape.micros.set(Some(micros));
                    *shape.handle.borrow_mut() = handle;
                }
            }
        }
    }

    /// A tween's shape between two frames (see `MorphShapeShared::get_blended_shape`). The
    /// picture it's asked for waits for it, but it's made on the thread pool while the rest of
    /// the picture is put together: in a busy room there are dozens of them in every picture.
    pub struct InBetween {
        /// Its placeholder until it's done; `None` if it couldn't be made (a placeholder must
        /// never outlive its picture: it would reach the renderer).
        handle: RefCell<Option<ShapeHandle>>,
        /// How long it took, once it's known and until it's asked for (`take_micros`).
        micros: Cell<Option<u64>>,
    }

    impl InBetween {
        pub fn done(handle: Option<ShapeHandle>) -> Rc<Self> {
            Rc::new(Self {
                handle: RefCell::new(handle),
                micros: Cell::new(None),
            })
        }

        /// Starts it, in a picture that's being put together (`is_active`).
        pub fn start(
            movie: SwfMovie<'_>,
            id: swf::CharacterId,
            shape: Arc<swf::Shape>,
            scale: Measure,
            renderer: &mut dyn RenderBackend,
            source: &dyn BitmapSource,
        ) -> Rc<Self> {
            let placeholder = ShapeHandle(Arc::new(Placeholder));
            let ticket = TLS.with(|tls| tls.next_ticket.replace(tls.next_ticket.get() + 1));
            let started = renderer.start_needed_shape(
                ticket,
                ruffle_render::backend::ShapeJob::Parsed(shape.clone()),
                scale.scale,
                scale.stretch,
                source,
            );
            if let Some(shape) = started {
                let micros = shape.micros;
                let this = Self::done(renderer.upload_tessellated(shape, source));
                this.micros.set(Some(micros));
                return this;
            }
            let this = Self::done(Some(placeholder.clone()));
            let job = Job {
                movie: Library::movie_addr(movie),
                id,
                shape: ruffle_render::backend::ShapeJob::Parsed(shape),
                scale,
                target: Target::InBetween(this.clone()),
                placeholder,
                wait: false,
            };
            TLS.with(|tls| {
                tls.running.borrow_mut().insert(ticket, job);
                tls.in_betweens.borrow_mut().push(ticket);
            });
            this
        }

        pub fn handle(&self) -> Option<ShapeHandle> {
            self.handle.borrow().clone()
        }

        pub fn take_micros(&self) -> Option<u64> {
            self.micros.take()
        }
    }

    // Turu: single TLS slot for `deferred_shapes` to stay within Android Bionic's 128 pthread_key_t limit.
    #[derive(Default)]
    struct DeferredShapesTls {
        /// The in-betweens started for this picture.
        in_betweens: RefCell<Vec<u64>>,
        active: Cell<bool>,
        /// Queued in this frame (until `resolve`).
        jobs: RefCell<Vec<Job>>,
        /// Started and not done yet, by ticket.
        running: RefCell<HashMap<u64, Job>>,
        next_ticket: Cell<u64>,
        /// How long a frame waits for its shapes (`None`: until they're done).
        wait: Cell<Option<Duration>>,
        /// Cached objects drawn blank, left with their last picture, or drawn with a part
        /// that was, because shapes weren't ready, by their cache texture: the texture (weak)
        /// and the tickets of the tessellations they wait for (see `take_cache_pending`).
        pending_caches: RefCell<HashMap<*const (), (Weak<dyn BitmapHandleImpl>, CacheTickets)>>,
        /// The cache textures whose contents are being walked right now, outermost first
        /// (see `enter_cache`).
        cache_stack: RefCell<Vec<BitmapHandle>>,
        /// Tessellated and not uploaded yet, oldest first: what a frame's upload budget left
        /// for the next ones (see `upload_budget`). Their jobs are still in `RUNNING`.
        ready: RefCell<Vec<(u64, ruffle_render::backend::TessellatedShape)>>,
        /// The new shapes of the draw being walked; `None` outside of one.
        draw: RefCell<Option<Vec<DrawJob>>>,
        held: RefCell<Held>,
        /// Shapes of held draws that were let go of while another draw is being walked, which
        /// may have come across what stood in for them.
        late: RefCell<Vec<(ShapeHandle, Option<ShapeHandle>)>>,
    }

    thread_local! {
        static TLS: DeferredShapesTls = DeferredShapesTls::default();
    }

    /// How long a frame may spend uploading finished tessellations before it leaves the rest
    /// to the next frame: `RUFFLE_SHAPE_BUDGET`, in milliseconds when its value is a number
    /// of 2 or more, 4 ms otherwise; `None` (no limit, as it always was) without it.
    fn upload_budget() -> Option<Duration> {
        static BUDGET: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
        *BUDGET.get_or_init(|| {
            let value = std::env::var("RUFFLE_SHAPE_BUDGET").ok()?;
            let ms = value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|ms| *ms >= 2.0)
                .unwrap_or(4.0);
            Some(Duration::from_secs_f64(ms.min(1000.0) / 1000.0))
        })
    }

    /// `RUFFLE_WAIT_CACHED_SHAPES`: frames wait for the shapes of cached objects' contents, as
    /// they did (for A/B comparisons).
    fn wait_for_cached() -> bool {
        static WAIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *WAIT.get_or_init(|| std::env::var_os("RUFFLE_WAIT_CACHED_SHAPES").is_some())
    }

    /// A picture with at least this many new shapes is one of a room just entered (a map is
    /// 300-600, a crowd more; a player walking in is about 80).
    const ENTRY_SHAPES: usize = 200;

    /// How long, from the start of its wait, a room-entry picture (`ENTRY_SHAPES`) is held
    /// for the shapes of the cached objects it draws for the first time, in a frame that
    /// does not wait for all its shapes anyway. Those are the map's pieces: drawn blank
    /// (see `resolve`) they showed as black sections for a moment on entering a room, which
    /// the frame freezing a little longer does not (the room is only just appearing).
    /// Within a room the short wait stays, where a held frame is a stutter and a part of a
    /// player appearing a picture later is not seen. Not for longer than this, so one very
    /// detailed shape cannot freeze the entry. `RUFFLE_ENTRY_HOLD_MS` sets another time
    /// (comparisons), `RUFFLE_NO_ENTRY_HOLD` none (as it was since cached objects stopped
    /// holding the frame).
    fn entry_hold() -> Option<Duration> {
        static HOLD: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
        *HOLD.get_or_init(|| {
            if std::env::var_os("RUFFLE_NO_ENTRY_HOLD").is_some() {
                return None;
            }
            let ms = std::env::var("RUFFLE_ENTRY_HOLD_MS")
                .ok()
                .and_then(|ms| ms.trim().parse::<u64>().ok())
                .unwrap_or(100);
            (ms > 0).then(|| Duration::from_millis(ms.min(2000)))
        })
    }

    /// Whether the cached object drawn into `handle` was drawn blank, kept its last picture,
    /// or was drawn with a part that was (see `resolve`), because shapes weren't ready, AND
    /// those shapes are done now: then it must be drawn again. While they're still being
    /// tessellated the answer is false, so the object isn't redrawn blank every picture (on a
    /// laptop that doubled the cached-object redraws per picture, and each redraw bumps the
    /// texture's version, which made every layer showing the object miss the layer cache
    /// too). Asked once per draw of the object; a true answer clears the entry.
    ///
    /// An object waits for every shape its cached parts wait for, so when it answers true,
    /// the parts it walks again answer true as well, in the same walk, and it samples their
    /// finished pictures (their entries precede its own).
    pub fn take_cache_pending(handle: &BitmapHandle) -> bool {
        let key = cache_key(handle);
        TLS.with(|tls| {
            let waiting = {
                let pending = tls.pending_caches.borrow();
                let running = tls.running.borrow();
                pending.get(&key).map(|(_, tickets)| {
                    tickets
                        .ids
                        .iter()
                        .any(|ticket| running.contains_key(ticket))
                })
            };
            match waiting {
                None | Some(true) => false,
                Some(false) => {
                    tls.pending_caches.borrow_mut().remove(&key);
                    true
                }
            }
        })
    }

    /// `take_cache_pending` without taking: for a self-check's dry walk (see `self_check`).
    pub fn cache_pending_done(handle: &BitmapHandle) -> bool {
        let key = cache_key(handle);
        TLS.with(|tls| {
            let pending = tls.pending_caches.borrow();
            let running = tls.running.borrow();
            pending
                .get(&key)
                .is_some_and(|(_, tickets)| !tickets.ids.iter().any(|t| running.contains_key(t)))
        })
    }

    /// Whether the cached object drawn into `handle` waits for shapes (still being made, or
    /// done and not drawn yet): it keeps its last picture meanwhile (see `self_check`).
    pub fn cache_waits(handle: &BitmapHandle) -> bool {
        let key = cache_key(handle);
        TLS.with(|tls| tls.pending_caches.borrow().contains_key(&key))
    }

    /// Adds `tickets` to what the cached object drawn into `handle` waits for.
    fn mark_cache_pending(handle: &BitmapHandle, tickets: &CacheTickets, pruned: &mut bool) {
        TLS.with(|tls| {
            let mut pending = tls.pending_caches.borrow_mut();
            // At most one full scan per resolve, including all ancestors. Dead
            // entries only own weak references, so later removals can wait.
            if !*pruned && pending.len() >= 1024 {
                pending.retain(|_, (handle, _)| handle.strong_count() > 0);
                *pruned = true;
            }
            let (_, waiting) = pending
                .entry(cache_key(handle))
                .or_insert_with(|| (Arc::downgrade(&handle.0), CacheTickets::default()));
            waiting.merge(tickets);
        });
    }

    /// The contents of the cached object drawn into `handle` are walked from now until
    /// `leave_cache`: an entry pushed meanwhile is sampled by that object's entry (and by
    /// those of the cached objects around it), so it lists them as its ancestors. Nested
    /// like the walk; only the walk tells (a `BitmapData.draw` of part of the stage has no
    /// cached objects above it on the stage that take part).
    pub fn enter_cache(handle: &BitmapHandle) {
        TLS.with(|tls| tls.cache_stack.borrow_mut().push(handle.clone()));
    }

    /// Ends the walk `enter_cache` started, returning the ancestors of the entry about to be
    /// pushed: the cached objects still being walked, innermost first.
    pub fn leave_cache() -> Vec<BitmapHandle> {
        TLS.with(|tls| {
            let mut stack = tls.cache_stack.borrow_mut();
            stack.pop();
            stack.iter().rev().cloned().collect()
        })
    }

    /// Lets go of every tessellation still queued or running, and of what waits for one: at
    /// shutdown, so that no graphics object of theirs outlives the renderer (this thread's
    /// storage is freed last of all, when the graphics driver is already gone). Returns how
    /// many were still running.
    pub fn shutdown() -> usize {
        let (jobs, running) = TLS.with(|tls| {
            tls.active.set(false);
            let jobs = std::mem::take(&mut *tls.jobs.borrow_mut());
            let running = std::mem::take(&mut *tls.running.borrow_mut());
            tls.in_betweens.borrow_mut().clear();
            tls.pending_caches.borrow_mut().clear();
            tls.cache_stack.borrow_mut().clear();
            tls.ready.borrow_mut().clear();
            (jobs, running)
        });
        for job in jobs {
            job.finish(None, 0);
        }
        let count = running.len();
        for job in running.into_values() {
            job.finish(None, 0);
        }
        count
    }

    fn cache_key(handle: &BitmapHandle) -> *const () {
        Arc::as_ptr(&handle.0) as *const ()
    }

    /// A tessellation this slow is logged, with where it's from.
    const SLOW_MICROS: u64 = 20_000;

    fn enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("RUFFLE_SERIAL_SHAPES").is_none())
    }

    /// How long a frame waits for its new shapes before it's drawn without those still being
    /// tessellated (`None`, the default: until they're all done).
    pub fn set_wait(wait: Option<Duration>) {
        TLS.with(|tls| tls.wait.set(wait));
    }

    /// How long a frame waits for its shapes, `wait` being the usual time. Turu: one that is
    /// `all_new` (what the last one showed was let go of while nothing was drawn, see
    /// `Player::free_while_hidden`) is held as long as one of a room just entered, however few
    /// its shapes are: a cached object has no last picture to keep meanwhile, and all of this was
    /// on screen before.
    fn frame_wait(wait: Option<Duration>, all_new: bool) -> Option<Duration> {
        match (wait, entry_hold()) {
            (Some(wait), Some(hold)) if all_new => Some(wait.max(hold)),
            _ => wait,
        }
    }

    #[test]
    fn only_a_frame_that_is_all_new_is_held() {
        let ms = |ms| Some(Duration::from_millis(ms));
        assert_eq!(frame_wait(ms(12), false), ms(12));
        assert_eq!(frame_wait(ms(12), true), ms(100));
        // (Longer than the hold, or for as long as it takes.)
        assert_eq!(frame_wait(ms(500), true), ms(500));
        assert_eq!(frame_wait(None, true), None);
    }

    /// Whether tessellations are queued or still running (to be swapped in later), of those
    /// a recorded walk can hold (see `replay`). Not a tween's frames (`wait` false): tweens
    /// are drawn again in every picture, never from a recording, and a very detailed one has
    /// a frame on its way for all of its first loop.
    pub fn has_jobs() -> bool {
        TLS.with(|tls| {
            tls.jobs.borrow().iter().any(|job| job.wait)
                || tls.running.borrow().values().any(|job| job.wait)
        })
    }

    pub fn is_active() -> bool {
        TLS.with(|tls| tls.active.get())
    }

    /// Whether `handle` stands in for a tessellation not done yet.
    pub fn is_placeholder(handle: &ShapeHandle) -> bool {
        let any: &dyn std::any::Any = &*handle.0;
        any.is::<Placeholder>()
    }

    /// Whether a shape still being tessellated may be drawn as something else for now (a
    /// tween as it was last drawn): in a frame that doesn't wait for all its shapes, and not
    /// inside a cached object, which is drawn once and kept (it's drawn again when its shapes
    /// are done, which takes their placeholders to be in its commands).
    pub fn may_stand_in() -> bool {
        TLS.with(|tls| {
            tls.active.get() && tls.wait.get().is_some() && tls.cache_stack.borrow().is_empty()
        })
    }

    /// Queues a tessellation; returns its placeholder handle. `wait`: whether the frame waits
    /// for it (see `Job`).
    pub fn queue(
        movie: SwfMovie<'_>,
        id: swf::CharacterId,
        shape: ruffle_render::backend::ShapeJob,
        scale: Measure,
        cache: Rc<RefCell<TessellationCache>>,
        wait: bool,
    ) -> ShapeHandle {
        let placeholder = ShapeHandle(Arc::new(Placeholder));
        TLS.with(|tls| {
            tls.jobs.borrow_mut().push(Job {
                movie: Library::movie_addr(movie),
                id,
                shape,
                scale,
                target: Target::Cache(cache),
                placeholder: placeholder.clone(),
                wait,
            })
        });
        placeholder
    }

    /// A large entry may have to wait much longer than its optional deadline
    /// for a mask. Start an upload pass when the ordinary wait expires.
    /// The caller still performs the mandatory collect before patching anything.
    fn entry_head_wait(
        new_count: usize,
        required: usize,
        wait: Option<Duration>,
        budget: Option<Duration>,
    ) -> Option<Duration> {
        if new_count < ENTRY_SHAPES || required == 0 || budget.is_some() {
            return None;
        }
        let wait = wait?;
        (!wait.is_zero()).then_some(wait)
    }

    #[test]
    fn head_upload_preserves_the_original_room_wait() {
        let wait = Some(Duration::from_millis(12));
        let head = |count, required, wait, budget| entry_head_wait(count, required, wait, budget);
        assert_eq!(head(ENTRY_SHAPES, 1, wait, None), wait);
        let short = Some(Duration::from_millis(6));
        assert_eq!(head(ENTRY_SHAPES, 1, short, None), short);
        assert_eq!(head(ENTRY_SHAPES, 1, None, None), None);
        assert_eq!(head(ENTRY_SHAPES, 1, Some(Duration::ZERO), None), None);
        assert_eq!(head(ENTRY_SHAPES, 1, wait, wait), None);
        assert_eq!(head(ENTRY_SHAPES, 0, wait, None), None);
        assert_eq!(head(ENTRY_SHAPES - 1, 1, wait, None), None);
    }

    fn entry_overlap_enabled() -> bool {
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*DISABLED.get_or_init(|| std::env::var_os("RUFFLE_NO_ENTRY_OVERLAP").is_some())
    }

    /// Keep the original deadline and the order in which finished shapes are
    /// uploaded. With a time budget all uploads must still share one clock.
    fn overlap_entry_uploads(ready: usize, running: usize, budget: Option<Duration>) -> bool {
        ready > 0 && ready < running && budget.is_none() && entry_overlap_enabled()
    }

    /// Collect the tail of a room batch. The first group is already tessellated.
    /// Nothing is drawn or patched until the caller uploads the returned tail.
    fn finish_entry<R: ?Sized, T>(
        renderer: &mut R,
        ready: &mut Vec<T>,
        overlap: bool,
        upload: impl FnOnce(&mut R, Vec<T>),
        collect: impl FnOnce(&mut R) -> Vec<T>,
    ) {
        if overlap {
            upload(renderer, std::mem::take(ready));
            *ready = collect(renderer);
        } else {
            ready.extend(collect(renderer));
        }
    }

    #[test]
    fn entry_uploads_keep_order_and_collect_once() {
        for overlap in [false, true] {
            for tail in [vec![], vec![3, 4]] {
                let mut pending = vec![0, 1, 2];
                let mut uploaded = Vec::<u64>::new();
                let mut polls = 0;
                finish_entry(
                    &mut uploaded,
                    &mut pending,
                    overlap,
                    |out, batch| out.extend(batch),
                    |out| {
                        polls += 1;
                        assert_eq!(out.len(), if overlap { 3 } else { 0 });
                        tail.clone()
                    },
                );
                uploaded.extend(pending);
                assert_eq!(polls, 1);
                assert_eq!(uploaded, [vec![0, 1, 2], tail].concat());
            }
        }
        assert!(!overlap_entry_uploads(0, 5, None));
        assert!(!overlap_entry_uploads(5, 5, None));
        assert!(!overlap_entry_uploads(3, 5, Some(Duration::ZERO)));
    }

    /// Defers tessellations while it's alive (until `resolve`).
    pub struct Scope(());

    impl Scope {
        pub fn begin() -> Self {
            TLS.with(|tls| {
                tls.active.set(enabled());
                // Left over from a walk that panicked, if anything.
                tls.cache_stack.borrow_mut().clear();
            });
            Self(())
        }

        /// Starts everything queued, waits for it as long as allowed (see the module), and
        /// puts what's done (from this frame or earlier ones) into `commands`, `cache_draws`
        /// and the shapes' caches; the draws of shapes still being tessellated are left out.
        /// `all_new`: see `frame_wait`.
        pub fn resolve(
            self,
            library: &Library<'_>,
            renderer: &mut dyn RenderBackend,
            commands: &mut CommandList,
            cache_draws: &mut Vec<BitmapCacheEntry>,
            all_new: bool,
        ) {
            let (jobs, any_running) = TLS.with(|tls| {
                tls.active.set(false);
                let jobs = std::mem::take(&mut *tls.jobs.borrow_mut());
                let any_running = !tls.running.borrow().is_empty();
                (jobs, any_running)
            });
            if jobs.is_empty() && !any_running {
                return;
            }
            let source_of = |movie: usize| {
                library
                    .library_at(movie)
                    .map(|library| MovieLibrarySource { library })
            };
            let url_of = |movie: usize| {
                library
                    .library_at(movie)
                    .map(|library| library.movie().url().to_owned())
                    .unwrap_or_default()
            };
            let mut results = Resolutions::default();
            let new_count = jobs.len();
            let batch_start = (new_count >= ENTRY_SHAPES).then(Instant::now);
            let mut tickets = Vec::with_capacity(new_count);
            let sources: Vec<_> = jobs.iter().map(|job| source_of(job.movie)).collect();
            let mut work = Vec::with_capacity(new_count);
            let usual_wait = TLS.with(|tls| tls.wait.get());
            let wait = frame_wait(usual_wait, all_new);
            TLS.with(|tls| tls.running.borrow_mut().reserve(new_count));
            for (job, source) in jobs.into_iter().zip(&sources) {
                let Some(source) = source else {
                    // Its movie's library is gone: nothing to tessellate it with.
                    job.finish(None, 0);
                    results.insert(key(&job.placeholder), Resolution::Finished(None));
                    continue;
                };
                let ticket = TLS.with(|tls| tls.next_ticket.replace(tls.next_ticket.get() + 1));
                if job.wait || wait.is_none() {
                    tickets.push(ticket);
                }
                work.push((
                    ticket,
                    job.shape.clone(),
                    job.scale.scale,
                    job.scale.stretch,
                    source as &dyn BitmapSource,
                ));
                TLS.with(|tls| tls.running.borrow_mut().insert(ticket, job));
            }

            // Workers need only their input and bitmap sizes. They can start while we
            // walk the command lists for masks and cache dependencies. RUNNING includes
            // every ticket until its result is consumed here, even on a synchronous backend.
            let first_ticket = work.first().map(|job| job.0);
            let started = renderer.start_shapes(work);
            drop(sources);
            let dispatched = batch_start.map(|_| Instant::now());

            // The tickets the frame can't do without (see the module), this frame's or not.
            TLS.with(|tls| {
                let running = tls.running.borrow();
                results.reserve(running.len());
                results.extend(
                    running
                        .iter()
                        .map(|(&ticket, job)| (key(&job.placeholder), Resolution::Pending(ticket))),
                );
            });
            let mut needed = HashSet::new();
            needs(commands, &results, false, &mut needed);
            for entry in cache_draws.iter() {
                needs(&entry.commands, &results, wait_for_cached(), &mut needed);
            }
            let mut needed: Vec<u64> = needed.into_iter().collect();
            let masks = needed.len();
            needed.extend(TLS.with(|tls| std::mem::take(&mut *tls.in_betweens.borrow_mut())));

            // Preserve the full wait allowance and the older uploads' priority.
            let waiting_since = Instant::now();
            let deadline = wait.map(|wait| waiting_since + wait);
            // Only a frame that does not wait for all its shapes may put uploads off.
            let budget = upload_budget().filter(|_| wait.is_some());
            let mut put_off = 0usize;
            let mut early_upload = Duration::ZERO;
            let mut upload = |renderer: &mut dyn RenderBackend,
                              done: Vec<(u64, ruffle_render::backend::TessellatedShape)>,
                              results: &mut Resolutions,
                              uploading_since: Instant| {
                for (ticket, tessellated) in done {
                    if let Some(budget) = budget
                        && uploading_since.elapsed() >= budget
                        && !needed.contains(&ticket)
                    {
                        TLS.with(|tls| tls.ready.borrow_mut().push((ticket, tessellated)));
                        put_off += 1;
                        continue;
                    }
                    let Some(job) = TLS.with(|tls| tls.running.borrow_mut().remove(&ticket)) else {
                        continue;
                    };
                    let (micros, vertices) = (tessellated.micros, tessellated.vertices);
                    let handle = source_of(job.movie)
                        .and_then(|source| renderer.upload_tessellated(tessellated, &source));
                    // AQW build: a single shape that took long to tessellate, with where it's from
                    // and what it was drawn at.
                    // (Not a tween's frames: every one of a very detailed tween's is slow, and
                    // the tween says so itself, once.)
                    if micros >= SLOW_MICROS && job.wait {
                        let (records, bounds) = job.shape.record_count_and_bounds();
                        tracing::info!(
                            target: "ruffle_aqw_perf",
                            "slow shape: {} ms for shape {} of {} ({} records, {:.0}x{:.0} px, drawn at scale {:.2}) -> {} vertices",
                            micros / 1000,
                            job.id,
                            url_of(job.movie),
                            records,
                            bounds.width().to_pixels(),
                            bounds.height().to_pixels(),
                            job.scale.scale,
                            vertices
                        );
                    }
                    // AQW build: which movie a shape drawn with some hard edges is from.
                    if ruffle_render::tessellator::take_tangled(job.id) {
                        tracing::info!(
                            target: "ruffle_aqw_perf",
                            "Flash-style edges: shape {} of {} has a fill whose outline crosses itself; drawn with hard edges",
                            job.id,
                            url_of(job.movie)
                        );
                    }
                    job.finish(handle.clone(), micros);
                    results.insert(key(&job.placeholder), Resolution::Finished(handle));
                }
            };

            let mut head_count = 0;
            if let Some(slice) = entry_head_wait(new_count, masks, usual_wait, budget)
                && started.is_empty()
                && !tickets.is_empty()
                && TLS.with(|tls| tls.ready.borrow().is_empty())
                && entry_hold().is_some()
                && !wait_for_cached()
                && entry_overlap_enabled()
            {
                // This first drain cannot block on a required mask. The original
                // collect below still waits for every required ticket, including
                // old ones. Both renderer paths remove completed tickets on drain.
                let head = renderer.collect_shapes(Some(waiting_since + slice), &tickets, &[]);
                head_count = head.len();
                if !head.is_empty() {
                    let begin = Instant::now();
                    upload(renderer, head, &mut results, begin);
                    early_upload = begin.elapsed();
                }
            }
            let collected = renderer.collect_shapes(deadline, &tickets, &needed);
            let mut done = TLS.with(|tls| std::mem::take(&mut *tls.ready.borrow_mut()));
            if done.is_empty() && started.is_empty() {
                // Normal background path. Reuse the collector's allocation directly.
                done = collected;
            } else {
                done.extend(started);
                done.extend(collected);
            }
            let mut finished = head_count + done.len();

            // A room-entry picture is held for its new cached objects' shapes (`entry_hold`).
            if let Some(hold) = entry_hold()
                && deadline.is_some()
                && new_count >= ENTRY_SHAPES
                && !wait_for_cached()
            {
                let mut held = HashSet::new();
                for entry in cache_draws.iter().filter(|entry| entry.fresh) {
                    needs(&entry.commands, &results, true, &mut held);
                }
                // (Those done by now are no longer running, and are not waited for. Nor is a
                // job the frame never waits for, a very detailed tween's frame: it is known
                // to take longer than the hold.)
                let held: Vec<u64> = TLS.with(|tls| {
                    let running = tls.running.borrow();
                    held.into_iter()
                        .filter(|ticket| running.get(ticket).is_some_and(|job| job.wait))
                        .collect()
                });
                if !held.is_empty() {
                    let overlap = overlap_entry_uploads(
                        done.len(),
                        TLS.with(|tls| tls.running.borrow().len()),
                        budget,
                    ) && {
                        // A pending tween elsewhere must not trigger overlap.
                        let mut pending: fnv::FnvHashSet<_> = held.iter().copied().collect();
                        for (ticket, _) in &done {
                            pending.remove(ticket);
                        }
                        !pending.is_empty()
                    };
                    let until = waiting_since + hold;
                    let before = finished;
                    let mut held_ms = 0.0;
                    finish_entry(
                        renderer,
                        &mut done,
                        overlap,
                        |renderer, batch| {
                            let begin = Instant::now();
                            upload(renderer, batch, &mut results, begin);
                            early_upload += begin.elapsed();
                        },
                        |renderer| {
                            let held_since = Instant::now();
                            let extra = renderer.collect_shapes(Some(until), &held, &[]);
                            held_ms = held_since.elapsed().as_secs_f32() * 1000.0;
                            finished += extra.len();
                            extra
                        },
                    );
                    if held_ms >= 1.0 {
                        tracing::info!(
                            target: "ruffle_aqw_perf",
                            "room entry: held {held_ms:.1} ms more for the shapes of new cached objects ({} of {new_count} new shapes came in meanwhile)",
                            finished - before
                        );
                    }
                }
            }

            let uploading_since = Instant::now();
            upload(renderer, done, &mut results, uploading_since);
            let uploaded = batch_start.map(|_| Instant::now());
            // Still being tessellated: left out of this frame.
            let (outstanding, waiting) = TLS.with(|tls| {
                let jobs = tls.running.borrow();
                let waiting = if jobs.is_empty() {
                    0
                } else {
                    tickets
                        .iter()
                        .filter(|&ticket| jobs.contains_key(ticket))
                        .count()
                };
                (jobs.len(), waiting)
            });
            if waiting > 0 || put_off > 0 {
                tracing::info!(
                    target: "ruffle_aqw_perf",
                    "{waiting} of {new_count} new shapes not ready in time; drawn when done{}",
                    if put_off > 0 {
                        format!(" ({put_off} shapes are tessellated and wait for their upload: this frame's upload budget is used up)")
                    } else {
                        String::new()
                    }
                );
            }
            // A shorter collection timer alone can just mean that the worker pool
            // overlapped more of the main thread's setup. Include the full resolve.
            let report_batch = || {
                if let (Some(begin), Some(sent), Some(end), Some(first)) =
                    (batch_start, dispatched, uploaded, first_ticket)
                {
                    let now = Instant::now();
                    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                    tracing::info!(
                        target: "ruffle_aqw_perf",
                        "shape batch {first}: {new_count} new, {} required, {} processed, {} outstanding | resolve {:.2}ms, setup {:.2}, dependencies {:.2}, collect {:.2}, uploads {:.2}, patch {:.2}, early shapes {head_count}",
                        masks,
                        finished - put_off,
                        outstanding,
                        ms(now - begin),
                        ms(sent - begin),
                        ms(waiting_since - sent),
                        ms((uploading_since - waiting_since).saturating_sub(early_upload)),
                        ms((end - uploading_since) + early_upload),
                        ms(now - end),
                    );
                }
            };
            patch(commands, &results);
            // No outstanding shapes means no cache dependencies to discover. With
            // mandatory cache waits, the old path also always patched every entry.
            if outstanding == 0 || wait_for_cached() {
                for entry in cache_draws {
                    patch(&mut entry.commands, &results);
                }
                report_batch();
                return;
            }
            let (mut blank, mut kept, mut partial) = (0usize, 0usize, 0usize);
            // The cache textures whose entries wait for a shape in this resolve: the entries
            // that sample them come later in the list (children before their parent).
            let mut waiting_below: HashSet<*const ()> = HashSet::new();
            let mut pruned = false;
            cache_draws.retain_mut(|entry| {
                // A cached object is drawn once and kept, so it can't be drawn without a shape:
                // if one of its shapes is still being tessellated, it's drawn again once they're
                // done (see `take_cache_pending`), and so is every cached object it's drawn
                // into (its ancestors), which would otherwise keep the incomplete picture of it
                // for good (a cached map clip stayed without the floor's rocks on a laptop).
                // Until then the object, and an ancestor, keeps its last picture, or, in a new
                // texture (which holds nothing, or a pooled texture's old picture), is drawn
                // this time: the object blank (the texture cleared, the filters skipped), an
                // ancestor with the object as it is.
                let mut waits_for = CacheTickets::default();
                collect_running(&entry.commands, &results, &mut waits_for);
                let own = !waits_for.ids.is_empty();
                let below = waiting_below.contains(&cache_key(&entry.handle));
                if !own && !below {
                    patch(&mut entry.commands, &results);
                    return true;
                }
                if own {
                    mark_cache_pending(&entry.handle, &waits_for, &mut pruned);
                    for ancestor in &entry.ancestors {
                        mark_cache_pending(ancestor, &waits_for, &mut pruned);
                        waiting_below.insert(cache_key(ancestor));
                    }
                }
                if !entry.fresh {
                    kept += 1;
                    return false;
                }
                if own {
                    entry.commands = CommandList::new();
                    entry.filters.clear();
                    blank += 1;
                    return true;
                }
                patch(&mut entry.commands, &results);
                partial += 1;
                true
            });
            if blank + kept + partial > 0 {
                tracing::info!(
                    target: "ruffle_aqw_perf",
                    "{blank} cached objects drawn blank, {kept} kept their last picture, {partial} drawn with a blank part: their shapes aren't ready; redrawn when done"
                );
            }
            report_batch();
        }
    }

    /// Translate live placeholders directly to the tickets their cached draw needs.
    fn collect_running(list: &CommandList, results: &Resolutions, found: &mut CacheTickets) {
        for command in &list.commands {
            match command {
                Command::RenderShape { shape, .. } => {
                    if let Some(&Resolution::Pending(ticket)) = results.get(&key(shape)) {
                        found.insert(ticket);
                    }
                }
                Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                } => {
                    collect_running(maskee_commands, results, found);
                    collect_running(mask_commands, results, found);
                }
                Command::Blend(commands, _) => {
                    collect_running(commands, results, found);
                }
                _ => {}
            }
        }
    }

    /// Adds the tickets of the running tessellations drawn in `list` that the frame can't do
    /// without: in a mask, in an Erase or Alpha blend layer, or anywhere in a cached object's
    /// content (`cached`).
    fn needs(
        list: &CommandList,
        results: &Resolutions,
        needed_here: bool,
        needed: &mut HashSet<u64>,
    ) {
        // Between PushMask and ActivateMask (and DeactivateMask and PopMask) the shapes drawn
        // are the mask.
        let mut in_mask = false;
        for command in &list.commands {
            // Nested command lists start with a fresh mask state, but their output
            // still contributes to the stencil while we draw or clear a mask.
            let required = needed_here || in_mask;
            match command {
                Command::PushMask | Command::DeactivateMask => in_mask = true,
                Command::ActivateMask | Command::PopMask => in_mask = false,
                Command::RenderShape { shape, .. } if required => {
                    if let Some(&Resolution::Pending(ticket)) = results.get(&key(shape)) {
                        needed.insert(ticket);
                    }
                }
                Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                } => {
                    needs(maskee_commands, results, required, needed);
                    needs(mask_commands, results, true, needed);
                }
                Command::Blend(commands, mode) => {
                    let cuts = matches!(
                        mode,
                        RenderBlendMode::Builtin(BlendMode::Erase | BlendMode::Alpha)
                    );
                    needs(commands, results, required || cuts, needed);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn cache_ticket_merges_keep_unique_first_seen_order() {
        let mut child = CacheTickets::default();
        let mut parent = CacheTickets::default();
        for ticket in (0..64).rev().chain(0..64) {
            child.insert(ticket);
        }
        parent.merge(&child);
        parent.merge(&child);
        let mut sibling = CacheTickets::default();
        for ticket in [0, 33, 64, 64, 65] {
            sibling.insert(ticket);
        }
        parent.merge(&sibling);
        let expected: Vec<u64> = (0..64).rev().chain([64, 65]).collect();
        assert_eq!(&parent.ids[..], expected.as_slice());
    }

    #[test]
    fn nested_draws_inherit_the_stencil_mask_wait() {
        let shapes: Vec<_> = (0..9).map(|_| ShapeHandle(Arc::new(Placeholder))).collect();
        let tickets: Resolutions = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| (key(s), Resolution::Pending(i as u64)))
            .collect();
        let one = |i: usize| {
            let mut part = CommandList::new();
            part.commands.push(Command::RenderShape {
                shape: shapes[i].clone(),
                transform: Default::default(),
            });
            part
        };
        let blend = |i| Command::Blend(one(i), RenderBlendMode::Builtin(BlendMode::Layer));
        let alpha = |i: usize| Command::RenderAlphaMask {
            maskee_commands: one(i),
            mask_commands: one(i + 1),
        };
        let mut commands = CommandList::new();
        commands.commands.extend([
            Command::PushMask,
            blend(0),
            alpha(1),
            Command::ActivateMask,
            blend(3),
            alpha(4),
            Command::DeactivateMask,
            blend(6),
            alpha(7),
            Command::PopMask,
        ]);
        let mut required = HashSet::new();
        needs(&commands, &tickets, false, &mut required);
        // Between activation and deactivation only the alpha mask itself is mandatory.
        assert_eq!(required, HashSet::from([0, 1, 2, 5, 6, 7, 8]));
    }

    #[test]
    fn required_shapes_include_masks_and_cutouts_but_not_regular_draws() {
        let shapes: Vec<_> = (0..6).map(|_| ShapeHandle(Arc::new(Placeholder))).collect();
        let mut tickets: Resolutions = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| (key(s), Resolution::Pending(i as u64)))
            .collect();
        let draw = |i: usize| Command::RenderShape {
            shape: shapes[i].clone(),
            transform: Default::default(),
        };
        let one = |i| {
            let mut part = CommandList::new();
            part.commands.push(draw(i));
            part
        };
        let mut commands = CommandList::new();
        commands.commands.extend([
            Command::PushMask,
            draw(0),
            Command::ActivateMask,
            draw(1),
            Command::DeactivateMask,
            draw(0),
            Command::PopMask,
            Command::RenderAlphaMask {
                maskee_commands: one(2),
                mask_commands: one(3),
            },
            Command::Blend(one(4), RenderBlendMode::Builtin(BlendMode::Erase)),
            Command::Blend(one(5), RenderBlendMode::Builtin(BlendMode::Alpha)),
        ]);
        let mut required = HashSet::new();
        needs(&commands, &tickets, false, &mut required);
        assert_eq!(required, HashSet::from([0, 3, 4, 5]));
        needs(&commands, &tickets, true, &mut required);
        assert_eq!(required, HashSet::from([0, 1, 2, 3, 4, 5]));

        // One mask is drawn twice, and the alpha mask's content is already ready.
        #[derive(Debug)]
        struct Drawn;
        impl ShapeHandleImpl for Drawn {}
        let ready = ShapeHandle(Arc::new(Drawn));
        tickets.insert(key(&shapes[2]), Resolution::Finished(Some(ready.clone())));
        let mut waiting = CacheTickets::default();
        collect_running(&commands, &tickets, &mut waiting);
        assert_eq!(&waiting.ids[..], &[0, 1, 3, 4, 5]);

        // A missing source is complete, but leaves no draw. Ordinary shapes
        // stay in order and a pending nested mask must never reach the renderer.
        tickets.insert(key(&shapes[4]), Resolution::Finished(None));
        let ordinary = ShapeHandle(Arc::new(Drawn));
        commands.commands.push(Command::RenderShape {
            shape: ordinary.clone(),
            transform: Default::default(),
        });
        let mut pending = CacheTickets::default();
        collect_running(&commands, &tickets, &mut pending);
        assert_eq!(&pending.ids[..], &[0, 1, 3, 5]);
        patch(&mut commands, &tickets);
        let [
            Command::PushMask,
            Command::ActivateMask,
            Command::DeactivateMask,
            Command::PopMask,
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            },
            Command::Blend(erase, _),
            Command::Blend(alpha, _),
            Command::RenderShape { shape, .. },
        ] = commands.commands.as_slice()
        else {
            panic!("unexpected command order after patching");
        };
        assert!(Arc::ptr_eq(&shape.0, &ordinary.0));
        assert!(mask_commands.commands.is_empty());
        assert!(erase.commands.is_empty() && alpha.commands.is_empty());
        let [Command::RenderShape { shape, .. }] = maskee_commands.commands.as_slice() else {
            panic!("expected the completed shape");
        };
        assert!(Arc::ptr_eq(&shape.0, &ready.0));
    }

    impl Drop for Scope {
        fn drop(&mut self) {
            // Only matters if `resolve` didn't run (a panic while rendering): no placeholder
            // may stay in a cache, where a later frame would find it.
            let jobs = TLS.with(|tls| {
                tls.active.set(false);
                tls.cache_stack.borrow_mut().clear();
                std::mem::take(&mut *tls.jobs.borrow_mut())
            });
            for job in jobs {
                job.finish(None, 0);
            }
        }
    }

    fn key(handle: &ShapeHandle) -> *const () {
        Arc::as_ptr(&handle.0) as *const ()
    }

    /// Stands in for a tessellation of a draw into a bitmap that is being walked, or held (see
    /// `DrawScope`). It never outlives the draw, so unlike a `Placeholder` it can be drawn with
    /// wherever it is found: only in another such draw, which is held behind it.
    #[derive(Debug)]
    struct DrawPlaceholder;

    impl ShapeHandleImpl for DrawPlaceholder {}

    /// A shape (or a glyph: no movie, no bitmaps) of the draw being walked.
    struct DrawJob {
        movie: Option<usize>,
        shape: ruffle_render::backend::ShapeJob,
        scale: Measure,
        cache: Rc<RefCell<TessellationCache>>,
        placeholder: ShapeHandle,
    }

    /// `RUFFLE_SERIAL_DRAWS`: a draw into a bitmap tessellates its shapes one at a time while
    /// it's walked, as it always did (for comparisons).
    fn draws_on_pool() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| enabled() && std::env::var_os("RUFFLE_SERIAL_DRAWS").is_none())
    }

    /// A draw into a bitmap whose shapes took this long is logged.
    const SLOW_DRAW: Duration = Duration::from_millis(5);

    /// In a draw into a bitmap (see `DrawScope`): queues a tessellation for `cache` and
    /// returns what stands in for it. `None` anywhere else: it's made at once.
    pub fn queue_for_draw(
        movie: Option<SwfMovie<'_>>,
        shape: impl FnOnce() -> ruffle_render::backend::ShapeJob,
        scale: Measure,
        cache: &Rc<RefCell<TessellationCache>>,
    ) -> Option<ShapeHandle> {
        TLS.with(|tls| {
            let mut jobs = tls.draw.borrow_mut();
            let jobs = jobs.as_mut()?;
            let placeholder = ShapeHandle(Arc::new(DrawPlaceholder));
            jobs.push(DrawJob {
                movie: movie.map(Library::movie_addr),
                shape: shape(),
                scale,
                cache: cache.clone(),
                placeholder: placeholder.clone(),
            });
            Some(placeholder)
        })
    }

    /// The bitmaps a shape is filled with, looked up when its draw is held: it's uploaded where
    /// there is no library to ask.
    struct KeptBitmaps(Vec<(u16, Option<BitmapSize>, Option<BitmapHandle>)>);

    impl KeptBitmaps {
        fn of(
            shape: &ruffle_render::backend::ShapeJob,
            source: &dyn BitmapSource,
            renderer: &mut dyn RenderBackend,
        ) -> Self {
            use ruffle_render::backend::{ShapeJob, shape_bitmap_ids};
            let parsed;
            let ids = match shape {
                ShapeJob::Parsed(shape) => {
                    parsed = shape_bitmap_ids(shape);
                    &parsed[..]
                }
                ShapeJob::Lazy(lazy) => lazy.bitmap_ids(),
            };
            let kept = ids.iter().map(|&id| {
                (
                    id,
                    source.bitmap_size(id),
                    source.bitmap_handle(id, renderer),
                )
            });
            Self(kept.collect())
        }
    }

    impl BitmapSource for KeptBitmaps {
        fn bitmap_size(&self, id: u16) -> Option<BitmapSize> {
            self.0.iter().find(|kept| kept.0 == id)?.1
        }

        fn bitmap_handle(&self, id: u16, _: &mut dyn RenderBackend) -> Option<BitmapHandle> {
            self.0.iter().find(|kept| kept.0 == id)?.2.clone()
        }
    }

    /// Commands drawn into a texture.
    pub struct Picture {
        pub handle: BitmapHandle,
        pub commands: CommandList,
        pub bounds: PixelRegion,
    }

    impl Picture {
        fn draw(
            self,
            quality: StageQuality,
            renderer: &mut dyn RenderBackend,
        ) -> Option<Box<dyn SyncHandle>> {
            renderer.render_offscreen(self.handle, self.commands, quality, self.bounds)
        }
    }

    /// A draw into a bitmap that has been walked: all that is left of it for the renderer.
    pub struct BitmapDraw {
        /// The filtered objects in it (see `snapshot_filters`): each one's own picture, then
        /// its filters, in the walk's order.
        pub filtered: Vec<crate::display_object::snapshot_filters::Entry>,
        pub picture: Picture,
        /// The same for the bitmap's sharp copy (see `bitmap_data::Sharp`).
        pub sharp: Option<Picture>,
        pub quality: StageQuality,
    }

    impl BitmapDraw {
        fn patch(&mut self, results: &Resolutions) {
            patch(&mut self.picture.commands, results);
            if let Some(sharp) = &mut self.sharp {
                patch(&mut sharp.commands, results);
            }
            for entry in &mut self.filtered {
                patch(&mut entry.commands, results);
            }
        }

        fn draw(self, renderer: &mut dyn RenderBackend) -> Option<Box<dyn SyncHandle>> {
            for entry in self.filtered {
                let (handle, width, height) = (entry.handle, entry.width, entry.height);
                let whole = PixelRegion::for_whole_size(width, height);
                renderer.render_offscreen(handle.clone(), entry.commands, self.quality, whole);
                for filter in entry.filters {
                    let (source, target) = (handle.clone(), handle.clone());
                    renderer.apply_filter(source, (0, 0), (width, height), target, (0, 0), filter);
                }
            }
            let drawn = self.picture.draw(self.quality, renderer);
            if let Some(sharp) = self.sharp.filter(|_| drawn.is_some()) {
                // Nothing reads the copy back: what would fetch its pixels is let go at once.
                sharp.draw(self.quality, renderer);
            }
            drawn
        }
    }

    /// What a held draw's `render_offscreen` gave, once it's made.
    type Drawn = Rc<RefCell<Option<Box<dyn SyncHandle>>>>;

    /// What reads the pixels of a bitmap whose draw is held (see `drawn`).
    #[derive(Debug)]
    struct HeldSync(Drawn);

    impl SyncHandle for HeldSync {}

    /// The handle a bitmap's pixels are read with: if the draw it's for is held, it's made now.
    pub fn drawn(
        handle: Box<dyn SyncHandle>,
        renderer: &mut dyn RenderBackend,
    ) -> Box<dyn SyncHandle> {
        let any: &dyn std::any::Any = &*handle;
        let Some(HeldSync(drawn)) = any.downcast_ref::<HeldSync>() else {
            return handle;
        };
        ruffle_render::held::let_go(renderer);
        let drawn = drawn.take();
        drawn.expect("a held draw is made by a backend that can")
    }

    /// A shape of a held draw.
    struct HeldShape {
        ticket: u64,
        job: DrawJob,
        bitmaps: KeptBitmaps,
        made: Option<ruffle_render::backend::TessellatedShape>,
    }

    /// The draws that wait for their shapes, in the order the scripts made them.
    #[derive(Default)]
    struct Held {
        /// By ticket.
        shapes: Vec<HeldShape>,
        draws: Vec<(BitmapDraw, Drawn)>,
        since: Option<Instant>,
    }

    /// So many draws are held at the most: each keeps its commands and textures.
    const MOST_HELD: usize = 64;

    /// `RUFFLE_NO_HELD_DRAWS`: a draw into a bitmap waits for its shapes at once (for
    /// comparisons).
    fn holding() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("RUFFLE_NO_HELD_DRAWS").is_none())
    }

    /// Makes the held draws, in order, with their shapes, which are waited for.
    fn let_go(renderer: &mut dyn RenderBackend) {
        let Held {
            mut shapes,
            draws,
            since,
        } = TLS.with(|tls| std::mem::take(&mut *tls.held.borrow_mut()));
        let started = Instant::now();
        let tickets: Vec<u64> = shapes
            .iter()
            .filter(|shape| shape.made.is_none())
            .map(|shape| shape.ticket)
            .collect();
        if !tickets.is_empty() {
            for (ticket, made) in renderer.collect_shapes(None, &[], &tickets) {
                match shapes.binary_search_by_key(&ticket, |shape| shape.ticket) {
                    Ok(index) => shapes[index].made = Some(made),
                    // One of a frame's, finished in the meantime: the next frame takes it.
                    Err(_) => TLS.with(|tls| tls.ready.borrow_mut().push((ticket, made))),
                }
            }
        }
        let waited = started.elapsed();
        let (count, mut work) = (shapes.len(), 0);
        let mut results = Resolutions::default();
        let walking = TLS.with(|tls| tls.draw.borrow().is_some());
        for HeldShape {
            job, bitmaps, made, ..
        } in &mut shapes
        {
            let handle = made.take().and_then(|made| {
                work += made.micros;
                renderer.upload_tessellated(made, bitmaps)
            });
            job.cache
                .borrow_mut()
                .replace(&job.placeholder, handle.clone());
            if walking {
                TLS.with(|tls| {
                    tls.late
                        .borrow_mut()
                        .push((job.placeholder.clone(), handle.clone()))
                });
            }
            results.insert(key(&job.placeholder), Resolution::Finished(handle));
        }
        let uploaded = started.elapsed();
        let pictures = draws.len();
        for (mut draw, drawn) in draws {
            draw.patch(&results);
            let sync = draw.draw(renderer);
            *drawn.borrow_mut() = sync;
        }
        let took = started.elapsed();
        if took >= SLOW_DRAW {
            let ms = |time: Duration| time.as_secs_f64() * 1000.0;
            tracing::info!(
                target: "ruffle_aqw_perf",
                "draws into bitmaps: {pictures} with {count} new shapes in {:.1} ms (waited {:.1} ms for {:.1} ms of work, uploads {:.1} ms), held for {:.1} ms",
                ms(took),
                ms(waited),
                ms(Duration::from_micros(work)),
                ms(uploaded - waited),
                ms(since.map_or(Duration::ZERO, |since| started - since)),
            );
        }
    }

    /// Throws away draws that are still held (the update that held them panicked).
    pub fn forget_held_draws() {
        if !ruffle_render::held::any() {
            return;
        }
        ruffle_render::held::forget();
        let shapes = TLS.with(|tls| std::mem::take(&mut *tls.held.borrow_mut()).shapes);
        for shape in shapes {
            shape
                .job
                .cache
                .borrow_mut()
                .replace(&shape.job.placeholder, None);
        }
    }

    /// A display object drawn into a bitmap (`BitmapData.draw`): from `begin` to `draw` its new
    /// shapes are only collected, and then made on all cores.
    ///
    /// They were made one at a time during the walk: the Book of Lore draws a picture of every
    /// saga when it opens, some 560 shapes and glyphs, which froze the game for 0.3 s.
    ///
    /// The scripts don't wait for them either: the draw is held (see `ruffle_render::held`),
    /// and so are the ones after it, until something needs the bitmap or the update ends. By
    /// then the shapes of all but the last draws are done.
    ///
    /// The workers may be busy with a room's shapes, which are queued before these. So a shape
    /// no worker has begun when they are asked for is made on this thread (see
    /// `RenderBackend::start_needed_shape`): at worst a draw does all of them itself, as before.
    pub struct DrawScope(());

    impl DrawScope {
        pub fn begin() -> Self {
            let draw = draws_on_pool().then(Vec::new);
            TLS.with(|tls| {
                *tls.draw.borrow_mut() = draw;
                tls.late.borrow_mut().clear();
            });
            Self(())
        }

        /// Makes the draw, now or when its shapes are done. `None`: the renderer can't.
        pub fn draw(
            self,
            library: &Library<'_>,
            renderer: &mut dyn RenderBackend,
            mut draw: BitmapDraw,
        ) -> Option<Box<dyn SyncHandle>> {
            let (mut jobs, late) = TLS.with(|tls| {
                (
                    tls.draw.borrow_mut().take().unwrap_or_default(),
                    std::mem::take(&mut *tls.late.borrow_mut()),
                )
            });
            if !late.is_empty() {
                let results = late.iter().map(|(placeholder, handle)| {
                    (key(placeholder), Resolution::Finished(handle.clone()))
                });
                draw.patch(&results.collect());
            }
            let source = |job: &DrawJob| {
                let library = library.library_at(job.movie?)?;
                Some(MovieLibrarySource { library })
            };
            if !ruffle_render::held::any() && jobs.len() < 2 {
                // Nothing to share out, and nothing it has to come after.
                if let Some(job) = jobs.pop() {
                    let source = source(&job);
                    let shape = job.shape.shape();
                    let handle = renderer.register_shape_stretched(
                        (&*shape).into(),
                        match &source {
                            Some(source) => source,
                            None => &NullBitmapSource,
                        },
                        job.scale.scale,
                        job.scale.stretch,
                    );
                    job.cache
                        .borrow_mut()
                        .replace(&job.placeholder, Some(handle.clone()));
                    let result = Resolution::Finished(Some(handle));
                    draw.patch(&std::iter::once((key(&job.placeholder), result)).collect());
                }
                return draw.draw(renderer);
            }
            let first = TLS.with(|tls| {
                tls.next_ticket
                    .replace(tls.next_ticket.get() + jobs.len() as u64)
            });
            let mut shapes = Vec::with_capacity(jobs.len());
            for (job, ticket) in jobs.into_iter().zip(first..) {
                let source = source(&job);
                let source: &dyn BitmapSource = match &source {
                    Some(source) => source,
                    None => &NullBitmapSource,
                };
                let bitmaps = KeptBitmaps::of(&job.shape, source, renderer);
                let Measure { scale, stretch } = job.scale;
                let shape = job.shape.clone();
                let made = renderer.start_needed_shape(ticket, shape, scale, stretch, &bitmaps);
                shapes.push(HeldShape {
                    ticket,
                    job,
                    bitmaps,
                    made,
                });
            }
            let drawn = Drawn::default();
            let held = TLS.with(|tls| {
                let mut held = tls.held.borrow_mut();
                held.shapes.append(&mut shapes);
                held.draws.push((draw, drawn.clone()));
                held.since.get_or_insert_with(Instant::now);
                held.draws.len()
            });
            ruffle_render::held::hold(let_go);
            if !holding() || !renderer.holds_draws() || held >= MOST_HELD {
                ruffle_render::held::let_go(renderer);
                return drawn.take();
            }
            Some(Box::new(HeldSync(drawn)))
        }
    }

    impl Drop for DrawScope {
        /// A walk that panicked must not leave its stand-ins in the caches.
        fn drop(&mut self) {
            let jobs = TLS.with(|tls| {
                tls.late.borrow_mut().clear();
                tls.draw.borrow_mut().take()
            });
            for job in jobs.into_iter().flatten() {
                job.cache.borrow_mut().replace(&job.placeholder, None);
            }
        }
    }

    #[cfg(test)]
    mod held_draw_tests {
        use super::*;
        use ruffle_render::backend::null::NullRenderer;
        use ruffle_render::backend::*;
        use ruffle_render::bitmap::{Bitmap, BitmapFormat, RgbaBufRead};
        use ruffle_render::commands::CommandHandler;
        use ruffle_render::error::Error;
        use ruffle_render::shape_utils::DistilledShape;
        use std::borrow::Cow;

        /// A texture, by its name.
        #[derive(Debug)]
        struct Texture(&'static str);
        impl BitmapHandleImpl for Texture {}

        /// A shape that is made, by its ticket (`None`: made at once).
        #[derive(Debug)]
        struct Made(Option<u64>);
        impl ShapeHandleImpl for Made {}

        #[derive(Debug)]
        struct Sync(&'static str);
        impl SyncHandle for Sync {}

        /// Notes what it's given, in order; shapes are done when they are waited for.
        struct Notes {
            null: NullRenderer,
            started: Vec<u64>,
            notes: Vec<String>,
            holds: bool,
        }

        fn name(handle: &BitmapHandle) -> &'static str {
            let any: &dyn std::any::Any = &*handle.0;
            any.downcast_ref::<Texture>().unwrap().0
        }

        impl RenderBackend for Notes {
            fn holds_draws(&self) -> bool {
                self.holds
            }
            fn start_needed_shape(
                &mut self,
                ticket: u64,
                _: ShapeJob,
                _: f32,
                _: Stretch,
                _: &dyn BitmapSource,
            ) -> Option<TessellatedShape> {
                self.started.push(ticket);
                None
            }
            fn collect_shapes(
                &mut self,
                _: Option<Instant>,
                _: &[u64],
                needed: &[u64],
            ) -> Vec<(u64, TessellatedShape)> {
                assert_eq!(needed, self.started);
                let shape = |ticket| {
                    let data = Box::new(ticket);
                    (
                        ticket,
                        TessellatedShape {
                            data,
                            micros: 0,
                            vertices: 0,
                            indices: 0,
                        },
                    )
                };
                // (In any order.)
                std::mem::take(&mut self.started)
                    .into_iter()
                    .rev()
                    .map(shape)
                    .collect()
            }
            fn upload_tessellated(
                &mut self,
                shape: TessellatedShape,
                _: &dyn BitmapSource,
            ) -> Option<ShapeHandle> {
                Some(ShapeHandle(Arc::new(Made(Some(
                    *shape.data.downcast::<u64>().unwrap(),
                )))))
            }
            fn register_shape(&mut self, _: DistilledShape, _: &dyn BitmapSource) -> ShapeHandle {
                ShapeHandle(Arc::new(Made(None)))
            }
            fn render_offscreen(
                &mut self,
                handle: BitmapHandle,
                commands: CommandList,
                _: StageQuality,
                _: PixelRegion,
            ) -> Option<Box<dyn SyncHandle>> {
                ruffle_render::held::let_go(self);
                let shapes = commands.commands.iter().map(|command| match command {
                    Command::RenderShape { shape, .. } => {
                        let any: &dyn std::any::Any = &*shape.0;
                        any.downcast_ref::<Made>()
                            .expect("a shape that is made")
                            .0
                            .is_some()
                    }
                    Command::RenderBitmap { .. } => true,
                    other => panic!("{other:?}"),
                });
                self.notes
                    .push(format!("draw {} {}", name(&handle), shapes.count()));
                Some(Box::new(Sync(name(&handle))))
            }
            fn update_texture(
                &mut self,
                handle: &BitmapHandle,
                _: Bitmap<'_>,
                _: PixelRegion,
            ) -> Result<(), Error> {
                ruffle_render::held::let_go(self);
                self.notes.push(format!("update {}", name(handle)));
                Ok(())
            }

            fn viewport_dimensions(&self) -> ViewportDimensions {
                self.null.viewport_dimensions()
            }
            fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
                self.null.set_viewport_dimensions(dimensions)
            }
            fn submit_frame(&mut self, _: swf::Color, _: CommandList, _: Vec<BitmapCacheEntry>) {}
            fn create_empty_texture(
                &mut self,
                width: std::num::NonZeroU32,
                height: std::num::NonZeroU32,
            ) -> Result<BitmapHandle, Error> {
                self.null.create_empty_texture(width, height)
            }
            fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
                self.null.register_bitmap(bitmap)
            }
            fn create_context3d(
                &mut self,
                profile: Context3DProfile,
            ) -> Result<Box<dyn Context3D>, Error> {
                self.null.create_context3d(profile)
            }
            fn debug_info(&self) -> Cow<'static, str> {
                self.null.debug_info()
            }
            fn name(&self) -> &'static str {
                self.null.name()
            }
            fn set_quality(&mut self, _: StageQuality) {}
            fn compile_pixelbender_shader(
                &mut self,
                shader: ruffle_render::pixel_bender::PixelBenderShader,
            ) -> Result<ruffle_render::pixel_bender::PixelBenderShaderHandle, Error> {
                self.null.compile_pixelbender_shader(shader)
            }
            fn run_pixelbender_shader(
                &mut self,
                shader: ruffle_render::pixel_bender::PixelBenderShaderHandle,
                arguments: &[ruffle_render::pixel_bender_support::PixelBenderShaderArgument],
                target: &PixelBenderTarget,
            ) -> Result<PixelBenderOutput, Error> {
                self.null.run_pixelbender_shader(shader, arguments, target)
            }
            fn resolve_sync_handle(
                &mut self,
                handle: Box<dyn SyncHandle>,
                with_rgba: RgbaBufRead,
            ) -> Result<(), Error> {
                self.null.resolve_sync_handle(handle, with_rgba)
            }
        }

        fn notes(holds: bool) -> Notes {
            let dimensions = ViewportDimensions {
                width: 1,
                height: 1,
                scale_factor: 1.0,
            };
            let null = NullRenderer::new(dimensions);
            Notes {
                null,
                started: Vec::new(),
                notes: Vec::new(),
                holds,
            }
        }

        fn empty_shape() -> swf::Shape {
            swf::Shape {
                version: 1,
                id: 0,
                shape_bounds: Default::default(),
                edge_bounds: Default::default(),
                flags: swf::ShapeFlag::empty(),
                styles: swf::ShapeStyles {
                    fill_styles: Vec::new(),
                    line_styles: Vec::new(),
                },
                shape: Vec::new(),
            }
        }

        type Cache = Rc<RefCell<TessellationCache>>;

        const SCALE: Measure = Measure {
            scale: 1.0,
            stretch: NO_STRETCH,
        };

        /// Walks over the shape of `cache`, as a draw into a bitmap does.
        fn walk(cache: &Cache, commands: &mut CommandList) {
            let found = cache.borrow_mut().find_near_and_touch(&mut SCALE.clone());
            let shape = found.unwrap_or_else(|| {
                let shape = || ShapeJob::Parsed(Arc::new(empty_shape()));
                let handle = queue_for_draw(None, shape, SCALE, cache).unwrap();
                cache.borrow_mut().insert(SCALE, handle.clone());
                handle
            });
            commands.render_shape(shape, Default::default());
        }

        fn made(cache: &Cache) -> bool {
            let found = cache.borrow_mut().find_near_and_touch(&mut SCALE.clone());
            let handle = found.expect("the cache has a shape");
            let any: &dyn std::any::Any = &*handle.0;
            any.is::<Made>()
        }

        fn end(
            scope: DrawScope,
            renderer: &mut Notes,
            target: &'static str,
            commands: CommandList,
        ) -> Option<Box<dyn SyncHandle>> {
            let bounds = PixelRegion::for_whole_size(1, 1);
            let handle = BitmapHandle(Arc::new(Texture(target)));
            let picture = Picture {
                handle,
                commands,
                bounds,
            };
            let quality = StageQuality::Best;
            let draw = BitmapDraw {
                filtered: Vec::new(),
                picture,
                sharp: None,
                quality,
            };
            scope.draw(&Library::empty(), renderer, draw)
        }

        fn draw(
            renderer: &mut Notes,
            target: &'static str,
            caches: &[&Cache],
        ) -> Box<dyn SyncHandle> {
            let scope = DrawScope::begin();
            let mut commands = CommandList::new();
            for cache in caches {
                walk(cache, &mut commands);
            }
            end(scope, renderer, target, commands).unwrap()
        }

        fn caches() -> [Cache; 5] {
            std::array::from_fn(|_| TessellationCache::new_shared())
        }

        fn is_held(sync: &dyn SyncHandle) -> bool {
            let any: &dyn std::any::Any = sync;
            any.is::<HeldSync>()
        }

        fn update(renderer: &mut Notes, target: &'static str) {
            let bitmap = Bitmap::new(1, 1, BitmapFormat::Rgba, vec![0; 4]);
            let handle = BitmapHandle(Arc::new(Texture(target)));
            renderer
                .update_texture(&handle, bitmap, PixelRegion::for_whole_size(1, 1))
                .unwrap();
        }

        #[test]
        fn draws_wait_for_their_shapes_in_order() {
            let (renderer, [a, b, c, d, e]) = (&mut notes(true), caches());
            // One new shape, and nothing to come after: at once.
            let sync = draw(renderer, "one", &[&a]);
            assert!(!is_held(&*sync) && made(&a) && !ruffle_render::held::any());
            // Several: later.
            let first = draw(renderer, "two", &[&a, &b, &c]);
            assert!(is_held(&*first) && !made(&b) && !made(&c));
            assert_eq!(renderer.notes, ["draw one 1"]);
            // Whatever is drawn after that comes after it: something new, shapes the first one
            // waits for, nothing new.
            draw(renderer, "three", &[&d]);
            draw(renderer, "four", &[&c, &b, &c]);
            draw(renderer, "five", &[&a]);
            draw(renderer, "six", &[]);
            assert_eq!(renderer.notes, ["draw one 1"]);
            assert_eq!(renderer.started.len(), 3);
            // Its pixels are read.
            let sync = drawn(first, renderer);
            let any: &dyn std::any::Any = &*sync;
            assert_eq!(any.downcast_ref::<Sync>().unwrap().0, "two");
            let all = [
                "draw one 1",
                "draw two 3",
                "draw three 1",
                "draw four 3",
                "draw five 1",
                "draw six 0",
            ];
            assert_eq!(renderer.notes, all);
            assert!([&a, &b, &c, &d].into_iter().all(made) && !ruffle_render::held::any());
            // From here on it's as in the beginning.
            assert!(!is_held(&*draw(renderer, "seven", &[&e, &a])));
            assert_eq!(renderer.notes.last().unwrap(), "draw seven 2");
        }

        #[test]
        fn a_texture_is_written_after_the_draws_before_it() {
            let (renderer, [a, b, c, d, _]) = (&mut notes(true), caches());
            draw(renderer, "one", &[&a, &b]);
            update(renderer, "two");
            assert_eq!(renderer.notes, ["draw one 2", "update two"]);
            // While another draw is walked, which has come across a shape of the held one.
            draw(renderer, "three", &[&c, &d]);
            let scope = DrawScope::begin();
            let mut commands = CommandList::new();
            walk(&c, &mut commands);
            update(renderer, "four");
            walk(&d, &mut commands);
            end(scope, renderer, "five", commands).unwrap();
            assert_eq!(
                renderer.notes[2..],
                ["draw three 2", "update four", "draw five 2"]
            );
            assert!(TLS.with(|tls| tls.late.borrow().is_empty()));
        }

        #[test]
        fn not_too_many_are_held() {
            let (renderer, [a, b, ..]) = (&mut notes(true), caches());
            draw(renderer, "first", &[&a, &b]);
            for _ in 2..MOST_HELD {
                assert!(is_held(&*draw(renderer, "more", &[])));
            }
            assert!(renderer.notes.is_empty());
            assert!(!is_held(&*draw(renderer, "last", &[])));
            assert_eq!(renderer.notes.len(), MOST_HELD);
            assert_eq!(renderer.notes[0], "draw first 2");
        }

        #[test]
        fn nothing_is_held_for_a_renderer_that_cannot_tell() {
            let (renderer, [a, b, ..]) = (&mut notes(false), caches());
            assert!(!is_held(&*draw(renderer, "one", &[&a, &b])));
            assert_eq!(renderer.notes, ["draw one 2"]);
            assert!(made(&a) && made(&b));
        }

        #[test]
        fn what_a_panicked_update_held_is_thrown_away() {
            let (renderer, [a, b, ..]) = (&mut notes(true), caches());
            draw(renderer, "one", &[&a, &b]);
            forget_held_draws();
            assert!(!ruffle_render::held::any());
            assert!(
                a.borrow_mut()
                    .find_near_and_touch(&mut SCALE.clone())
                    .is_none()
            );
            renderer.started.clear();
            update(renderer, "two");
            assert_eq!(renderer.notes, ["update two"]);
        }
    }

    /// Swap completed placeholders for their handles and omit pending or
    /// failed draws. Ordinary shapes do not appear in the table.
    fn patch(list: &mut CommandList, results: &Resolutions) {
        list.commands.retain_mut(|command| match command {
            Command::RenderShape { shape, .. } => match results.get(&key(shape)) {
                Some(Resolution::Finished(Some(handle))) => {
                    *shape = handle.clone();
                    true
                }
                Some(Resolution::Finished(None) | Resolution::Pending(_)) => false,
                None => true,
            },
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                patch(maskee_commands, results);
                patch(mask_commands, results);
                true
            }
            Command::Blend(commands, _) => {
                patch(commands, results);
                true
            }
            _ => true,
        });
    }
}

/// AQW build: 9-slice scaling of shapes (see `Graphic::sliced_handle`).
///
/// Like Flash, each point of the shape's outlines (and curve control points) is moved on its
/// own, per axis: left of the grid it keeps its distance to the scaled left edge of the
/// parent's bounds, right of it its distance to the scaled right edge, and inside it's spread
/// evenly between the two (same for y). The parent's scale comes from its own matrix, so
/// corners still scale with everything above it (as in Flash, where a tooltip's 7 px corners
/// grow with the window). Gradient and bitmap fills are scaled normally, and line widths keep
/// their size (the parent's scale isn't applied to them).
pub(crate) mod scale9 {
    use ruffle_render::matrix::Matrix;
    use std::sync::Arc;
    use swf::{
        FillStyle, LineStyle, Point, PointDelta, Rectangle, ShapeRecord, ShapeStyles, Twips,
    };

    /// Sliced shapes kept per shape (sizes in use at the same time, e.g. several panels).
    pub const CACHE_SIZE: usize = 8;

    pub type Entry = (
        Key,
        Arc<super::shared_shapes::LazyShape>,
        std::rc::Rc<std::cell::RefCell<crate::tessellation_cache::TessellationCache>>,
    );

    /// One axis: the parent's bounds, its grid lines and its scale.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Axis {
        min: f64,
        max: f64,
        grid_min: f64,
        grid_max: f64,
        scale: f64,
    }

    impl Axis {
        fn new(
            min: Twips,
            max: Twips,
            grid_min: Twips,
            grid_max: Twips,
            scale: f64,
        ) -> Option<Self> {
            let (min, max) = (min.get() as f64, max.get() as f64);
            if max <= min {
                return None;
            }
            let grid_min = (grid_min.get() as f64).clamp(min, max);
            let grid_max = (grid_max.get() as f64).clamp(min, max);
            (grid_max > grid_min).then_some(Self {
                min,
                max,
                grid_min,
                grid_max,
                scale,
            })
        }

        /// Where `v` (in the parent's coordinates, twips) goes once the parent is scaled.
        fn map(&self, v: f64) -> f64 {
            let start = self.min * self.scale;
            let end = self.max * self.scale;
            let fixed_min = self.grid_min - self.min;
            let fixed_max = self.max - self.grid_max;
            if fixed_min + fixed_max > end - start {
                // Scaled smaller than the parts outside the grid: shrink those to fit.
                let k = (end - start) / (fixed_min + fixed_max);
                return if v <= self.grid_min {
                    start + (v - self.min) * k
                } else if v >= self.grid_max {
                    end - (self.max - v) * k
                } else {
                    start + fixed_min * k
                };
            }
            if v <= self.grid_min {
                start + (v - self.min)
            } else if v >= self.grid_max {
                end - (self.max - v)
            } else {
                let middle_start = start + fixed_min;
                let middle_end = end - fixed_max;
                middle_start
                    + (v - self.grid_min) * (middle_end - middle_start)
                        / (self.grid_max - self.grid_min)
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Slicing {
        x: Axis,
        y: Axis,
    }

    impl Slicing {
        pub fn new(
            bounds: Rectangle<Twips>,
            grid: Rectangle<Twips>,
            scale_x: f64,
            scale_y: f64,
        ) -> Option<Self> {
            Some(Self {
                x: Axis::new(bounds.x_min, bounds.x_max, grid.x_min, grid.x_max, scale_x)?,
                y: Axis::new(bounds.y_min, bounds.y_max, grid.y_min, grid.y_max, scale_y)?,
            })
        }

        fn map(&self, (x, y): (f64, f64)) -> (f64, f64) {
            (self.x.map(x), self.y.map(y))
        }
    }

    /// Identifies a sliced shape: the shape's matrix in the parent, and the slicing.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Key {
        child: [f32; 4],
        child_translation: (Twips, Twips),
        slicing: Slicing,
    }

    impl Key {
        pub fn new(child: &Matrix, slicing: &Slicing) -> Self {
            Self {
                child: [child.a, child.b, child.c, child.d],
                child_translation: (child.tx, child.ty),
                slicing: *slicing,
            }
        }
    }

    /// A point of the shape (twips) in the parent's coordinates.
    fn to_parent(m: &Matrix, x: f64, y: f64) -> (f64, f64) {
        (
            m.a as f64 * x + m.c as f64 * y + m.tx.get() as f64,
            m.b as f64 * x + m.d as f64 * y + m.ty.get() as f64,
        )
    }

    fn round((x, y): (f64, f64)) -> (i32, i32) {
        (x.round() as i32, y.round() as i32)
    }

    fn fill(style: &FillStyle, fill_matrix: &Matrix) -> FillStyle {
        let transformed = |m: &swf::Matrix| swf::Matrix::from(*fill_matrix * Matrix::from(*m));
        match style {
            FillStyle::Color(_) => style.clone(),
            FillStyle::LinearGradient(g) => FillStyle::LinearGradient(swf::Gradient {
                matrix: transformed(&g.matrix),
                ..g.clone()
            }),
            FillStyle::RadialGradient(g) => FillStyle::RadialGradient(swf::Gradient {
                matrix: transformed(&g.matrix),
                ..g.clone()
            }),
            FillStyle::FocalGradient {
                gradient,
                focal_point,
            } => FillStyle::FocalGradient {
                gradient: swf::Gradient {
                    matrix: transformed(&gradient.matrix),
                    ..gradient.clone()
                },
                focal_point: *focal_point,
            },
            FillStyle::Bitmap {
                id,
                matrix,
                is_smoothed,
                is_repeating,
            } => FillStyle::Bitmap {
                id: *id,
                matrix: transformed(matrix),
                is_smoothed: *is_smoothed,
                is_repeating: *is_repeating,
            },
        }
    }

    fn styles(styles: &ShapeStyles, fill_matrix: &Matrix, line_scale: f64) -> ShapeStyles {
        ShapeStyles {
            fill_styles: styles
                .fill_styles
                .iter()
                .map(|style| fill(style, fill_matrix))
                .collect(),
            line_styles: styles
                .line_styles
                .iter()
                .map(|line: &LineStyle| {
                    let width = Twips::new((line.width().get() as f64 * line_scale).round() as i32);
                    line.clone()
                        .with_width(width)
                        .with_fill_style(fill(line.fill_style(), fill_matrix))
                })
                .collect(),
        }
    }

    /// `shape` with its points sliced, in the scaled parent's coordinates.
    pub fn slice_shape(shape: &swf::Shape, child: &Matrix, slicing: &Slicing) -> swf::Shape {
        let map = |x: f64, y: f64| round(slicing.map(to_parent(child, x, y)));
        // Fills are scaled normally: shape -> parent -> parent's scale.
        let fill_matrix = Matrix::scale(slicing.x.scale as f32, slicing.y.scale as f32) * *child;
        // Line widths keep their size in the parent.
        let line_scale = (((child.a * child.a + child.b * child.b) as f64).sqrt()
            + ((child.c * child.c + child.d * child.d) as f64).sqrt())
            / 2.0;

        let mut records = Vec::with_capacity(shape.shape.len() + 1);
        // Drawing starts at the shape's origin, which moves too.
        let mut pen = (0.0, 0.0);
        let mut out = map(0.0, 0.0);
        records.push(ShapeRecord::StyleChange(Box::new(swf::StyleChangeData {
            move_to: Some(Point::new(Twips::new(out.0), Twips::new(out.1))),
            fill_style_0: None,
            fill_style_1: None,
            line_style: None,
            new_styles: None,
        })));
        for record in &shape.shape {
            match record {
                ShapeRecord::StyleChange(change) => {
                    let mut change = (**change).clone();
                    if let Some(to) = change.move_to {
                        pen = (to.x.get() as f64, to.y.get() as f64);
                        out = map(pen.0, pen.1);
                        change.move_to = Some(Point::new(Twips::new(out.0), Twips::new(out.1)));
                    }
                    if let Some(new_styles) = &change.new_styles {
                        change.new_styles = Some(styles(new_styles, &fill_matrix, line_scale));
                    }
                    records.push(ShapeRecord::StyleChange(Box::new(change)));
                }
                ShapeRecord::StraightEdge { delta } => {
                    pen.0 += delta.dx.get() as f64;
                    pen.1 += delta.dy.get() as f64;
                    let to = map(pen.0, pen.1);
                    records.push(ShapeRecord::StraightEdge {
                        delta: PointDelta::new(Twips::new(to.0 - out.0), Twips::new(to.1 - out.1)),
                    });
                    out = to;
                }
                ShapeRecord::CurvedEdge {
                    control_delta,
                    anchor_delta,
                } => {
                    let control_pen = (
                        pen.0 + control_delta.dx.get() as f64,
                        pen.1 + control_delta.dy.get() as f64,
                    );
                    pen = (
                        control_pen.0 + anchor_delta.dx.get() as f64,
                        control_pen.1 + anchor_delta.dy.get() as f64,
                    );
                    let control = map(control_pen.0, control_pen.1);
                    let to = map(pen.0, pen.1);
                    records.push(ShapeRecord::CurvedEdge {
                        control_delta: PointDelta::new(
                            Twips::new(control.0 - out.0),
                            Twips::new(control.1 - out.1),
                        ),
                        anchor_delta: PointDelta::new(
                            Twips::new(to.0 - control.0),
                            Twips::new(to.1 - control.1),
                        ),
                    });
                    out = to;
                }
            }
        }

        // The mapping keeps the order of points per axis, so bounds map corner to corner.
        let map_rect = |r: &Rectangle<Twips>| {
            let corners = [
                to_parent(child, r.x_min.get() as f64, r.y_min.get() as f64),
                to_parent(child, r.x_max.get() as f64, r.y_min.get() as f64),
                to_parent(child, r.x_min.get() as f64, r.y_max.get() as f64),
                to_parent(child, r.x_max.get() as f64, r.y_max.get() as f64),
            ];
            let (mut x_min, mut y_min) = (f64::MAX, f64::MAX);
            let (mut x_max, mut y_max) = (f64::MIN, f64::MIN);
            for corner in corners {
                let (x, y) = slicing.map(corner);
                x_min = x_min.min(x);
                y_min = y_min.min(y);
                x_max = x_max.max(x);
                y_max = y_max.max(y);
            }
            Rectangle {
                x_min: Twips::new(x_min.floor() as i32),
                y_min: Twips::new(y_min.floor() as i32),
                x_max: Twips::new(x_max.ceil() as i32),
                y_max: Twips::new(y_max.ceil() as i32),
            }
        };

        swf::Shape {
            version: shape.version,
            id: shape.id,
            shape_bounds: map_rect(&shape.shape_bounds),
            edge_bounds: map_rect(&shape.edge_bounds),
            flags: shape.flags,
            styles: styles(&shape.styles, &fill_matrix, line_scale),
            shape: records,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn px(v: f64) -> Twips {
            Twips::from_pixels(v)
        }

        fn rect(x0: f64, x1: f64, y0: f64, y1: f64) -> Rectangle<Twips> {
            Rectangle {
                x_min: px(x0),
                x_max: px(x1),
                y_min: px(y0),
                y_max: px(y1),
            }
        }

        #[test]
        fn corners_keep_their_size() {
            // AQW's tooltip background: a 213 x 20 box, grid x 12..200, y 7..12.75,
            // stretched to 265 x 270.
            let slicing = Slicing::new(
                rect(0.0, 213.0, 0.0, 20.0),
                rect(12.0, 200.0, 7.0, 12.75),
                265.0 / 213.0,
                13.5,
            )
            .unwrap();
            let p = |x: f64, y: f64| {
                let (x, y) = slicing.map((x * 20.0, y * 20.0));
                (x / 20.0, y / 20.0)
            };
            // Outer edges scale normally.
            assert!(p(0.0, 0.0).0.abs() < 1e-9);
            assert!((p(213.0, 20.0).0 - 265.0).abs() < 1e-6);
            assert!((p(213.0, 20.0).1 - 270.0).abs() < 1e-6);
            // Corner points keep their distance to the edges.
            let (x, y) = p(7.0, 2.05);
            assert!((x - 7.0).abs() < 1e-6 && (y - 2.05).abs() < 1e-6);
            let (x, y) = p(210.95, 17.95);
            assert!((x - (265.0 - 2.05)).abs() < 1e-6 && (y - (270.0 - 2.05)).abs() < 1e-6);
            // The grid lines land their fixed distances in.
            assert!((p(12.0, 0.0).0 - 12.0).abs() < 1e-6);
            assert!((p(200.0, 0.0).0 - (265.0 - 13.0)).abs() < 1e-6);
        }

        #[test]
        fn shrinking_below_the_corners_scales_them_down() {
            let slicing = Slicing::new(
                rect(0.0, 100.0, 0.0, 100.0),
                rect(20.0, 80.0, 20.0, 80.0),
                0.2,
                1.0,
            )
            .unwrap();
            // 20 px wide: the two 20 px sides shrink to 10 px each.
            let (x, _) = slicing.map((px(20.0).get() as f64, 0.0));
            assert!((x / 20.0 - 10.0).abs() < 1e-6);
            let (x, _) = slicing.map((px(100.0).get() as f64, 0.0));
            assert!((x / 20.0 - 20.0).abs() < 1e-6);
        }

        #[test]
        fn sliced_shape_follows_the_mapping() {
            // A line from (5, 5) to (95, 5), grid 10..90, parent scaled 3x by 1x.
            let shape = swf::Shape {
                version: 4,
                id: 1,
                shape_bounds: rect(0.0, 100.0, 0.0, 100.0),
                edge_bounds: rect(0.0, 100.0, 0.0, 100.0),
                flags: swf::ShapeFlag::empty(),
                styles: ShapeStyles {
                    fill_styles: vec![],
                    line_styles: vec![],
                },
                shape: vec![
                    ShapeRecord::StyleChange(Box::new(swf::StyleChangeData {
                        move_to: Some(Point::new(px(5.0), px(5.0))),
                        fill_style_0: None,
                        fill_style_1: None,
                        line_style: None,
                        new_styles: None,
                    })),
                    ShapeRecord::StraightEdge {
                        delta: PointDelta::new(px(90.0), px(0.0)),
                    },
                ],
            };
            let slicing = Slicing::new(
                rect(0.0, 100.0, 0.0, 100.0),
                rect(10.0, 90.0, 10.0, 90.0),
                3.0,
                1.0,
            )
            .unwrap();
            let sliced = slice_shape(&shape, &Matrix::IDENTITY, &slicing);
            let ShapeRecord::StyleChange(change) = &sliced.shape[1] else {
                panic!("expected a move")
            };
            assert_eq!(change.move_to, Some(Point::new(px(5.0), px(5.0))));
            let ShapeRecord::StraightEdge { delta } = &sliced.shape[2] else {
                panic!("expected an edge")
            };
            // 95 -> 300 - 5 = 295.
            assert_eq!(delta.dx, px(290.0));
            assert_eq!(sliced.shape_bounds.x_max, px(300.0));
        }
    }
}
