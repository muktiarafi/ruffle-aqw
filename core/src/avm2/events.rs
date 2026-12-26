//! Core event structure

use crate::avm2::Avm2;
use crate::avm2::activation::Activation;
use crate::avm2::function::FunctionArgs;
use crate::avm2::globals::slots::flash_events_event_dispatcher as slots;
use crate::avm2::object::FunctionObjectData;
use crate::avm2::object::{EventObject, FunctionObject, Object, TObject as _};
use crate::display_object::TDisplayObject;
use crate::string::AvmString;
use fnv::FnvHashMap;
use gc_arena::{Collect, Gc, GcWeak, Mutation};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

/// Which phase of event dispatch is currently occurring.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EventPhase {
    /// The event has yet to be fired on the target and is descending the
    /// ancestors of the event target.
    Capturing = 1,

    /// The event is currently firing on the target.
    AtTarget = 2,

    /// The event has already fired on the target and is ascending the
    /// ancestors of the event target.
    Bubbling = 3,
}

/// How this event is allowed to propagate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PropagationMode {
    /// Propagate events normally.
    Allow,

    /// Stop capturing or bubbling events.
    Stop,

    /// Stop running event handlers altogether.
    StopImmediate,
}

/// Represents data fields of an event that can be fired on an object that
/// implements `IEventDispatcher`.
#[derive(Clone, Collect)]
#[collect(no_drop)]
pub struct Event<'gc> {
    /// Whether the event "bubbles" - fires on its parents after it
    /// fires on the child.
    bubbles: bool,

    /// Whether the event has a default response that an event handler
    /// can request to not occur.
    cancelable: bool,

    /// Whether the event's default response has been cancelled.
    cancelled: bool,

    /// Whether event propagation has stopped.
    #[collect(require_static)]
    propagation: PropagationMode,

    /// The object currently having its event handlers invoked.
    current_target: Option<Object<'gc>>,

    /// The current event phase.
    #[collect(require_static)]
    event_phase: EventPhase,

    /// The object this event was dispatched on.
    target: Option<Object<'gc>>,

    /// The name of the event being triggered.
    event_type: AvmString<'gc>,
}

impl<'gc> Event<'gc> {
    /// Construct a new event of a given type.
    pub fn new(event_type: AvmString<'gc>) -> Self {
        Event {
            bubbles: false,
            cancelable: false,
            cancelled: false,
            propagation: PropagationMode::Allow,
            current_target: None,
            event_phase: EventPhase::AtTarget,
            target: None,
            event_type,
        }
    }

    pub fn event_type(&self) -> AvmString<'gc> {
        self.event_type
    }

    pub fn set_event_type(&mut self, event_type: AvmString<'gc>) {
        self.event_type = event_type;
    }

    pub fn is_bubbling(&self) -> bool {
        self.bubbles
    }

    pub fn set_bubbles(&mut self, bubbling: bool) {
        self.bubbles = bubbling;
    }

    pub fn is_cancelable(&self) -> bool {
        self.cancelable
    }

    pub fn set_cancelable(&mut self, cancelable: bool) {
        self.cancelable = cancelable;
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    pub fn cancel(&mut self) {
        if self.cancelable {
            self.cancelled = true;
        }
    }

    pub fn is_propagation_stopped(&self) -> bool {
        self.propagation != PropagationMode::Allow
    }

    pub fn stop_propagation(&mut self) {
        if self.propagation != PropagationMode::StopImmediate {
            self.propagation = PropagationMode::Stop;
        }
    }

    pub fn is_propagation_stopped_immediately(&self) -> bool {
        self.propagation == PropagationMode::StopImmediate
    }

    pub fn stop_immediate_propagation(&mut self) {
        self.propagation = PropagationMode::StopImmediate;
    }

    pub fn phase(&self) -> EventPhase {
        self.event_phase
    }

    pub fn set_phase(&mut self, phase: EventPhase) {
        self.event_phase = phase;
    }

    pub fn target(&self) -> Option<Object<'gc>> {
        self.target
    }

    pub fn set_target(&mut self, target: Object<'gc>) {
        self.target = Some(target)
    }

    pub fn current_target(&self) -> Option<Object<'gc>> {
        self.current_target
    }

    pub fn set_current_target(&mut self, current_target: Object<'gc>) {
        self.current_target = Some(current_target)
    }
}

/// A set of handlers organized by event type, priority, and order added.
#[derive(Clone, Collect)]
#[collect(no_drop)]
pub struct DispatchList<'gc>(FnvHashMap<AvmString<'gc>, BTreeMap<i32, Vec<EventHandler<'gc>>>>);

impl<'gc> DispatchList<'gc> {
    /// Construct a new dispatch list.
    pub fn new() -> Self {
        Self(Default::default())
    }

    /// Get all of the event handlers for a given event type, if such a type
    /// exists.
    fn get_event(&self, event: AvmString<'gc>) -> Option<&BTreeMap<i32, Vec<EventHandler<'gc>>>> {
        self.0.get(&event)
    }

    /// Add an event handler to this dispatch list.
    ///
    /// This enforces the invariant that an `EventHandler` must not appear at
    /// more than one priority (since we can't enforce that with clever-er data
    /// structure selection). If an event handler already exists, it will not
    /// be added again, and this function will silently fail.
    pub fn add_event_listener(
        &mut self,
        event: AvmString<'gc>,
        priority: i32,
        handler: FunctionObject<'gc>,
        use_capture: bool,
        use_weak_reference: bool,
    ) {
        let new_handler = EventHandler::new(handler, use_capture, use_weak_reference);
        let priorities = self.0.entry(event).or_default();
        // Compact while checking for duplicates. Even a duplicate can arrive
        // after a collection. Keep the original priority, order and strength.
        let mut duplicate = false;
        priorities.retain(|_, set| {
            set.retain(|h| {
                if h.handler.is_dropped() {
                    return false;
                }
                duplicate = duplicate || *h == new_handler;
                true
            });
            !set.is_empty()
        });
        if !duplicate {
            priorities.entry(priority).or_default().push(new_handler);
        }
    }

    /// Remove an event handler from this dispatch list.
    ///
    /// Any listener that has the same handler and capture-phase flag will be
    /// removed from any priority in the list.
    pub fn remove_event_listener(
        &mut self,
        event: AvmString<'gc>,
        handler: FunctionObject<'gc>,
        use_capture: bool,
    ) {
        let Some(priorities) = self.0.get_mut(&event) else {
            return;
        };
        let old_handler = EventHandler::new(handler, use_capture, false);
        // Prune both phases, but remove a live handler only in the requested
        // phase. The event name is private to this list, independent of AVM2's
        // broadcast target order and of snapshots already being dispatched.
        priorities.retain(|_, set| {
            set.retain(|h| !h.handler.is_dropped() && *h != old_handler);
            !set.is_empty()
        });
        if priorities.is_empty() {
            self.0.remove(&event);
        }
    }

    /// AQW build (pick-log diagnostic): this event's listeners in both phases, as (alive, weak
    /// ones whose function has been collected).
    pub fn aqw_listener_counts(&self, event: AvmString<'gc>) -> (usize, usize) {
        self.get_event(event)
            .into_iter()
            .flat_map(|sheaf| sheaf.values().flatten())
            .fold((0, 0), |(alive, collected), h| {
                if h.handler.is_dropped() {
                    (alive, collected + 1)
                } else {
                    (alive + 1, collected)
                }
            })
    }

    /// Determine if there are any event listeners in this dispatch list.
    pub fn has_event_listener(&self, event: AvmString<'gc>) -> bool {
        if let Some(event_sheaf) = self.get_event(event) {
            for set in event_sheaf.values() {
                if set.iter().any(|h| !h.handler.is_dropped()) {
                    return true;
                }
            }
        }

        false
    }

    /// Yield the event handlers on this dispatch list for a given event.
    ///
    /// Event handlers will be yielded in the order they are intended to be
    /// executed.
    ///
    /// `use_capture` indicates if you want handlers that execute during the
    /// capture phase, or handlers that execute during the bubble and target
    /// phases.
    pub fn iter_event_handlers<'a>(
        &'a self,
        event: AvmString<'gc>,
        use_capture: bool,
        mc: &'a Mutation<'gc>,
    ) -> impl 'a + Iterator<Item = FunctionObject<'gc>> {
        self.get_event(event)
            .into_iter()
            .flat_map(|priorities| priorities.values().rev())
            .flatten()
            .filter(move |eh| eh.use_capture == use_capture)
            .filter_map(move |eh| eh.handler.get(mc))
    }
}

impl Default for DispatchList<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// How a dispatch list holds a listener.
#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
enum ListenerRef<'gc> {
    Strong(FunctionObject<'gc>),
    /// `useWeakReference` (AQW build), as in Flash: the listener no longer keeps its function
    /// alive. Ruffle caches method closures on their receiver, so a weak method listener works
    /// exactly as long as its object is alive; an anonymous closure only lives while something
    /// else references it. Previously Ruffle ignored `useWeakReference`, so e.g. avatars that
    /// registered weak listeners on long-lived objects were never collected and kept running
    /// off-screen.
    Weak(GcWeak<'gc, FunctionObjectData<'gc>>),
}

impl<'gc> ListenerRef<'gc> {
    fn ptr(&self) -> *const FunctionObjectData<'gc> {
        match self {
            Self::Strong(f) => Gc::as_ptr(f.0),
            Self::Weak(w) => w.as_ptr(),
        }
    }

    fn is_dropped(&self) -> bool {
        matches!(self, Self::Weak(w) if w.is_dropped())
    }

    fn get(&self, mc: &Mutation<'gc>) -> Option<FunctionObject<'gc>> {
        match self {
            Self::Strong(f) => Some(*f),
            Self::Weak(w) => w.upgrade(mc).map(FunctionObject),
        }
    }
}

/// `useWeakReference` registrations of method closures (AQW build perf log).
pub static WEAK_LISTENERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `useWeakReference` registrations of anonymous closures (AQW build perf log).
pub static WEAK_ANON_LISTENERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `RUFFLE_STRONG_ANON_LISTENERS` keeps weakly-registered anonymous closures strong (the
/// previous behavior), in case content turns out to depend on them surviving.
fn weak_anonymous_listeners() -> bool {
    static WEAK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WEAK.get_or_init(|| std::env::var_os("RUFFLE_STRONG_ANON_LISTENERS").is_none())
}

/// A single instance of an event handler.
#[derive(Clone, Collect)]
#[collect(no_drop)]
struct EventHandler<'gc> {
    /// The event handler to call.
    handler: ListenerRef<'gc>,

    /// Indicates if this handler should only be called for capturing events
    /// (when `true`), or if it should only be called for bubbling and
    /// at-target events (when `false`).
    use_capture: bool,
}

impl<'gc> EventHandler<'gc> {
    fn new(handler: FunctionObject<'gc>, use_capture: bool, use_weak_reference: bool) -> Self {
        let bound = handler.is_bound_method();
        if use_weak_reference {
            let counter = if bound {
                &WEAK_LISTENERS
            } else {
                &WEAK_ANON_LISTENERS
            };
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let handler = if use_weak_reference && (bound || weak_anonymous_listeners()) {
            ListenerRef::Weak(Gc::downgrade(handler.0))
        } else {
            ListenerRef::Strong(handler)
        };
        Self {
            handler,
            use_capture,
        }
    }
}

impl PartialEq for EventHandler<'_> {
    fn eq(&self, rhs: &Self) -> bool {
        // A dropped weak listener matches nothing: its address may have been reused.
        self.use_capture == rhs.use_capture
            && !self.handler.is_dropped()
            && !rhs.handler.is_dropped()
            && std::ptr::eq(self.handler.ptr(), rhs.handler.ptr())
    }
}

impl Eq for EventHandler<'_> {}

impl Hash for EventHandler<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.use_capture.hash(state);
        self.handler.ptr().hash(state);
    }
}

/// Retrieve the parent of a given `EventDispatcher`.
///
/// `EventDispatcher` does not provide a generic way for it's subclasses to
/// indicate ancestry. Instead, only specific event targets provide a hierarchy
/// to traverse. If no hierarchy is available, this returns `None`, as if the
/// target had no parent.
pub fn parent_of(target: Object<'_>) -> Option<Object<'_>> {
    if let Some(dobj) = target.as_display_object()
        && let Some(dparent) = dobj.parent()
        && let Some(parent) = dparent.object2()
    {
        return Some(parent.into());
    }

    None
}

/// Call all of the event handlers on a given target.
///
/// The `target` is the current target of the `event`. `event` must be a valid
/// `EventObject`, or this function will panic. You must have already set the
/// event's phase to match what targets you are dispatching to, or you will
/// call the wrong handlers.
fn dispatch_event_to_target<'gc>(
    activation: &mut Activation<'_, 'gc>,
    dispatcher: Object<'gc>,
    real_target: Object<'gc>,
    current_target: Object<'gc>,
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) {
    let Some(dispatch_list) = dispatcher.get_slot(slots::DISPATCH_LIST).as_object() else {
        return;
    };

    // Snapshot all live handlers before calling user code. Reentrant callbacks can
    // change the list. Common targets have only one or two handlers in this phase.
    let handlers: SmallVec<[FunctionObject<'gc>; 2]> = {
        let evt = event.event();
        let use_capture = evt.phase() == EventPhase::Capturing;
        let list = dispatch_list
            .as_dispatch()
            .expect("Internal dispatch list is missing during dispatch!");
        list.iter_event_handlers(evt.event_type(), use_capture, activation.gc())
            .collect()
    };
    if handlers.is_empty() {
        return;
    }
    {
        let mut evt = event.event_mut(activation.gc());
        evt.set_target(real_target);
        evt.set_current_target(current_target);
    }

    if simulate_dispatch {
        return;
    }

    for handler in handlers.iter() {
        if event.event().is_propagation_stopped_immediately() {
            break;
        }

        let global = activation.context.avm2.toplevel_global_object().unwrap();

        let args = &[event.into()];
        let result = handler.call(activation, global.into(), FunctionArgs::from_slice(args));
        if let Err(err) = result {
            let event_name = event.event().event_type();

            // AQW build (diagnostic): say whose listener failed and which SWF it came from.
            if let Some(object) = current_target.as_display_object() {
                tracing::warn!(
                    target: "ruffle_core::avm2",
                    "failing \"{event_name}\" listener on {} '{}' from {}",
                    current_target.instance_class().name().local_name(),
                    object.name().map(|n| n.to_string()).unwrap_or_default(),
                    object.movie().url()
                );
            }

            Avm2::uncaught_error(
                activation,
                None, // TODO we need to set this, but how?
                err,
                &format!("Error dispatching event \"{}\"", event_name),
            );
        }
    }
}

// Snapshot before calling any handlers. Reparenting during capture must
// not change the bubble path. Deep trees spill to the heap.
#[inline]
fn event_ancestors<'gc>(target: Object<'gc>) -> SmallVec<[Object<'gc>; 4]> {
    let mut ancestor_list = SmallVec::<[Object<'gc>; 4]>::new();
    // Edge case - during button construction, we fire bubbling events for objects
    // that are in the hierarchy (and have `DisplayObject.stage` return the actual stage),
    // but do not yet have their *parent* object constructed. As a result, we walk through
    // the parent DisplayObject hierarchy, only adding ancestors that have objects constructed.
    let mut parent = target.as_display_object().and_then(|dobj| dobj.parent());
    while let Some(parent_dobj) = parent {
        if let Some(parent_obj) = parent_dobj.object2() {
            ancestor_list.push(parent_obj.into());
        }
        parent = parent_dobj.parent();
    }
    ancestor_list
}

pub fn dispatch_event<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) -> bool {
    let target = this.get_slot(slots::TARGET).as_object().unwrap_or(this);
    let ancestor_list = event_ancestors(target);

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::Capturing);

    for ancestor in ancestor_list.iter().rev() {
        if event.event().is_propagation_stopped() {
            break;
        }

        dispatch_event_to_target(
            activation,
            *ancestor,
            target,
            *ancestor,
            event,
            simulate_dispatch,
        );
    }

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::AtTarget);

    if !event.event().is_propagation_stopped() {
        dispatch_event_to_target(activation, this, target, target, event, simulate_dispatch);
    }

    event
        .event_mut(activation.context.gc_context)
        .set_phase(EventPhase::Bubbling);

    if event.event().is_bubbling() {
        for ancestor in ancestor_list.iter() {
            if event.event().is_propagation_stopped() {
                break;
            }

            dispatch_event_to_target(
                activation,
                *ancestor,
                target,
                *ancestor,
                event,
                simulate_dispatch,
            );
        }
    }

    // If the target is set, the event was handled
    event.event().target.is_some()
}

/// Like `dispatch_event`, but does not run the Capturing and Bubbling phases,
/// and dispatches the event regardless of whether propagation has been stopped.
/// This matches FP's event broadcasting logic.
pub fn broadcast_event<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    event: EventObject<'gc>,
) {
    let target = this.get_slot(slots::TARGET).as_object().unwrap_or(this);

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::AtTarget);

    dispatch_event_to_target(activation, this, target, target, event, false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_path_survives_reparenting_and_skips_unconstructed_ancestors() {
        use crate::avm2::object::StageObject;
        use crate::display_object::MovieClip;

        let player = crate::player::PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.mutate_with_update_context(|ctx| {
            let clips: Vec<_> = (0..9)
                .map(|_| MovieClip::new(*ctx.root_swf, ctx.gc()))
                .collect();
            for (i, &clip) in clips.iter().enumerate() {
                if i < 7 {
                    clip.set_parent(ctx, Some(clips[i + 1].into()));
                }
                if i != 3 {
                    let object = StageObject::for_display_object(
                        ctx.gc(),
                        clip.into(),
                        ctx.avm2.classes().sprite,
                    );
                    clip.set_object2(ctx, object);
                }
            }
            let target: Object<'_> = clips[0].object2().unwrap().into();
            let original = event_ancestors(target);
            assert!(original.spilled());

            // Simulate a handler moving the target during capture.
            clips[0].set_parent(ctx, Some(clips[8].into()));
            let next = event_ancestors(target);
            assert!(!next.spilled());
            assert_eq!(next.len(), 1);
            assert!(Object::ptr_eq(next[0], clips[8].object2().unwrap().into()));
            let expected: Vec<Object<'_>> = [1, 2, 4, 5, 6, 7]
                .into_iter()
                .map(|i| clips[i].object2().unwrap().into())
                .collect();
            assert_eq!(original.as_slice(), expected.as_slice());
        });
    }

    #[test]
    fn dispatch_misses_do_not_create_priority_maps() {
        gc_arena::arena::rootless_mutate(|mc| {
            let list = DispatchList::new();
            for name in ["enterFrame", "frameConstructed", "click"] {
                let event = AvmString::new_utf8(mc, name);
                assert!(!list.has_event_listener(event));
                for capture in [true, false] {
                    assert_eq!(list.iter_event_handlers(event, capture, mc).count(), 0);
                }
            }
            assert!(list.0.is_empty());
        });
    }

    // Each method has its own receiver. Keeping the dispatch list rooted lets
    // the real collector drop just the methods with no strong registration.
    fn bound_handler<'gc>(context: &mut crate::context::UpdateContext<'gc>) -> FunctionObject<'gc> {
        use crate::avm2::Value;
        use crate::avm2::bytearray::ByteArrayStorage;
        use crate::avm2::object::ByteArrayObject;

        let storage = ByteArrayStorage::new(context);
        let bytes = ByteArrayObject::from_storage(context, storage);
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let name = AvmString::new_utf8(activation.gc(), "readByte");
        Value::from(bytes)
            .get_public_property(name, &mut activation)
            .unwrap()
            .as_object()
            .unwrap()
            .as_function_object()
            .unwrap()
    }

    #[test]
    fn listener_mutations_prune_collected_methods_and_preserve_snapshots() {
        use gc_arena::{DynamicRoot, Rootable};
        use ruffle_common::duration::FloatDuration;

        let player = crate::player::PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        for _ in 0..3 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        let root: DynamicRoot<Rootable![DispatchList<'_>]> =
            player.mutate_with_update_context(|context| {
                let event = AvmString::new_utf8(context.gc(), "click");
                let other = AvmString::new_utf8(context.gc(), "other");
                let first = bound_handler(context);
                let last = bound_handler(context);
                let dead = bound_handler(context);
                let mut list = DispatchList::new();
                list.add_event_listener(event, 2, first, false, false);
                list.add_event_listener(event, 2, dead, false, true);
                list.add_event_listener(event, 2, last, false, false);
                list.add_event_listener(event, 1, dead, true, true);
                list.add_event_listener(event, 0, last, true, true);
                list.add_event_listener(other, 0, dead, false, true);
                // The duplicate must not weaken the original registration.
                list.add_event_listener(event, 9, first, false, true);
                context
                    .dynamic_root
                    .stash(context.gc(), Gc::new(context.gc(), list))
            });

        player.free_unused_libraries_now();
        player.mutate_with_update_context(|context| {
            let mc = context.gc();
            let event = AvmString::new_utf8(mc, "click");
            let other = AvmString::new_utf8(mc, "other");
            let mut list = (*context.dynamic_root.fetch(&root)).clone();
            let snapshot: Vec<_> = list.iter_event_handlers(event, false, mc).collect();
            assert_eq!(snapshot.len(), 2);
            assert_eq!(list.aqw_listener_counts(event), (3, 2));
            let capture = list.iter_event_handlers(event, true, mc).next().unwrap();
            assert!(Object::ptr_eq(capture, snapshot[1]));

            // Even a duplicate add prunes the dead priority, without moving
            // the last listener or changing the order within its priority.
            let mut added = list.clone();
            added.add_event_listener(event, 9, capture, false, false);
            assert_eq!(added.aqw_listener_counts(event), (3, 0));
            let priorities = added.get_event(event).unwrap();
            assert!(priorities.keys().copied().eq([0, 2]));
            let mut handlers = added.iter_event_handlers(event, false, mc);
            assert!(Object::ptr_eq(handlers.next().unwrap(), snapshot[0]));
            assert!(Object::ptr_eq(handlers.next().unwrap(), snapshot[1]));
            assert!(handlers.next().is_none());

            // Removing during a callback affects the next dispatch only.
            list.remove_event_listener(event, snapshot[0], false);
            assert_eq!(list.aqw_listener_counts(event), (2, 0));
            assert_eq!(list.get_event(event).unwrap().len(), 2);
            for phase in [false, true] {
                let mut live = list.iter_event_handlers(event, phase, mc);
                assert!(Object::ptr_eq(live.next().unwrap(), snapshot[1]));
                assert!(live.next().is_none());
            }
            list.remove_event_listener(event, snapshot[1], false);
            assert!(list.has_event_listener(event));
            assert_eq!(list.get_event(event).unwrap().len(), 1);
            list.remove_event_listener(event, snapshot[1], true);
            assert!(list.get_event(event).is_none());

            assert_eq!(list.aqw_listener_counts(other), (0, 1));
            list.remove_event_listener(other, snapshot[0], false);
            assert!(list.0.is_empty());
        });
    }
}
