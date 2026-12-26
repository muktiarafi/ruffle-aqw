//! Special handling for AVM2 orphan objects

use crate::context::UpdateContext;
use crate::display_object::{DisplayObject, DisplayObjectWeak, TDisplayObject};
use gc_arena::{Collect, Mutation};
use std::rc::Rc;

/// The list of 'orphan' objects - these objects have no parent,
/// so we need to manually run their frames in `run_all_phases_avm2` to match
/// Flash's behavior. Clips are added to this list with `add_orphan_movie`.
/// and are removed automatically by `cleanup_dead_orphans`.
///
/// We store `DisplayObjectWeak`, since we don't want to keep these objects
/// alive if they would otherwise be garbage-collected. The movie will
/// stop ticking whenever garbage collection runs if there are no more
/// strong references around (this matches Flash's behavior).
#[derive(Collect)]
#[collect(no_drop)]
pub struct OrphanManager<'gc> {
    orphans: Rc<Vec<DisplayObjectWeak<'gc>>>,
    // The last cleanup kept only live, parentless, script-placed objects.
    // Registration, attachment, movie replacement or a failed weak upgrade
    // invalidates that fact.
    needs_cleanup: bool,
}

impl<'gc> OrphanManager<'gc> {
    fn orphans_mut(&mut self) -> &mut Vec<DisplayObjectWeak<'gc>> {
        Rc::make_mut(&mut self.orphans)
    }

    /// Adds a `MovieClip` to the orphan list. In AVM2, movies advance their
    /// frames even when they are not on a display list. Unfortunately,
    /// multiple SWFS rely on this behavior, so we need to match Flash's
    /// behavior. This should not be called manually - `movie_clip` will
    /// call it when necessary.
    pub fn add_orphan_obj(&mut self, dobj: DisplayObject<'gc>) {
        // Even a duplicate may have changed parent or placement status.
        self.needs_cleanup = true;
        // Note: comparing pointers is correct because GcWeak keeps its allocation alive,
        // so the pointers can't overlap by accident.
        if self
            .orphans
            .iter()
            .all(|d| !std::ptr::eq(d.as_ptr(), dobj.as_ptr()))
        {
            self.orphans_mut().push(dobj.downgrade());
        }
    }

    pub fn each_orphan_obj(
        context: &mut UpdateContext<'gc>,
        mut f: impl FnMut(DisplayObject<'gc>, &mut UpdateContext<'gc>),
    ) {
        // Clone the Rc before iterating over it. Any modifications must go through
        // `Rc::make_mut` in `orphan_objects_mut`, which will leave this `Rc` unmodified.
        // This ensures that any orphan additions/removals done by `f` will not affect
        // the iteration in this method.
        let orphan_objs: Rc<_> = context.orphan_manager.orphans.clone();

        for orphan in orphan_objs.iter() {
            if let Some(dobj) = valid_orphan(*orphan, context.gc()) {
                f(dobj, context);
            } else {
                // A weak reference can die between updates. Nested frames always
                // visit the list before cleanup, including during reentrant gotos.
                context.orphan_manager.needs_cleanup = true;
            }
        }
    }

    pub fn note_eligibility_change(&mut self) {
        self.needs_cleanup = true;
    }

    /// A nested goto can revisit the same list many times in one game tick.
    /// Keep both visits and the ordinary end-of-frame cleanup unconditional.
    pub fn cleanup_after_goto(&mut self, mc: &Mutation<'gc>) {
        let skip = !self.needs_cleanup && crate::display_object::settle::can_skip_orphan_cleanup();
        if skip && !crate::display_object::settle::lean_verify() {
            return;
        }
        let before = self.orphans.len();
        self.cleanup_dead_orphans(mc);
        if skip && self.orphans.len() != before {
            crate::display_object::settle::violation(
                "nested orphan cleanup",
                "the list still needed pruning",
                format!(
                    "{} of {before} entries removed",
                    before - self.orphans.len()
                ),
            );
        }
    }

    /// Called at the end of `run_all_phases_avm2` - removes any movies
    /// that have been garbage collected, or are no longer orphans
    /// (they've since acquired a parent).
    pub fn cleanup_dead_orphans(&mut self, mc: &Mutation<'gc>) {
        self.orphans_mut().retain(|d| {
            if let Some(dobj) = valid_orphan(*d, mc) {
                // All clips that become orphaned (have their parent removed, or start out with no parent)
                // get added to the orphan list. However, there's a distinction between clips
                // that are removed from a RemoveObject tag, and clips that are removed from ActionScript.
                //
                // Clips removed from a RemoveObject tag only stay on the orphan list until the end
                // of the frame - this lets them run a framescript (with 'this.parent == null')
                // before they're removed. After that, they're removed from the orphan list,
                // and will not be run in any way.
                //
                // Clips removed from ActionScript stay on the orphan list, and will be run
                // indefinitely (if there are no remaining strong references, they will eventually
                // be garbage collected).
                //
                // To detect this, we check 'placed_by_avm2_script'. This flag get set to 'true'
                // for objects constructed from ActionScript, and for objects moved around
                // in the timeline (add/remove child, swap depths) by ActionScript. A
                // RemoveObject tag will only affect objects instantiated by the timeline,
                // which have not been moved in the displaylist by ActionScript. Therefore,
                // any orphan we see that has 'placed_by_avm2_script()' should stay on the orphan
                // list, because it was not removed by a RemoveObject tag.
                dobj.placed_by_avm2_script()
            } else {
                false
            }
        });
        self.needs_cleanup = false;
    }
}

impl<'gc> Default for OrphanManager<'gc> {
    fn default() -> Self {
        Self {
            orphans: Rc::new(Vec::new()),
            needs_cleanup: false,
        }
    }
}

/// If the provided `DisplayObjectWeak` should have frames run, returns
/// Some(clip) with an upgraded `MovieClip`.
/// If this returns `None`, the entry should be removed from the orphan list.
fn valid_orphan<'gc>(
    dobj: DisplayObjectWeak<'gc>,
    mc: &Mutation<'gc>,
) -> Option<DisplayObject<'gc>> {
    dobj.upgrade(mc).filter(|dobj| dobj.parent().is_none())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display_object::MovieClip;
    use crate::player::PlayerBuilder;
    use ruffle_common::duration::FloatDuration;

    #[test]
    fn nested_cleanup_keeps_script_orphans_in_registration_order() {
        let player = PlayerBuilder::new()
            .with_movie(crate::aqw_bench::root_movie())
            .build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        player.mutate_with_update_context(|context| {
            let parent = context.stage.root_clip().unwrap();
            let movie = parent.movie();
            let first = MovieClip::new(movie, context.gc());
            let second = MovieClip::new(movie, context.gc());
            let timeline = MovieClip::new(movie, context.gc());
            first.set_placed_by_avm2_script(true);
            second.set_placed_by_avm2_script(true);
            let mc = context.gc();
            let manager = &mut *context.orphan_manager;
            manager.cleanup_dead_orphans(mc);
            let base = manager.orphans.len();
            manager.add_orphan_obj(first.into());
            manager.add_orphan_obj(second.into());
            manager.add_orphan_obj(timeline.into());
            manager.cleanup_after_goto(mc);
            assert_eq!(manager.orphans.len(), base + 2);
            manager.cleanup_after_goto(mc);
            manager.add_orphan_obj(first.into());
            assert!(manager.needs_cleanup);
            manager.cleanup_after_goto(mc);
            assert_eq!(manager.orphans.len(), base + 2);

            // A reattachment followed by cleanup and removal must put first
            // *after* second, even when the two gotos happen in the same tick.
            first.set_parent(context, Some(parent));
            context.orphan_manager.cleanup_after_goto(mc);
            assert_eq!(context.orphan_manager.orphans.len(), base + 1);
            first.set_parent(context, None);
            context.orphan_manager.cleanup_after_goto(mc);
            let remaining = &context.orphan_manager.orphans[base..];
            assert_eq!(remaining.len(), 2);
            assert_eq!(remaining[0].as_ptr(), second.as_ptr());
            assert_eq!(remaining[1].as_ptr(), first.as_ptr());

            first.replace_with_movie(context, None, false, None);
            context.orphan_manager.cleanup_after_goto(mc);
            assert_eq!(context.orphan_manager.orphans.len(), base + 1);
            assert_eq!(
                context.orphan_manager.orphans[base].as_ptr(),
                second.as_ptr()
            );
        });
    }
}
