//! AQW build: what a script drags by itself is drawn at the mouse too.
//!
//! With frame interpolation, what `startDrag` drags is drawn where the mouse has taken it by the
//! time of each picture (see `interp::Follow`). Some things in AQW are moved by a script of
//! their own instead: the party's frame, the two bars of auras and the monsters' drops
//! (`HudDrag`, with each move of the mouse) and the list of tracked quests (`QTrackerMC`, once a
//! frame). Where the mouse takes them follows from what those scripts keep: where the thing and
//! the mouse were when it was grabbed, and how far it may go.
//!
//! That is only believed if it gives, for the mouse the script saw, the place the script has put
//! the thing at. If it doesn't (a new version of the client moves it another
//! way), or can't be told, it's drawn on its way there like anything else.

use crate::avm2::Class;
use crate::avm2::activation::Activation;
use crate::avm2::function::FunctionArgs;
use crate::avm2::hidden_lists::Role;
use crate::avm2::object::{Object, TObject};
use crate::avm2::property::Property;
use crate::avm2::value::Value;
use crate::context::UpdateContext;
use crate::display_object::{DisplayObject, TDisplayObject};
use crate::events::MouseButton;
use crate::prelude::*;
use crate::string::AvmString;
use gc_arena::{Collect, Mutation};
use std::cell::Cell;

/// The classes that drag, each with the method that moves the thing.
const HUD: (&[u8], &[u8]) = (b"HudDrag", b"onMove");
const QUESTS: (&[u8], &[u8]) = (b"QTrackerMC", b"onMoveEnterFrame");

/// How far to the right and down things may be put, as the scripts have it (`HudDrag` keeps the
/// second one itself).
const RIGHT: f64 = 960.0;
const QUESTS_BOTTOM: f64 = 500.0;

#[derive(Collect, Default)]
#[collect(no_drop)]
pub struct HandDrags<'gc>(Option<HandDrag<'gc>>);

#[derive(Collect)]
#[collect(no_drop)]
struct HandDrag<'gc> {
    /// Whose script it is: a `HudDrag`, or the list of quests itself.
    by: Object<'gc>,
    /// The script moved it since `settle` looked last.
    moved: bool,
    path: Option<Path<'gc>>,
    /// It has been drawn at the mouse (only with frame interpolation).
    #[collect(require_static)]
    drawn: Cell<bool>,
}

/// Where the mouse takes something.
#[derive(Collect)]
#[collect(no_drop)]
struct Path<'gc> {
    object: DisplayObject<'gc>,
    /// The panel behind it, which the script draws anew each time, and the text in that.
    backdrop: Option<DisplayObject<'gc>>,
    caption: Option<DisplayObject<'gc>>,
    #[collect(require_static)]
    x: Axis,
    #[collect(require_static)]
    y: Axis,
    /// Where the script last put it.
    #[collect(require_static)]
    placed: Point<Twips>,
}

#[derive(Clone, Copy, Debug)]
struct Axis {
    /// Where it was when it was grabbed, and where the mouse was (on the stage).
    from: f64,
    mouse: f64,
    /// Only whole pixels.
    whole: bool,
    least: f64,
    most: f64,
}

impl Axis {
    fn at(&self, mouse: Twips) -> Twips {
        let mut to = self.from + (mouse.to_pixels() - self.mouse);
        if self.whole {
            to = (to + 0.5).floor();
        }
        Twips::from_pixels(to.min(self.most).max(self.least))
    }

    /// Whether the script put it at `placed` for the mouse at `mouse`. What a script hears of
    /// the mouse went through the matrices of what is below it, and may be rounded otherwise.
    fn explains(&self, mouse: Twips, placed: Twips) -> bool {
        let slack = Twips::new(2);
        (self.at(mouse - slack)..=self.at(mouse + slack)).contains(&placed)
    }
}

impl<'gc> Path<'gc> {
    fn at(&self, mouse: Point<Twips>) -> Point<Twips> {
        Point::new(self.x.at(mouse.x), self.y.at(mouse.y))
    }

    fn explains(&self, mouse: Point<Twips>) -> bool {
        self.x.explains(mouse.x, self.placed.x) && self.y.explains(mouse.y, self.placed.y)
    }

    /// Whether it's still where the script put it.
    fn is_there(&self) -> bool {
        self.placed == place_of(self.object)
    }
}

fn place_of(object: DisplayObject<'_>) -> Point<Twips> {
    Point::new(object.x(), object.y())
}

/// Marks the methods that move things, when their class's traits are loaded.
pub fn mark(class: Class<'_>) {
    let name = class.name().local_name();
    let Some((_, mover)) = [HUD, QUESTS].into_iter().find(|(of, _)| *name == **of) else {
        return;
    };
    for of_class in class.traits() {
        if let Some(method) = of_class.as_method()
            && *of_class.name().local_name() == *mover
        {
            method.set_list_role(Role::Drags);
        }
    }
}

/// Before `by`'s script moves what it drags.
pub fn before_move<'gc>(activation: &mut Activation<'_, 'gc>, by: Value<'gc>) {
    let Some(by) = by.as_object() else {
        return;
    };
    let drags = &mut activation.avm2().hand_drags.0;
    match drags {
        Some(drag) if Object::ptr_eq(drag.by, by) => drag.moved = true,
        _ => {
            *drags = Some(HandDrag {
                by,
                moved: true,
                path: None,
                drawn: Cell::new(false),
            })
        }
    }
}

/// After scripts ran: where the mouse takes what one of them drags from here, if any does.
pub fn settle(context: &mut UpdateContext<'_>) {
    let Some(drag) = &mut context.avm2.hand_drags.0 else {
        return;
    };
    if !context.input.is_mouse_down(MouseButton::Left) {
        // Let go of. The list of quests hears of the mouse once a frame, and stays where it was
        // at the last one; by now it was drawn further on, so there it stays. (What has a
        // backdrop hears of each move.)
        let drag = context
            .avm2
            .hand_drags
            .0
            .take()
            .filter(|drag| drag.drawn.get());
        let path = drag.and_then(|drag| drag.path);
        if let Some(path) = path.filter(|path| path.is_there() && path.backdrop.is_none()) {
            let to = path.at(*context.mouse_position);
            if to != path.placed {
                path.object.set_x(to.x);
                path.object.set_y(to.y);
            }
        }
        return;
    }
    let by = drag.by;
    if !std::mem::take(&mut drag.moved) {
        return;
    }
    // (Scripts see the mouse at whole pixels of the window.)
    let mouse = context.stage.local_mouse_position(context);
    let mut activation = Activation::from_nothing(context);
    let path = if *by.instance_class().name().local_name() == *HUD.0 {
        hud(&mut activation, by)
    } else {
        quests(&mut activation, by)
    };
    let path = path.filter(|path| path.explains(mouse));
    if let Some(drag) = &mut activation.avm2().hand_drags.0 {
        drag.path = path;
    }
}

fn hud<'gc>(activation: &mut Activation<'_, 'gc>, by: Object<'gc>) -> Option<Path<'gc>> {
    let mc = activation.gc();
    let number = |name: &[u8]| slot(mc, by, name)?.try_as_f64();
    let display = |name: &[u8]| slot(mc, by, name)?.as_object()?.as_display_object();
    // (It listens to the mouse, and it has been moved far enough to count as dragged.)
    slot(mc, by, b"st")?.as_object()?;
    let Value::Bool(true) = slot(mc, by, b"dragging")? else {
        return None;
    };
    let object = display(b"t")?;
    let bounds = by
        .vtable()
        .resolved_traits(mc)
        .iter()
        .find_map(|(name, _, property)| match property.get() {
            Property::Method { disp_id } if *name == *b"bounds" => Some(disp_id),
            _ => None,
        })?;
    // (What it asks itself before it keeps the thing on the stage.)
    let bounds = Value::from(by)
        .call_method_with_args(bounds, FunctionArgs::empty(), activation)
        .ok()?;
    bounds.as_object()?;
    let mut side = |name: &'static [u8]| {
        let name = AvmString::new_ascii_static(activation.gc(), name);
        bounds
            .get_public_property(name, activation)
            .ok()?
            .try_as_f64()
    };
    let (left, top, wide, high) = (side(b"x")?, side(b"y")?, side(b"width")?, side(b"height")?);
    if wide <= 0.0 || high <= 0.0 {
        return None;
    }
    let placed = place_of(object);
    let axis = |from, mouse, at: Twips, start: f64, end: f64, limit: f64| Axis {
        from,
        mouse,
        whole: true,
        least: at.to_pixels() - start,
        most: limit - (end - at.to_pixels()),
    };
    Some(Path {
        object,
        backdrop: display(b"bd"),
        caption: display(b"cap"),
        x: axis(
            number(b"ox")?,
            number(b"sx")?,
            placed.x,
            left,
            left + wide,
            RIGHT,
        ),
        y: axis(
            number(b"oy")?,
            number(b"sy")?,
            placed.y,
            top,
            top + high,
            number(b"maxY")?,
        ),
        placed,
    })
}

fn quests<'gc>(activation: &mut Activation<'_, 'gc>, by: Object<'gc>) -> Option<Path<'gc>> {
    let mc = activation.gc();
    let object = by.as_display_object()?;
    let background = slot(mc, by, b"bg")?.as_object()?.as_display_object()?;
    let kept = slot(mc, by, b"drag")?;
    kept.as_object()?;
    let mut number = |name: &'static [u8]| {
        let name = AvmString::new_ascii_static(activation.gc(), name);
        kept.get_public_property(name, activation)
            .ok()?
            .try_as_f64()
    };
    let axis = |from, mouse, most| Axis {
        from,
        mouse,
        whole: false,
        least: 0.0,
        most,
    };
    Some(Path {
        object,
        backdrop: None,
        caption: None,
        x: axis(number(b"ox")?, number(b"mox")?, RIGHT - background.width()),
        y: axis(
            number(b"oy")?,
            number(b"moy")?,
            QUESTS_BOTTOM - background.height(),
        ),
        placed: place_of(object),
    })
}

/// What `object` has in the variable `name`, whoever may see that.
fn slot<'gc>(mc: &Mutation<'gc>, object: Object<'gc>, name: &[u8]) -> Option<Value<'gc>> {
    let mut traits = object.vtable().resolved_traits(mc).iter();
    let (_, _, property) = traits.find(|(local, _, _)| **local == *name)?;
    match property.get() {
        Property::Slot { slot_id } | Property::ConstSlot { slot_id } => {
            Some(object.get_slot(slot_id))
        }
        _ => None,
    }
}

/// Something a script drags, and where it's to be drawn (see `interp::Follow`).
pub type Drawn<'gc> = (DisplayObject<'gc>, Option<(Twips, Twips)>);

impl<'gc> HandDrags<'gc> {
    /// What a script drags right now, with the mouse at `mouse`.
    pub fn at_mouse(&self, mouse: Point<Twips>) -> smallvec::SmallVec<[Drawn<'gc>; 3]> {
        let mut drawn = smallvec::SmallVec::new();
        let Some(drag) = &self.0 else {
            return drawn;
        };
        let Some(path) = drag.path.as_ref().filter(|path| path.is_there()) else {
            return drawn;
        };
        drag.drawn.set(true);
        let to = path.at(mouse);
        drawn.push((path.object, Some((to.x, to.y))));
        if let Some(backdrop) = path.backdrop {
            let far = to - path.placed;
            let at = place_of(backdrop);
            drawn.push((backdrop, Some((at.x + far.dx, at.y + far.dy))));
            drawn.extend(path.caption.map(|caption| (caption, None)));
        }
        drawn
    }
}

#[cfg(test)]
mod tests {
    use super::Axis;
    use swf::Twips;

    #[test]
    fn it_goes_where_the_script_would_put_it() {
        let px = Twips::from_pixels;
        let mut axis = Axis {
            from: 100.0,
            mouse: 40.25,
            whole: true,
            least: -5.0,
            most: 700.5,
        };
        assert_eq!(axis.at(px(40.25)), px(100.0));
        assert_eq!(axis.at(px(45.7)), px(105.0));
        assert_eq!(axis.at(px(45.75)), px(106.0));
        // (As `Math.round`: a half goes up, below zero too.)
        axis.from = 0.0;
        assert_eq!(axis.at(px(37.75)), px(-2.0));
        // As far as it may go.
        assert_eq!(axis.at(px(-300.0)), px(-5.0));
        assert_eq!(axis.at(px(3000.0)), px(700.5));
        axis.whole = false;
        assert_eq!(axis.at(px(41.5)), px(1.25));
        // What the script did is explained by the mouse, but for how that is rounded.
        axis.most = 700.5;
        assert!(axis.explains(px(41.5), px(1.25)));
        assert!(axis.explains(px(41.5), px(1.35)));
        assert!(!axis.explains(px(41.5), px(1.45)));
        axis.whole = true;
        assert!(axis.explains(px(40.7), px(0.0)) && axis.explains(px(40.7), px(1.0)));
        assert!(!axis.explains(px(41.0), px(0.0)) && axis.explains(px(41.0), px(1.0)));
        axis.whole = false;
        // Too big for the stage: the near side counts.
        axis.most = -40.0;
        assert_eq!(axis.at(px(41.5)), px(-5.0));
    }
}
