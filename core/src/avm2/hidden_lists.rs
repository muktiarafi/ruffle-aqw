//! AQW build: a list nobody sees isn't made again for every click.
//!
//! The windows of AQW's shop hold a second list that is hidden most of the time: the items the
//! player owns, to pick what an enhancement goes on. A click on an item of the shop reaches it
//! as well (the event `listItemASel`), and it throws all its entries away and makes them anew,
//! about eleven display objects for each item owned: 20 to 60 ms in which the game stands
//! still, for something that can't be seen.
//!
//! Now a hidden list keeps the event instead. It gets it the moment it can be seen again, or
//! before anything else calls one of its methods (the rest of the game reaches it in no other
//! way), so whoever asks finds the list as it would have been. A click that comes while one is
//! kept replaces it: the list starts over with each. After something was bought or sold comes
//! `refreshItems`, which makes the entries again too; it is kept behind the click.
//!
//! `RUFFLE_EAGER_LISTS` (a file `eager-lists` next to the player): as before.

use crate::avm2::activation::Activation;
use crate::avm2::error::Error;
use crate::avm2::function::FunctionArgs;
use crate::avm2::method::Method;
use crate::avm2::object::{Object, WeakObject};
use crate::avm2::value::Value;
use crate::avm2::{Avm2, Class};
use crate::display_object::TDisplayObject;
use crate::string::AvmString;
use gc_arena::Collect;

/// The class of these lists.
const LIST: &[u8] = b"LPFFrameListViewTabbed";
/// The event they start over with.
const CLICKED: &[u8] = b"listItemASel";
/// The event they draw their items again with.
const REFRESHED: &[u8] = b"refreshItems";
/// The event that means nothing to them. Hiding the panel they are in sends it, and each click
/// hides that panel, hidden or not.
const CLEARED: &[u8] = b"clearState";
/// What such an event may change of a list for good: one without a setting that the kept one
/// has doesn't replace it.
const SETTINGS: [&[u8]; 8] = [
    b"tabStates",
    b"filterMap",
    b"sortOrder",
    b"eventTypes",
    b"filter",
    b"itemEventType",
    b"tabEventType",
    b"sName",
];

/// What a method is to this module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Role {
    /// Not a list's.
    #[default]
    None,
    Notify,
    Close,
    Other,
    /// Nothing to do with lists: it moves something as the mouse goes (see `hand_drags`).
    Drags,
}

#[derive(Collect, Default)]
#[collect(no_drop)]
pub struct HiddenLists<'gc> {
    kept: Vec<Kept<'gc>>,
    /// A list is getting its events.
    delivering: bool,
}

/// The events a list has yet to get, in this order.
#[derive(Collect)]
#[collect(no_drop)]
struct Kept<'gc> {
    list: WeakObject<'gc>,
    click: Object<'gc>,
    refresh: Option<Object<'gc>>,
}

#[cfg(test)]
impl HiddenLists<'_> {
    pub fn waiting(&self) -> usize {
        self.kept.len()
    }
}

/// Marks the methods of the lists' class, when its traits are loaded.
pub fn mark(class: Class<'_>) {
    static EAGER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *class.name().local_name() != *LIST
        || *EAGER.get_or_init(|| std::env::var_os("RUFFLE_EAGER_LISTS").is_some())
    {
        return;
    }
    for of_class in class.traits() {
        if let Some(method) = of_class.as_method() {
            let name = of_class.name().local_name();
            method.set_list_role(if *name == *b"notify" {
                Role::Notify
            } else if *name == *b"fClose" {
                Role::Close
            } else {
                Role::Other
            });
        }
    }
}

/// Before `method` (of a list) is called on `receiver`. Returns whether that is put off.
#[cold]
pub fn before_call<'gc>(
    activation: &mut Activation<'_, 'gc>,
    method: Method<'gc>,
    receiver: Value<'gc>,
    arguments: FunctionArgs<'_, 'gc>,
) -> Result<bool, Error<'gc>> {
    let role = method.list_role();
    if role == Role::Drags {
        crate::avm2::hand_drags::before_move(activation, receiver);
        return Ok(false);
    }
    let Some(list) = receiver.as_object() else {
        return Ok(false);
    };
    if role == Role::Close {
        take(activation, list);
        return Ok(false);
    }
    if role == Role::Notify
        && !activation.avm2().hidden_lists.delivering
        && is_hidden(list)
        && let Some(event) = arguments
            .to_slice()
            .first()
            .and_then(|event| event.as_object())
    {
        let kind = kind_of(activation, event)?;
        if is(kind, CLICKED) {
            if let Some(kept) = take(activation, list)
                && !replaces(activation, event, kept.click)
            {
                deliver(activation, list, kept);
            }
            let mc = activation.gc();
            let lists = &mut activation.avm2().hidden_lists.kept;
            lists.retain(|kept| kept.list.upgrade(mc).is_some());
            lists.push(Kept {
                list: list.downgrade(),
                click: event,
                refresh: None,
            });
            return Ok(true);
        }
        if is(kind, REFRESHED)
            && let Some(at) = position(activation, list)
        {
            activation.avm2().hidden_lists.kept[at].refresh = Some(event);
            return Ok(true);
        }
        if is(kind, CLEARED) {
            return Ok(false);
        }
    }
    if let Some(kept) = take(activation, list) {
        deliver(activation, list, kept);
    }
    Ok(false)
}

/// Something was made visible: the lists that can be seen now get their events.
pub fn something_shown(activation: &mut Activation<'_, '_>) {
    if activation.avm2().hidden_lists.kept.is_empty() {
        return;
    }
    let mc = activation.gc();
    let seen: Vec<_> = activation
        .avm2()
        .hidden_lists
        .kept
        .iter()
        .filter_map(|kept| kept.list.upgrade(mc))
        .filter(|list| !is_hidden(*list))
        .collect();
    for list in seen {
        if let Some(kept) = take(activation, list) {
            deliver(activation, list, kept);
        }
    }
}

/// Whether the list, or something it is in, is invisible.
fn is_hidden(list: Object<'_>) -> bool {
    let mut object = list.as_display_object();
    while let Some(here) = object {
        if !here.visible() {
            return true;
        }
        object = here.parent();
    }
    false
}

fn kind_of<'gc>(
    activation: &mut Activation<'_, 'gc>,
    event: Object<'gc>,
) -> Result<Value<'gc>, Error<'gc>> {
    let name = AvmString::new_ascii_static(activation.gc(), b"eventType");
    Value::from(event).get_public_property(name, activation)
}

fn is(kind: Value<'_>, name: &[u8]) -> bool {
    matches!(kind, Value::String(kind) if *kind == *name)
}

/// Whether `event` leaves nothing behind of what `kept` would have set.
fn replaces<'gc>(
    activation: &mut Activation<'_, 'gc>,
    event: Object<'gc>,
    kept: Object<'gc>,
) -> bool {
    SETTINGS.iter().all(|setting| {
        let name = AvmString::new_ascii_static(activation.gc(), setting);
        !Value::from(kept).has_public_property(name, activation)
            || Value::from(event).has_public_property(name, activation)
    })
}

fn position<'gc>(activation: &mut Activation<'_, 'gc>, list: Object<'gc>) -> Option<usize> {
    let mc = activation.gc();
    let kept = &activation.avm2().hidden_lists.kept;
    kept.iter()
        .position(|kept| (kept.list.upgrade(mc)).is_some_and(|other| Object::ptr_eq(other, list)))
}

/// Takes what `list` has yet to get.
fn take<'gc>(activation: &mut Activation<'_, 'gc>, list: Object<'gc>) -> Option<Kept<'gc>> {
    let at = position(activation, list)?;
    Some(activation.avm2().hidden_lists.kept.remove(at))
}

/// Gives `list` what it has yet to get. An error of the list's is only logged: whoever comes now
/// has nothing to do with it, and the click it belongs to is over.
fn deliver<'gc>(activation: &mut Activation<'_, 'gc>, list: Object<'gc>, kept: Kept<'gc>) {
    let name = AvmString::new_ascii_static(activation.gc(), b"notify");
    let was = std::mem::replace(&mut activation.avm2().hidden_lists.delivering, true);
    for event in std::iter::once(kept.click).chain(kept.refresh) {
        let arguments = [event.into()];
        let arguments = FunctionArgs::from_slice(&arguments);
        if let Err(error) = Value::from(list).call_public_property(name, arguments, activation) {
            Avm2::uncaught_error(
                activation,
                None,
                error,
                "Error in a list that was told late",
            );
        }
    }
    activation.avm2().hidden_lists.delivering = was;
}
