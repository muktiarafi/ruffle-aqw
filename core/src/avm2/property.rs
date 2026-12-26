//! Property data structures

use crate::avm2::Activation;
use crate::avm2::Domain;
use crate::avm2::Error;
use crate::avm2::Multiname;
use crate::avm2::Value;
use crate::string::{AvmString, StringContext};
use gc_arena::{Collect, Gc};
use ruffle_macros::istr;

use super::class::Class;

#[derive(Debug, Collect, Clone, Copy, PartialEq, Eq)]
#[collect(no_drop)]
pub enum Property {
    Virtual {
        get: Option<usize>,
        set: Option<usize>,
    },
    Method {
        disp_id: usize,
    },
    Slot {
        slot_id: usize,
    },
    ConstSlot {
        slot_id: usize,
    },
}

/// AQW build: a `Property` as a vtable keeps it: in 8 bytes instead of 32.
///
/// Vtables hold one for every name of every class, and AQW keeps the classes of all the files
/// of a session: their tables were a tenth of what a kept file costs. (Smaller tables are also
/// quicker to look things up in.)
#[derive(Collect, Clone, Copy, PartialEq, Eq)]
#[collect(require_static)]
pub struct KeptProperty(u32, u32);

impl KeptProperty {
    /// What the top two bits of the first number say it is; the rest are ids (of `Virtual`,
    /// one more than the id, 0 for none).
    const SHIFT: u32 = 30;
    const VIRTUAL: u32 = 0;
    const METHOD: u32 = 1;
    const SLOT: u32 = 2;
    const CONST_SLOT: u32 = 3;

    pub fn get(self) -> Property {
        let id = (self.0 & ((1 << Self::SHIFT) - 1)) as usize;
        match self.0 >> Self::SHIFT {
            Self::VIRTUAL => Property::Virtual {
                get: id.checked_sub(1),
                set: (self.1 as usize).checked_sub(1),
            },
            Self::METHOD => Property::Method { disp_id: id },
            Self::SLOT => Property::Slot { slot_id: id },
            _ => Property::ConstSlot { slot_id: id },
        }
    }
}

impl From<Property> for KeptProperty {
    fn from(property: Property) -> Self {
        let pack = |kind: u32, id: usize| {
            // (An id is an index into a table held in memory.)
            assert!(id < (1 << Self::SHIFT), "too many properties");
            (kind << Self::SHIFT) | id as u32
        };
        let or_none = |id: Option<usize>| id.map_or(0, |id| id + 1);
        match property {
            Property::Virtual { get, set } => {
                Self(pack(Self::VIRTUAL, or_none(get)), pack(0, or_none(set)))
            }
            Property::Method { disp_id } => Self(pack(Self::METHOD, disp_id), 0),
            Property::Slot { slot_id } => Self(pack(Self::SLOT, slot_id), 0),
            Property::ConstSlot { slot_id } => Self(pack(Self::CONST_SLOT, slot_id), 0),
        }
    }
}

#[test]
fn kept_properties_are_the_same() {
    let ids = [0, 1, 77, (1 << 30) - 2];
    let mut all = Vec::new();
    for id in ids {
        all.push(Property::Method { disp_id: id });
        all.push(Property::Slot { slot_id: id });
        all.push(Property::ConstSlot { slot_id: id });
        for other in ids {
            for (get, set) in [
                (Some(id), Some(other)),
                (Some(id), None),
                (None, Some(other)),
                (None, None),
            ] {
                all.push(Property::Virtual { get, set });
            }
        }
    }
    for property in all {
        assert_eq!(KeptProperty::from(property).get(), property);
    }
}

/// The type of a `Slot`/`ConstSlot` property, represented
/// as a lazily-resolved class. This also implements the
/// property-specific coercion logic applied when setting
/// or initializing a property.
///
/// The class resolution needs to be lazy, since we can have
/// a cycle of property type references between classes
/// (e.g. Class1 has `var prop1:Class2`, and Class2
/// has `var prop2:Class1`).
///
/// Additionally, property class resolution uses special
/// logic, different from normal "runtime" class resolution,
/// that allows private types to be referenced.
#[derive(Collect, Clone, Copy)]
#[collect(no_drop)]
pub enum PropertyClass<'gc> {
    /// The type `*`. This allows `Value::Undefined`, so it needs to
    /// be distinguished from the `Object` class
    Any,
    Class(Class<'gc>),
    Name(Gc<'gc, Multiname<'gc>>, Domain<'gc>),
}

impl<'gc> PropertyClass<'gc> {
    pub fn name(name: Option<Gc<'gc, Multiname<'gc>>>, domain: Domain<'gc>) -> Self {
        if let Some(name) = name {
            PropertyClass::Name(name, domain)
        } else {
            PropertyClass::Any
        }
    }

    /// Returns `value` coerced to the type of this `PropertyClass`.
    /// The bool is `true` if this `PropertyClass` was just modified
    /// to cache a class resolution, and `false` if it was not modified.
    pub fn coerce(
        &mut self,
        activation: &mut Activation<'_, 'gc>,
        value: Value<'gc>,
    ) -> Result<(Value<'gc>, bool), Error<'gc>> {
        let (class, changed) = match self {
            PropertyClass::Class(class) => (Some(*class), false),
            PropertyClass::Name(name, domain) => {
                // Note - we look up the class in the domain by name, which allows us to look up private classes.
                // This also has the advantage of letting us coerce to a class while the `ClassObject`
                // is still being constructed (since the `Class` will already exist in the domain).
                if let Some(class) = domain.get_class(activation.context, name) {
                    *self = PropertyClass::Class(class);
                    (Some(class), true)
                } else {
                    return Err(
                        format!("Could not resolve class {name:?} for property coercion").into(),
                    );
                }
            }
            PropertyClass::Any => (None, false),
        };

        if let Some(class) = class {
            Ok((value.coerce_to_type(activation, class)?, changed))
        } else {
            // We have a type of '*' ("any"), so don't
            // perform any coercions
            Ok((value, changed))
        }
    }

    pub fn get_class(
        &mut self,
        activation: &mut Activation<'_, 'gc>,
    ) -> Result<Option<Class<'gc>>, Error<'gc>> {
        match self {
            PropertyClass::Class(class) => Ok(Some(*class)),
            PropertyClass::Name(name, domain) => {
                if let Some(class) = domain.get_class(activation.context, name) {
                    *self = PropertyClass::Class(class);
                    Ok(Some(class))
                } else {
                    Err(
                        format!("Could not resolve class {name:?} for property class lookup")
                            .into(),
                    )
                }
            }
            PropertyClass::Any => Ok(None),
        }
    }

    pub fn get_name(&self, context: &mut StringContext<'gc>) -> AvmString<'gc> {
        match self {
            PropertyClass::Class(class) => class.name().to_qualified_name(context.gc()),
            PropertyClass::Name(name, _) => name.to_qualified_name_or_star(context),
            PropertyClass::Any => istr!(context, "*"),
        }
    }

    pub fn get_local_name(&self) -> Option<AvmString<'gc>> {
        match self {
            PropertyClass::Class(class) => Some(class.name().local_name()),
            PropertyClass::Name(name, _) => name.local_name(),
            PropertyClass::Any => None,
        }
    }
}

impl Property {
    pub fn new_method(disp_id: usize) -> Self {
        Property::Method { disp_id }
    }

    pub fn new_getter(disp_id: usize) -> Self {
        Property::Virtual {
            get: Some(disp_id),
            set: None,
        }
    }

    pub fn new_setter(disp_id: usize) -> Self {
        Property::Virtual {
            get: None,
            set: Some(disp_id),
        }
    }

    pub fn new_slot(slot_id: usize) -> Self {
        Property::Slot { slot_id }
    }

    pub fn new_const_slot(slot_id: usize) -> Self {
        Property::ConstSlot { slot_id }
    }
}
