//! AQW build, for tests: the game client's own shop window, opened with made-up items. The
//! client itself is never put on the stage, there is no server and no account. Used by the
//! benchmarks (`aqw_bench`) and, with the feature `aqw_shop`, by the exporter's `mugsweep`
//! (`--shop`), which draws it.

use crate::avm2::bytearray::ByteArrayStorage;
use crate::avm2::object::ByteArrayObject;
use crate::avm2::{Activation, FunctionArgs, Value};
use crate::display_object::TDisplayObject;
use crate::string::AvmString;
use ruffle_common::duration::FloatDuration;

pub fn name<'gc>(activation: &mut Activation<'_, 'gc>, text: &str) -> AvmString<'gc> {
    AvmString::new_utf8(activation.gc(), text)
}
pub fn call<'gc>(
    activation: &mut Activation<'_, 'gc>,
    object: Value<'gc>,
    method: &str,
    args: &[Value<'gc>],
) -> Result<Value<'gc>, String> {
    let method_name = name(activation, method);
    object
        .call_public_property(method_name, FunctionArgs::from_slice(args), activation)
        .map_err(|e| format!("{method}: {}", e.to_string(activation)))
}
pub fn get<'gc>(
    activation: &mut Activation<'_, 'gc>,
    object: Value<'gc>,
    property: &str,
) -> Result<Value<'gc>, String> {
    let property_name = name(activation, property);
    object
        .get_public_property(property_name, activation)
        .map_err(|e| format!("{property}: {e:?}"))
}
pub fn set<'gc>(
    activation: &mut Activation<'_, 'gc>,
    object: Value<'gc>,
    property: &str,
    value: Value<'gc>,
) -> Result<(), String> {
    let property_name = name(activation, property);
    object
        .set_public_property(property_name, value, activation)
        .map_err(|e| format!("{property}: {e:?}"))
}
pub fn stage<'gc>(activation: &Activation<'_, 'gc>) -> Value<'gc> {
    Value::from(activation.context.stage.object2().expect("an AS3 stage"))
}

/// Loads the client's file: never put on the stage, only its classes are wanted.
pub fn load_client(player: &mut crate::Player, bytes: Vec<u8>) {
    player.update(|context| {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let loader_class = activation.avm2().classes().loader;
        let loader = loader_class
            .construct(&mut activation, &[])
            .expect("a Loader");
        let storage = ByteArrayStorage::from_vec(activation.context, bytes);
        let byte_array = ByteArrayObject::from_storage(activation.context, storage);
        let own = activation.context.avm2.stage_domain();
        let own: Value<'_> =
            crate::avm2::object::DomainObject::from_domain(&mut activation, own).into();
        let class_name = name(&mut activation, "flash.system.LoaderContext");
        let class = call(&mut activation, own, "getDefinition", &[class_name.into()]).unwrap();
        let context_object = class
            .construct(
                &mut activation,
                FunctionArgs::from_slice(&[false.into(), own]),
            )
            .expect("a LoaderContext");
        call(
            &mut activation,
            loader,
            "loadBytes",
            &[byte_array.into(), context_object],
        )
        .expect("loadBytes");
    });
    for _ in 0..40 {
        player.tick(FloatDuration::from_millis(1000.0 / 24.0));
    }
}

/// Every object of the class `class_name` from `object` down.
pub fn all_of_class<'gc>(
    object: crate::display_object::DisplayObject<'gc>,
    class_name: &str,
    found: &mut Vec<Value<'gc>>,
) {
    use crate::avm2::object::TObject;
    use crate::display_object::{TDisplayObject, TDisplayObjectContainer};
    if let Some(object2) = object.object2()
        && object2.instance_class().name().local_name().to_string() == class_name
    {
        found.push(Value::from(object2));
    }
    if let Some(container) = object.as_container() {
        for child in container.iter_render_list() {
            all_of_class(child, class_name, found);
        }
    }
}

/// The shop's window is dragged from now on, as the client's other windows can be, or let go of.
pub fn drag_shop(player: &mut crate::Player, on: bool) {
    let done = player.update(|context| -> Result<(), String> {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let activation = &mut activation;
        let stage = stage(activation);
        let class_name = name(activation, "LPFLayoutInvShopEnh");
        let own: Value<'_> =
            crate::avm2::object::DomainObject::from_domain(activation, domain).into();
        call(activation, own, "getDefinition", &[class_name.into()])?;
        let windows = get(activation, stage, "numChildren")?.as_i32();
        let window = call(activation, stage, "getChildAt", &[(windows - 1).into()])?;
        call(
            activation,
            window,
            if on { "startDrag" } else { "stopDrag" },
            &[],
        )?;
        Ok(())
    });
    done.expect("the shop window");
}

/// Puts something on the stage (at 380, 20, over all else) that a script of the client's drags by
/// itself: `quests`, the list of tracked quests; `hud`, a panel with a backdrop, like the party's
/// frame. The client must have been loaded (`open_shop`).
pub fn open_panel(player: &mut crate::Player, which: &str) {
    let done = player.update(|context| -> Result<(), String> {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let activation = &mut activation;
        let own: Value<'_> =
            crate::avm2::object::DomainObject::from_domain(activation, domain).into();
        macro_rules! new {
            ($class:expr $(, $arg:expr)*) => {{
                let class_name = name(activation, $class);
                let class = call(activation, own, "getDefinition", &[class_name.into()])?;
                let args: Vec<Value<'_>> = vec![$($arg),*];
                class
                    .construct(activation, FunctionArgs::from_slice(&args))
                    .map_err(|e| format!("{}: {}", $class, e.to_string(activation)))?
            }};
        }
        let stage = stage(activation);
        let root = call(activation, stage, "getChildAt", &[0.into()])?;
        let class_name = name(activation, "trace");
        let nothing = call(activation, own, "getDefinition", &[class_name.into()])?;
        let kept = new!("Object");
        let preference = new!("Object");
        set(activation, preference, "data", kept)?;
        set(activation, preference, "flush", nothing)?;
        set(activation, root, "litePreference", preference)?;
        let panel = if which == "quests" {
            new!("QTrackerMC")
        } else {
            let panel = new!("flash.display.Sprite");
            let graphics = get(activation, panel, "graphics")?;
            for i in 0..12 {
                let colour = 0x203040 + i * 0x0a1406;
                call(activation, graphics, "beginFill", &[colour.into()])?;
                let (x, y) = (i % 4 * 45, i / 4 * 30);
                let place = [x.into(), y.into(), (40 + i).into(), (22 + i % 3 * 3).into()];
                call(activation, graphics, "drawRect", &place)?;
                call(activation, graphics, "endFill", &[])?;
                let text = new!("flash.text.TextField");
                let words = name(activation, &format!("Hero {i}"));
                set(activation, text, "text", words.into())?;
                set(activation, text, "x", x.into())?;
                set(activation, text, "y", y.into())?;
                set(activation, text, "width", 44.into())?;
                set(activation, text, "height", 20.into())?;
                call(activation, panel, "addChild", &[text])?;
            }
            panel
        };
        call(activation, stage, "addChild", &[panel])?;
        set(activation, panel, "x", 380.into())?;
        set(activation, panel, "y", 20.into())?;
        set(activation, panel, "visible", true.into())?;
        if which != "quests" {
            let options = new!("Object");
            let caption = name(activation, "YOUR PARTY");
            set(activation, options, "caption", caption.into())?;
            set(activation, options, "backdrop", true.into())?;
            let key = name(activation, "posParty");
            let drag = new!("liteAssets.draw.HudDrag", panel, root, key.into(), options);
            set(activation, root, "partyDrag", drag)?;
        }
        Ok(())
    });
    done.expect("the panel");
}

/// Opens the shop: `client` is the client's .swf, `assets` its artwork file, with the icons;
/// `items` in the shop and `owned` ones in the character's inventory.
pub fn open_shop(
    player: &mut crate::Player,
    client: Vec<u8>,
    assets: Option<Vec<u8>>,
    items: usize,
    owned: usize,
) {
    let playing = player.is_playing();
    player.set_is_playing(true);
    if let Some(assets) = assets {
        load_client(player, assets);
    }
    load_client(player, client);
    player.set_is_playing(playing);

    let made = player.update(|context| -> Result<(), String> {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let activation = &mut activation;
        let own: Value<'_> = crate::avm2::object::DomainObject::from_domain(activation, domain).into();
        macro_rules! class {
            ($name:expr) => {{
                let class_name = name(activation, $name);
                call(activation, own, "getDefinition", &[class_name.into()])?
            }};
        }
        macro_rules! new {
            ($class:expr) => {{
                let class = class!($class);
                class
                    .construct(activation, FunctionArgs::from_slice(&[]))
                    .map_err(|e| format!("{}: {}", $class, e.to_string(activation)))?
            }};
        }
        macro_rules! object {
            ($($key:ident : $value:expr),* $(,)?) => {{
                let object = new!("Object");
                $(let value: Value<'_> = $value; set(activation, object, stringify!($key), value)?;)*
                object
            }};
        }
        macro_rules! text {
            ($text:expr) => {{
                let text: Value<'_> = name(activation, $text).into();
                text
            }};
        }
        // A function that takes anything and answers nothing (read as "no").
        let nothing = class!("trace");
        let lookup = class!("flash.utils.getDefinitionByName");
        // The item's description: the client's own makes this kind of text.
        let description = new!("flash.text.TextField");
        let html = text!(
            "<font size='12'><b>Frozen Dark Knight Armet of the Northern Wastes</b></font><br><font size='11' color='#CC0000'>Requires completion of quest \"The Last Frost\".</font><br><font color='#00CCFF'><b>Helm, Level 60<br>Epic Rarity</b></font><br><font size='10' color='#FFFFFF'>A helm worn by the knights who kept the watch on the wall of ice, long before the first winter ended. It still remembers their names, and it whispers them when the wind blows from the north. Recommended enhancement: any.<br></font>"
        );
        set(activation, description, "text", html)?;
        let describe = get(activation, description, "getLineText")?;
        let number_field = new!("flash.text.TextField");
        let shown_number = text!("1,500,000");
        set(activation, number_field, "text", shown_number)?;
        let number_text = get(activation, number_field, "getLineText")?;
        // (`Object(x)` is `x`.)
        let same = class!("Object");
        let as_text = class!("String");
        let colour = new!("flash.geom.ColorTransform");
        let adventurer = text!("Adventurer");
        let pattern = object!(COLOR: colour, sDesc: adventurer);
        let patterns = object!();
        set(activation, patterns, "1", pattern)?;
        let shop_items = new!("Array");
        let own_items = new!("Array");
        let house_items = new!("Array");
        let gender = text!("M");
        let equipped = object!();
        let level = object!(
            intLevel: 100.into(),
            intGold: 1000000.into(),
            intCoins: 5000.into(),
            iBagSlots: 100.into(),
            iBankSlots: 100.into(),
            iHouseSlots: 20.into(),
            iUpg: 0.into(),
            strGender: gender,
            eqp: equipped,
        );
        let avatar = object!(
            objData: level,
            dataLeaf: level,
            items: own_items,
            houseitems: house_items,
            filtered_inventory: own_items,
            isUpgraded: nothing,
            isEquipped: nothing,
            getItemByID: nothing,
            getRep: nothing,
            isItemInBank: nothing,
        );
        let shop_name = text!("The Shop");
        let shop = object!(ShopID: 1.into(), sName: shop_name, items: shop_items, iLimited: 0.into(), bUpgrd: 0.into());
        let world = object!(
            getClass: lookup,
            myAvatar: avatar,
            enhPatternTree: patterns,
            shopinfo: shop,
            isOwned: nothing,
            isQuestLocked: nothing,
            tokenHave: nothing,
            tokenNeed: nothing,
            tokenName: number_text,
            isToken: nothing,
            maximumShopBuys: nothing,
            maximumShopSells: nothing,
            getAutoAttack: nothing,
            uiLock: false.into(),
        );
        let stage = stage(activation);
        let root = call(activation, stage, "getChildAt", &[0.into()])?;
        let label = text!("Shop");
        let popup = object!(currentLabel: label);
        let tip = object!(close: nothing, openWith: nothing);
        let ui = object!(mcPopup: popup, ToolTip: tip);
        let mixer = object!(playSound: nothing);
        for (key, value) in [
            ("world", world),
            ("ui", ui),
            ("mixer", mixer),
            ("isGreedyModalInStack", nothing),
            ("getItemInfoStringB", describe),
            ("getItemInfoString", describe),
            ("showUpgradeWindow", nothing),
            ("copyObj", same),
            ("doIHaveEnhancements", nothing),
            ("dropStackBoost", nothing),
            ("getBaseHPByLevel", nothing),
            ("getDisplayEnhName", number_text),
            ("getDisplayEnhTraitName", number_text),
            ("getStatsA", same),
            ("numToStr", as_text),
            ("strNumWithCommas", as_text),
            ("getRankFromPoints", nothing),
            ("getIconBySlot", nothing),
            ("validateArmor", nothing),
        ] {
            set(activation, root, key, value)?;
        }
        const NAMES: [&str; 7] = [
            "Frozen Dark Knight Armet of the Northern Wastes",
            "Blade of Awe",
            "Winter Guardian's Enchanted Longcoat and Scarf",
            "Dual Icebound Reavers",
            "Frostval Spirit Companion of Eternal Merriment",
            "Hood",
            "Cape of the Shattered Glacier (Animated, Rare)",
        ];
        // What the character owns: of every kind (`AQW_OWNED`), after the shop's own items.
        const KINDS: [(&str, &str); 7] = [
            ("Helm", "he"),
            ("Sword", "Weapon"),
            ("Armor", "co"),
            ("Cape", "ba"),
            ("Pet", "pe"),
            ("Class", "ar"),
            ("Item", "None"),
        ];
        for i in 0..items + owned {
            let item_name = text!(NAMES[i % NAMES.len()]);
            let (kind, slot) = if i < items { ("Note", "None") } else { KINDS[i % KINDS.len()] };
            let kind = text!(kind);
            let slot = text!(slot);
            let icon = text!("flash.display.Sprite");
            let blank = text!("");
            let item = object!(
                ItemID: (1000 + i as i32).into(),
                ShopItemID: (1000 + i as i32).into(),
                sName: item_name,
                sType: kind,
                sES: slot,
                sIcon: icon,
                sLink: blank,
                sDesc: blank,
                sMeta: blank,
                sFile: blank,
                sReqQuests: blank,
                iLvl: (10 + i as i32).into(),
                iQty: 1.into(),
                iStk: 1.into(),
                iQSindex: (-1).into(),
                iQSvalue: 0.into(),
                iClass: 0.into(),
                iReqCP: 0.into(),
                iReqRep: 0.into(),
                FactionID: 1.into(),
                bUpg: ((i % 3 == 0) as i32).into(),
                bCoins: ((i % 4 == 0) as i32).into(),
                bHouse: 0.into(),
                CharItemID: (900000 + i as i32).into(),
                bTemp: 0.into(),
                bStaff: 0.into(),
                bEquip: 0.into(),
                iCost: (1500 * (i as i32 + 1)).into(),
                iRty: 10.into(),
                iQtyRemain: (-1).into(),
                EnhID: 0.into(),
                PatternID: 1.into(),
                EnhPatternID: 1.into(),
                EnhLvl: 0.into(),
            );
            let list = if i < items { shop_items } else { own_items };
            call(activation, list, "push", &[item])?;
        }
        let layout = new!("LPFLayoutInvShopEnh");
        call(activation, stage, "addChild", &[layout])?;
        let place = object!(x: 0.into(), y: 0.into(), w: 960.into(), h: 500.into());
        let data = object!(itemsShop: shop_items, itemsInv: own_items, objData: level, shopinfo: shop);
        let mode = text!("shopBuy");
        let open = object!(fData: data, r: place, sMode: mode);
        call(activation, layout, "fOpen", &[open])?;
        Ok(())
    });
    made.expect("the shop window");
}
