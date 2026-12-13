use super::Buff;
use super::modifiers::Modifiers;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::cell::{Cell, OnceCell};
use std::ops::{Deref, DerefMut};
use std::sync::LazyLock;

// Most new modifiers use the same injury descriptor for their entire lifetime.
// Callbacks may edit nested fields, so detach on the first such write. Imported
// descriptors remain owned and are never replaced by the default template.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(transparent)]
pub(super) struct BuffDetails(Cow<'static, Value>);

impl BuffDetails {
    pub(super) fn persistent() -> Self {
        static PERSIST: LazyLock<Value> = LazyLock::new(|| {
            let mut details = BuffDetails::default().0.into_owned();
            details["persist"] = json!(true);
            details
        });
        Self(Cow::Borrowed(&PERSIST))
    }

    pub(super) fn extended() -> Self {
        static EXTEND: LazyLock<Value> = LazyLock::new(|| {
            let mut details = BuffDetails::default().0.into_owned();
            details["refresh"] = json!("extend");
            details
        });
        Self(Cow::Borrowed(&EXTEND))
    }

    pub(super) fn extended_aura() -> Self {
        static AURA: LazyLock<Value> = LazyLock::new(|| {
            let mut details = BuffDetails::extended().0.into_owned();
            details["tags"] = json!(["aura"]);
            details
        });
        Self(Cow::Borrowed(&AURA))
    }
}

impl Default for BuffDetails {
    fn default() -> Self {
        static PLAIN: LazyLock<Value> = LazyLock::new(|| {
            json!({
                "maxStacks":1, "refresh":"replace", "injury":null, "observeInjury":null,
                "damageReduction":null, "reductionGroup":null, "tags":[], "shield":0,
                "shieldHits":0, "keepEmptyShield":false, "injuryPriority":0,
                "shieldType":null, "persist":false
            })
        });
        Self(Cow::Borrowed(&PLAIN))
    }
}

impl Deref for BuffDetails {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.0
    }
}

impl DerefMut for BuffDetails {
    fn deref_mut(&mut self) -> &mut Value {
        self.0.to_mut()
    }
}

// Wire order is also combat order. All mutation goes through DerefMut, including
// a subscriber changing a flag on an existing buff after it was installed.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(transparent)]
pub(super) struct BuffList {
    items: Vec<Buff>,
    #[serde(skip)]
    mask: Cell<Option<u64>>,
    #[serde(skip)]
    mods: OnceCell<Modifiers>,
}

macro_rules! flags {
    ($($name:ident => $wire:literal),+ $(,)?) => {
        enum Flag { $($name),+ }
        #[inline(always)]
        fn bit(key: &str) -> u64 {
            match key {
                $($wire => 1u64 << (Flag::$name as u32),)+
                _ => 0,
            }
        }
    };
}

flags! {
    Stun => "stun", Sleep => "sleep", Freeze => "freeze", Levitate => "levitate",
    Exile => "exile", Unblockable => "unblockable", Fear => "fear", Float => "float",
    Groundbind => "groundbind", NoBlock => "noBlock", NoNewBlock => "noNewBlock",
    BlockFly => "blockFly", Liftoff => "liftoff", Stealth => "stealth", Reveal => "reveal",
    StealthOff => "stealthOff", Untargetable => "untargetable", NoSp => "noSp",
    Taunt => "taunt", Silence => "silence", Invulnerable => "invulnerable",
    Attract => "attract", Cold => "cold", Disarm => "disarm", Isolated => "isolated",
    NoMove => "noMove", NoHeal => "noHeal", HealFree => "healFree", Tremble => "tremble",
    BurstLock => "burstLock", HitCount => "hitCount", HitCountArts => "hitCountArts",
    NoDisplace => "noDisplace",
}

macro_rules! mask {
    ($($name:ident),+ $(,)?) => { $( (1u64 << (Flag::$name as u32)) )|+ };
}

// Callers often pulse the same aura every frame. Materialize a map only
// when installing a new buff or replacing a differently shaped modifier.
pub(super) enum PlainMods<'a> {
    Map(&'a Value),
    Number(&'static str, f64),
}

impl<'a> From<&'a Value> for PlainMods<'a> {
    fn from(value: &'a Value) -> Self {
        Self::Map(value)
    }
}

impl From<(&'static str, f64)> for PlainMods<'_> {
    fn from((key, amount): (&'static str, f64)) -> Self {
        Self::Number(key, amount)
    }
}

impl PlainMods<'_> {
    fn materialize(self) -> Value {
        match self {
            Self::Map(value) => value.clone(),
            Self::Number(key, amount) => json!({ (key): amount }),
        }
    }

    fn update(self, dest: &mut Value) -> bool {
        match self {
            Self::Map(value) if dest == value => return false,
            Self::Number(key, amount) => {
                if let Some(map) = dest.as_object_mut()
                    && map.len() == 1
                    && let Some(slot) = map.get_mut(key)
                {
                    let next = Value::from(amount);
                    if *slot == next {
                        return false;
                    }
                    *slot = next;
                    return true;
                }
            }
            _ => {}
        }
        *dest = self.materialize();
        true
    }
}

impl BuffList {
    const NO_CONTACT: u64 = mask!(Unblockable, Levitate, Fear, Sleep);

    #[inline]
    fn bits(&self) -> u64 {
        self.mask.get().unwrap_or_else(|| self.collect_flags())
    }

    #[inline]
    pub(super) fn stunned(&self) -> bool {
        self.bits() & mask!(Stun, Sleep, Freeze, Levitate, Exile) != 0
    }

    #[inline]
    pub(super) fn ignores_contact(&self) -> bool {
        self.bits() & Self::NO_CONTACT != 0
    }

    #[inline]
    pub(super) fn contact_flight(&self, fly: bool) -> Option<bool> {
        let bits = self.bits();
        if bits & Self::NO_CONTACT != 0 {
            return None;
        }
        Some(bits & mask!(Groundbind) == 0 && (fly || bits & mask!(Float) != 0))
    }

    #[inline]
    pub(super) fn cannot_block(&self) -> bool {
        self.bits() & mask!(NoBlock, Sleep, NoNewBlock) != 0
    }

    #[inline(always)]
    pub(super) fn flag(&self, key: &str) -> bool {
        let flag = bit(key);
        if flag == 0 {
            return self.other_flag(key);
        }
        self.bits() & flag != 0
    }

    #[inline(never)]
    fn other_flag(&self, key: &str) -> bool {
        self.iter().any(|b| b.flags[key] == true)
    }

    #[inline]
    pub(super) fn modifiers(&self) -> &Modifiers {
        self.mods.get_or_init(|| Modifiers::collect(&self.items))
    }

    // An equal duration refresh changes the sequence and timer, but neither
    // flags nor numeric modifiers. Do not invalidate those two cached views.
    pub(super) fn refresh_plain(
        &mut self,
        key: &str,
        duration: f64,
        source: Option<super::EntityId>,
        seq: u64,
        mods: PlainMods<'_>,
    ) -> Result<bool, Value> {
        let Some(b) = self.items.iter_mut().find(|b| b.key == key && b.plain) else {
            return Err(mods.materialize());
        };
        b.seq = seq;
        b.duration = Some(duration);
        b.time_left = Some(duration);
        b.source = source;
        let changed = mods.update(&mut b.mods);
        if changed {
            self.mods.take();
        }
        Ok(changed)
    }

    pub(super) fn mark_inspired(&mut self, key: &str, id: super::EntityId, value: f64) {
        let buff = self.items.iter_mut().find(|b| b.key == key).unwrap();
        buff.visible = true;
        let data = buff.data.get_or_insert_with(|| json!({}));
        if data["src"] != id || data["val"] != value {
            data["src"] = json!(id);
            data["val"] = json!(value);
        }
    }

    /// Extending a status preserves its original sequence and source. A
    /// permanent buff may contribute to the base range, so track that change.
    pub(super) fn extend_status(
        &mut self,
        index: usize,
        duration: f64,
        flags: &Value,
        mods: &Value,
    ) -> bool {
        let b = &mut self.items[index];
        let permanent = b.duration.is_none();
        b.time_left = b
            .time_left
            .map(|t| t.max(duration))
            .filter(|v| v.is_finite());
        b.duration = b
            .duration
            .map(|t| t.max(duration))
            .filter(|v| v.is_finite());
        let mut changed = permanent != b.duration.is_none();
        if b.mods != *mods {
            b.mods = mods.clone();
            self.mods.take();
            changed = true;
        }
        if !flags.is_null() && b.flags != *flags {
            b.flags = flags.clone();
            self.mask.set(None);
            changed = true;
        }
        changed
    }

    // Only route data changes when this effect moves. Keep both modifier
    // caches until a real mutation or removal.
    pub(super) fn attraction_mut(&mut self, index: usize) -> Option<&mut Value> {
        self.items[index].data.as_mut()?.get_mut("attract")
    }

    // Advancing time cannot change flags or modifiers. Removal still
    // invalidates both caches before any expiry callback can read them.
    pub(super) fn elapse(&mut self, index: usize, dt: f64) -> bool {
        if let Some(left) = &mut self.items[index].time_left {
            *left -= dt;
            *left <= super::EPS
        } else {
            false
        }
    }

    fn collect_flags(&self) -> u64 {
        let mut mask = 0;
        for buff in &self.items {
            if let Some(flags) = buff.flags.as_object() {
                for (name, value) in flags {
                    if value == true {
                        mask |= bit(name);
                    }
                }
            }
        }
        self.mask.set(Some(mask));
        mask
    }
}

impl Deref for BuffList {
    type Target = Vec<Buff>;
    fn deref(&self) -> &Self::Target {
        &self.items
    }
}

impl DerefMut for BuffList {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.mask.set(None);
        self.mods.take();
        &mut self.items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_flight_tracks_edited_flags_and_ground_binding() {
        let mut buffs: BuffList = serde_json::from_value(json!([{
            "key":"movement", "source":1, "duration":1, "timeLeft":1,
            "mods":{}, "flags":{}, "stacks":1, "seq":0,
            "visible":false, "status":null, "interval":0, "acc":0
        }]))
        .unwrap();
        assert_eq!(buffs.contact_flight(false), Some(false));
        assert_eq!(buffs.contact_flight(true), Some(true));
        buffs[0].flags = json!({"float":true});
        assert_eq!(buffs.contact_flight(false), Some(true));
        buffs[0].flags["groundbind"] = json!(true);
        assert_eq!(buffs.contact_flight(true), Some(false));
        for key in ["levitate", "fear", "sleep", "unblockable"] {
            buffs[0].flags = json!({(key):true});
            assert!(buffs.ignores_contact());
            assert_eq!(buffs.contact_flight(false), None);
        }
    }

    #[test]
    fn stacked_multipliers_report_the_first_sequence_only_for_the_requested_key() {
        let row = |seq| {
            json!({
                "key":"boost", "source":1, "duration":1, "timeLeft":1,
                "mods":{"atkMul":2,"aspd":10}, "flags":null, "stacks":2, "seq":seq,
                "visible":false, "status":null, "interval":0, "acc":0
            })
        };
        let mut buffs: BuffList = serde_json::from_value(json!([row(0), row(88)])).unwrap();
        let first = buffs.modifiers();
        assert_eq!(first.additive("aspd"), Some(40.0));
        assert_eq!(first.multiplier("hpMul", 3), Some(Ok(1.0)));
        assert_eq!(
            first.multiplier("atkMul", 3),
            Some(Err(
                "units[3].buffs[0].mods.atkMul: stacked multiplier".into()
            ))
        );
        buffs.remove(0);
        assert_eq!(
            buffs.modifiers().multiplier("atkMul", 3),
            Some(Err(
                "units[3].buffs[88].mods.atkMul: stacked multiplier".into()
            ))
        );
    }

    #[test]
    fn extension_preserves_identity_and_refreshes_flags_and_modifiers() {
        let mut buffs: BuffList = serde_json::from_value(json!([{
            "key":"cold", "source":42, "duration":1, "timeLeft":0.1,
            "mods":{"aspd":-30}, "flags":{"cold":true}, "stacks":1, "seq":7,
            "visible":true, "status":"cold", "interval":0, "acc":0
        }]))
        .unwrap();
        let cold = json!({"cold":true});
        let slow = json!({"aspd":-30});
        assert!(buffs.flag("cold"));
        assert_eq!(buffs.modifiers().additive("aspd"), Some(-30.0));
        assert!(!buffs.extend_status(0, 0.5, &cold, &slow));
        assert_eq!(buffs[0].time_left, Some(0.5));
        assert_eq!(buffs[0].duration, Some(1.0));
        assert_eq!((buffs[0].seq, buffs[0].source), (7, Some(42)));
        assert!(buffs.extend_status(0, 2.0, &json!({"freeze":true}), &Value::Null));
        assert_eq!(buffs.modifiers().additive("aspd"), Some(0.0));
        assert!(!buffs.flag("cold"));
        assert!(buffs.stunned());
        assert!(buffs.extend_status(0, f64::INFINITY, &Value::Null, &Value::Null));
        assert!(buffs[0].duration.is_none() && buffs[0].time_left.is_none());
        assert!(buffs.stunned());
        let mut extended = BuffDetails::extended();
        extended["shield"] = json!(8);
        assert_eq!(BuffDetails::extended()["shield"], 0);
        assert_eq!(BuffDetails::extended()["refresh"], "extend");
        assert_eq!(BuffDetails::default()["refresh"], "replace");
    }

    #[test]
    fn plain_updates_keep_the_exact_json_representation() {
        let mut dest = json!({"moveMul": 1});
        assert!(PlainMods::Number("moveMul", 1.0).update(&mut dest));
        assert!(!PlainMods::Number("moveMul", 1.0).update(&mut dest));
        assert!(PlainMods::Number("moveMul", 0.5).update(&mut dest));
        assert_eq!(dest, json!({"moveMul": 0.5}));
        let other = json!({"hpFlat": 1.0, "moveMul": 0.5});
        assert!(PlainMods::Map(&other).update(&mut dest));
        assert!(!PlainMods::Map(&other).update(&mut dest));
        assert!(PlainMods::Number("hpFlat", 1.0).update(&mut dest));
        assert_eq!(dest, json!({"hpFlat": 1.0}));
    }

    #[test]
    fn details_detach_on_nested_writes_and_preserve_imports() {
        let mut left = BuffDetails::default();
        let right = left.clone();
        left["tags"].as_array_mut().unwrap().push(json!("aura"));
        left["shield"] = json!(12);
        assert_eq!(right["tags"], json!([]));
        assert_eq!(right["shield"], 0);
        let mut persistent = BuffDetails::persistent();
        persistent["persist"] = json!(false);
        assert_eq!(BuffDetails::persistent()["persist"], true);
        assert_eq!(BuffDetails::default()["persist"], false);
        assert_eq!(BuffDetails::persistent()["refresh"], "replace");
        assert_eq!(
            serde_json::to_value(persistent).unwrap(),
            *BuffDetails::default()
        );
        let wire = json!({"persist":true, "extra":42});
        let imported: BuffDetails = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(serde_json::to_value(imported).unwrap(), wire);
    }
}
