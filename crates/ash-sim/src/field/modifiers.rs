use super::{Buff, Result};

// Indices are solely a memory layout. Each modifier folds contributions in
// buff order, even when multiple buffs contain the same key.
macro_rules! keys {
    ($name:ident { $($entry:ident => $key:literal),* $(,)? }) => {
        #[repr(usize)]
        enum $name { $($entry,)* Count }
        impl $name {
            #[inline(always)]
            fn lookup(key: &str) -> Option<usize> {
                match key {
                    $($key => Some(Self::$entry as usize),)*
                    _ => None,
                }
            }
        }
    };
}
keys! { Add {
    AtkFlat=>"atkFlat", AtkPct=>"atkPct", AtkFinal=>"atkFinal", DefFlat=>"defFlat", DefPct=>"defPct",
    HpFlat=>"hpFlat", HpPct=>"hpPct", MoveFlat=>"moveFlat", MassFlat=>"massFlat", ResFlat=>"resFlat",
    Aspd=>"aspd", BatPct=>"batPct", Range=>"rangeExtend", Taunt=>"taunt", Block=>"blockCnt",
    Radius=>"blockRadiusScale", SpRecovery=>"spRecoveryFlat", SpCost=>"spCostFlat", Targets=>"maxTargets",
    HpRegen=>"hpRegen", HpRegenRatio=>"hpRegenRatio", DefIgnore=>"defIgnoreFlat", ResIgnore=>"resIgnoreFlat",
    Arts=>"artsAttackAddition", DefIgnorePct=>"defIgnorePct", ResIgnorePct=>"resIgnorePct"
} }
keys! { Mul {
    Hp=>"hpMul", Atk=>"atkMul", Def=>"defMul", Res=>"resMul", Move=>"moveMul", Sp=>"spRecoveryMul",
    Dealt=>"dmgDealtMul", PhysDealt=>"physDealtMul", ArtsDealt=>"artsDealtMul", Taken=>"dmgTakenMul",
    PhysTaken=>"physTakenMul", ArtsTaken=>"artsTakenMul", TrueTaken=>"trueTakenMul", ElemTaken=>"elemTakenMul",
    ElementalTaken=>"elementalTakenMul", HealingDealt=>"healingDealtMul", HealingTaken=>"healingTakenMul",
    AttackScale=>"atkScaleMul", Redeploy=>"redeployMul", Cost=>"costMul"
} }

#[derive(Debug)]
pub(super) struct Modifiers {
    add: [f64; Add::Count as usize],
    mul: [f64; Mul::Count as usize],
    // Preserve the first unsupported stacked multiplier's offending
    // sequence per key without reserving an error table in every unit.
    stacked: Option<Box<[Option<u64>; Mul::Count as usize]>>,
}
impl Modifiers {
    pub(super) fn collect(buffs: &[Buff]) -> Self {
        let mut m = Self {
            add: [0.0; Add::Count as usize],
            mul: [1.0; Mul::Count as usize],
            stacked: None,
        };
        for buff in buffs {
            let Some(values) = buff.mods.as_object() else {
                continue;
            };
            for (key, v) in values {
                let Some(n) = v.as_f64() else {
                    continue;
                };
                if let Some(i) = Add::lookup(key) {
                    m.add[i] += n * buff.stacks;
                } else if let Some(i) = Mul::lookup(key) {
                    if buff.stacks == 1.0 {
                        m.mul[i] *= n;
                    } else if key == "redeployMul"
                        && n.is_normal()
                        && n > 0.
                        && n.to_bits() & ((1_u64 << 52) - 1) == 0
                        && buff.stacks.fract() == 0.
                        && (1.0..=i32::MAX as f64).contains(&buff.stacks)
                    {
                        // Powers of two stay exact under integer exponentiation.
                        m.mul[i] *= n.powi(buff.stacks as i32);
                    } else {
                        m.stacked.get_or_insert_with(Default::default)[i].get_or_insert(buff.seq);
                    }
                }
            }
        }
        m
    }
    #[inline(always)]
    pub(super) fn additive(&self, key: &str) -> Option<f64> {
        Add::lookup(key).map(|i| self.add[i])
    }
    #[inline(always)]
    pub(super) fn multiplier(&self, key: &str, id: u32) -> Option<Result<f64>> {
        let i = Mul::lookup(key)?;
        Some(match self.stacked.as_ref().and_then(|entries| entries[i]) {
            Some(seq) => Err(format!(
                "units[{id}].buffs[{seq}].mods.{key}: stacked multiplier"
            )),
            None => Ok(self.mul[i]),
        })
    }
}
