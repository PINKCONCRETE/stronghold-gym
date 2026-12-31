//! f25db976 controls for the two-hit floor and removal paths. These use the
//! same first wave as the passenger differential in tests/salt_cannon.rs.
use super::*;
use crate::opening::MatchOpening;

fn setup(frame: u32) -> Field {
    let mut m = MatchOpening::reset("mode_multi_abyss", 97337, 4).unwrap();
    let bands = ["band_bonus", "band_sarkazb", "band_amedic", "band_amiya"];
    while let Some(seat) = m.active() {
        let primary = m
            .legal_bands()
            .iter()
            .position(|&b| b == bands[seat])
            .unwrap()
            + 64;
        m.draft_step(seat, primary).unwrap();
    }
    for seat in 0..4 {
        m.buy(seat, 0).unwrap();
        m.ready(seat).unwrap();
    }
    let mut spec = m.normal_fields().unwrap()[0].take();
    spec["spawns"].as_array_mut().unwrap().truncate(1);
    spec["spawns"][0]["count"] = json!(1);
    spec["routes"] = json!([{"motion":"WALK","start":[12,6],"end":[9,2],"checkpoints":[]}]);
    let mut f = FieldCatalog::pinned()
        .unwrap()
        .construct_value(&spec)
        .unwrap();
    advance(&mut f, frame);
    assert!(f.units[0].is_salt_cannon());
    assert_eq!(f.units[1].side, "ally");
    f
}

fn advance(f: &mut Field, frames: u32) {
    for _ in 0..frames {
        f.advance_in_place(|_, _, _| Ok(())).unwrap();
    }
}

fn lethal_twice(f: &mut Field) {
    f.direct_hit(1, 0, "true", 100_000.).unwrap();
    let c = &f.units[0];
    assert_eq!((c.alive, c.hp, c.taken), (true, 1., 59_999.));
    assert_eq!(c.cannon().unwrap()["floor"], true);
    f.direct_hit(1, 0, "true", 100_000.).unwrap();
}

#[test]
fn cannon_rejects_cold_before_it_can_turn_into_freeze() {
    let mut f = setup(1);
    for status in ["cold", "cold", "freeze", "stun", "silence"] {
        assert!(!f.enemy_status(Some(1), 0, status, 2., false).unwrap());
    }
    assert_eq!(f.units[0].buffs.len(), 1);
    assert_eq!(f.units[0].buffs[0].key, "device:saltCannon");
}

#[test]
fn empty_cannon_dies_without_kill_credit_or_wave_progress() {
    let mut f = setup(1);
    lethal_twice(&mut f);
    let c = &f.units[0];
    assert_eq!((c.alive, c.hp, c.taken), (false, 0., 60_000.));
    assert_eq!(f.units[1].extras.as_ref().unwrap()["kills"], 0);
    let life = f.lifecycle.unwrap();
    assert_eq!(life["killed"], 0);
    assert_eq!(life["resolved"], 0);
}

#[test]
fn loaded_destruction_waits_for_impact_but_forced_removal_unloads_now() {
    for forced in [false, true] {
        let mut f = setup(92);
        if forced {
            f.kill_enemy(None, 0, &mut |_, _, _| Ok(())).unwrap();
        } else {
            lethal_twice(&mut f);
            assert!(f.units[0].flag("untargetable"));
            assert_eq!(f.units[0].cannon().unwrap()["dying"], true);
            advance(&mut f, 24);
            assert!(f.units[0].alive && f.units[2].hidden);
            advance(&mut f, 1);
        }
        assert!(!f.units[0].alive);
        assert!(f.units[2].alive && !f.units[2].hidden && !f.units[2].act().carried);
        assert_eq!(f.rng, 1502385271);
        assert_eq!(
            f.units[2].position[1],
            if forced {
                12.5 - 1. / 1048576.
            } else {
                8.807980225142092
            }
        );
        assert_eq!(f.lifecycle.unwrap()["killed"], 0);
    }
}

#[test]
fn only_cancelled_final_shell_kills_its_passenger() {
    for dying in [false, true] {
        let mut f = setup(if dying { 92 } else { 540 });
        if dying {
            lethal_twice(&mut f);
        }
        let life = f.lifecycle.as_mut().unwrap();
        assert_eq!(life["projectiles"].as_array().unwrap().len(), 1);
        life.clear_shots();
        advance(&mut f, 1);
        assert_eq!(f.units[0].alive, !dying);
        assert_eq!(f.units[2].alive, !dying);
        assert_eq!(f.units[2].aboard(f.units[0].id), !dying);
        assert_eq!(f.rng, 2134220941);
        let life = f.lifecycle.unwrap();
        assert_eq!(life["killed"], u32::from(dying));
        assert_eq!(life["resolved"], u32::from(dying));
    }
}
