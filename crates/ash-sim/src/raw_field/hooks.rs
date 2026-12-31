//! Baseline subscriptions installed by tokens.js, devices.js, enemies.js and bosses.js.
//! Keep frozen callback symbols for state export and the existing native dispatch.
use crate::field::salt_cannon;
use serde_json::{Value, json};

pub(super) fn install(terrain: bool, cannons: bool) -> Value {
    let mut hooks = json!({});
    let mut on = |event: &str, priority: i32, rule: Value| {
        let mut h = json!({"owner":null, "once":false, "rule":rule});
        if priority != 0 {
            h["priority"] = json!(priority);
        }
        if hooks[event].is_null() {
            hooks[event] = json!([]);
        }
        hooks[event].as_array_mut().unwrap().push(h);
    };
    let named = |kind: &str| json!({"kind":kind});
    let guard = |v: &str| json!({"kind":"combat_guard","guard":v});
    let unknown = |v: &str| json!({"kind":"unknown","symbol":v});
    let deploy = |filter: &str, symbol: &str| json!({"kind":"deploy_filter","filter":filter,"descriptor":{"symbol":symbol}});
    on(
        "deploy",
        100,
        deploy(
            "ally",
            "1fe3224b010129e726b8a63d5595dad9d2ea23eb6a92b92ba609324fff46ea7b",
        ),
    );
    if terrain {
        on("deploy", 90, named("terrain_deploy"));
    }
    on(
        "deploy",
        -90,
        deploy(
            "token",
            "a4af96d33625a305b9806b7a7788901e665ad5ad36bcc1f9afa3ec524811c66b",
        ),
    );
    on(
        "deploy",
        -100,
        deploy(
            "operator",
            "19b863e672b0e75872823e01e9b644cae873f51851555d525b95bcde32b81476",
        ),
    );
    on("kill", 1000, guard("enemy_killed_ability"));
    on("kill", -100, guard("summon_kill"));
    on("tick", 50, named("ability_clock"));
    if cannons {
        on("tick", 0, unknown(salt_cannon::TICK));
        on("battleStart", 50, unknown(salt_cannon::START));
        on("hpChanged", 0, unknown(salt_cannon::HP));
        on("fatal", 100, unknown(salt_cannon::FATAL));
    }
    if terrain {
        on("tick", 0, named("terrain_tick"));
    }
    on("blocked", 50, named("enemy_blocked"));
    on("blocked", 0, named("crate_blocked"));
    on(
        "battleStart",
        50,
        unknown("71ba9a4fecc77ccb0854e609d2712637eb26f0c83cdadcd826d40ea7875164d2"),
    );
    on("enemySpawn", 100, named("enemy_kit"));
    on("enemySpawn", 90, named("boss_kit"));
    on("hit", 200, guard("enemy_source"));
    on("hit", -400, guard("chalice"));
    on("hit", -500, guard("enemy_target_ability"));
    on(
        "damaged",
        50,
        json!({"kind":"damage_filter","filter":"enemy_ability","symbol":"737e4d949283a7c616f025fa95830c138f1ef8522b79f1f29473b0cfa3858707"}),
    );
    on("beforeAttack", 50, guard("enemy_source"));
    on("attack", 50, guard("enemy_source"));
    on("death", 50, guard("death_watch"));
    on(
        "beforeStatus",
        50,
        unknown("58293ad354cda3270e0976782efe3ac6ceb3c53d9548ed1a3f6d04c0ad57d571"),
    );
    if cannons {
        on("death", 0, unknown(salt_cannon::DEATH));
        on("beforeStatus", 0, unknown(salt_cannon::STATUS));
    }
    on(
        "statusApplied",
        50,
        unknown("b536a2ccbba9057f3182d8024bccf9eae5a8e5bd619e51096bbf225df4b46962"),
    );
    on(
        "heal",
        -50,
        json!({"kind":"except_regen","symbol":"c61026be3fe8a3c5266d21ca7c003d143abc20ecfac54a4dcc704dce800cf479"}),
    );
    on(
        "elementBurst",
        50,
        unknown("ee919187a6e4c68edfdb9244ab20980a72ed0af4134305a59bd057cdcb291e6a"),
    );
    on(
        "elementHit",
        100,
        unknown("97b4d9952f56859d39c90f9014f17ecd75bc1dd8a398dd20438b42eed72acf72"),
    );
    on(
        "battleEnd",
        0,
        unknown("aa220c0518ff6490e19a282bbb5a5b0cbdca4f0898bbb0d4ac30f20e718685cc"),
    );
    hooks
}
