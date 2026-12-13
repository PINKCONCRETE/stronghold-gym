use ash_sim::grid::{Obstacle, Stage, Tile};
use serde::Deserialize;
use serde_json::Value;
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Command, Stdio},
};

#[derive(Deserialize)]
struct Trace {
    id: String,
    bounds: [i32; 4],
    end: Tile,
    prefix: Vec<(Tile, String, bool)>,
    version: u64,
    diagonal: bool,
    ignore: bool,
    dist: Vec<i32>,
    next: Vec<i32>,
    extra: Vec<Vec<i32>>,
}

#[test]
fn frozen_stage_ground_fields() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let stages: Value = serde_json::from_slice(
        &fs::read(root.join(
            "../../third_party/stronghold-protocol/data/versions/act3autochess-v3_1_1/stages.json",
        ))
        .unwrap(),
    )
    .unwrap();
    let mut child = Command::new("node")
        .arg(root.join("tests/ground_fields.mjs"))
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut fields = 0;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let row: Trace = serde_json::from_str(&line).unwrap();
        let stage: Stage = serde_json::from_value(stages[&row.id].clone()).unwrap();
        let mut grid = stage.grid(row.bounds);
        for (tile, kind, on) in &row.prefix {
            grid.set_obstacle(
                *tile,
                if kind == "crate" {
                    Obstacle::Crate
                } else {
                    Obstacle::Block
                },
                *on,
            );
        }
        assert_eq!(grid.version, row.version);
        let field = grid.field(row.end, row.diagonal, row.ignore);
        let mut layers = [[0; 399]; 7];
        grid.write_field(row.end, row.diagonal, row.ignore, &mut layers);
        for (name, (native, expected)) in ["parent", "pen", "official", "cost", "deep"]
            .into_iter()
            .zip(layers[2..].iter().zip(&row.extra))
        {
            assert_eq!(
                native.as_slice(),
                expected,
                "{} {:?} {name}",
                row.id,
                row.prefix
            );
        }
        assert_eq!(row.dist.len(), field.distance.len());
        for (k, d) in field.distance.iter().enumerate() {
            let path = field.waypoints([(k / 21) as i32, (k % 21) as i32]);
            let next = path
                .and_then(|p| p.get(1).copied())
                .map_or(-1, |[r, c]| r * 21 + c);
            if (*d, next) != (row.dist[k], row.next[k]) {
                let name = if *d != row.dist[k] {
                    "distance"
                } else {
                    "next"
                };
                let receipt = root.join("../../target/first-ground-difference.json");
                let mut record: Value = serde_json::from_str(&line).unwrap();
                record["difference"] =
                    serde_json::json!({"field":name, "cell":k, "rust_distance":d,"rust_next":next});
                fs::write(&receipt, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
                child.kill().ok();
                child.wait().unwrap();
                panic!(
                    "{} seedless obstacle prefix {:?}, cell {k}, {name}; {}",
                    row.id,
                    row.prefix,
                    receipt.display()
                );
            }
        }
        fields += 1;
    }
    assert!(child.wait().unwrap().success());
    assert!(fields >= 36 * stages.as_object().unwrap().len());
    println!("{fields} fields, {} tile comparisons", fields * 399);
}
