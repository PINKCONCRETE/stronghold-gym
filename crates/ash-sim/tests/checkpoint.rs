use ash_sim::{
    battle::{Battle, encode_batch, restore_batch},
    data::Case,
};
use std::path::Path;

#[test]
fn durable_rows_restore_atomically_and_continue_at_every_boundary() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/stronghold-protocol");
    let ground = Case::load(&root, 3, Some(362)).unwrap();
    let air = Case::load(&root, 1, Some(603)).unwrap();
    let mut original = [Battle::new(&ground), Battle::new(&air)];
    // Initial -Infinity timestamps, in-flight target/order state, timeout and cleared.
    for n in [0, 727, 1100, 2100] {
        for f in &mut original {
            for _ in 0..n {
                f.step();
            }
        }
        let bytes = encode_batch(&original).unwrap();
        let mut restored = [Battle::new(&ground), Battle::new(&air)];
        restore_batch(&mut restored, &bytes).unwrap();
        assert_eq!(bytes, encode_batch(&restored).unwrap());
        let mut expected = original.clone();
        while expected.iter().any(|f| f.reason.is_none()) {
            for (a, b) in expected.iter_mut().zip(&mut restored) {
                a.step();
                b.step();
                assert_eq!(a.trace(), b.trace());
            }
        }
        let mut reset = restored.clone();
        for field in &mut reset {
            field.reset();
        }
        let fresh = [Battle::new(&ground), Battle::new(&air)];
        assert_eq!(encode_batch(&reset).unwrap(), encode_batch(&fresh).unwrap());
        let before = encode_batch(&restored).unwrap();
        let mut bad: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        bad[2][1][0] = serde_json::json!([14, 0]);
        assert!(restore_batch(&mut restored, &serde_json::to_vec(&bad).unwrap()).is_err());
        assert_eq!(before, encode_batch(&restored).unwrap());
        assert!(restore_batch(&mut restored, &bytes[..bytes.len() / 2]).is_err());
        assert_eq!(before, encode_batch(&restored).unwrap());
    }
}
