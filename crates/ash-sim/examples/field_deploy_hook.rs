//! Offline first-difference probe for a callback reached inside a live deploy event.
use ash_sim::field::Field;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let index = args.next().ok_or("missing deploy hook index")?.parse()?;
    let target = args.next().ok_or("missing deployment entity ID")?.parse()?;
    let initial = args
        .next()
        .map(|flag| flag.parse::<bool>())
        .transpose()?
        .unwrap_or(false);
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let mut state = Field::load(std::io::stdin().lock(), "deploy_hook")?;
    state.deploy_coverage_boundary(index, target, initial)?;
    serde_json::to_writer(std::io::stdout().lock(), &state)?;
    Ok(())
}
