use ash_sim::opening::{DraftHeader, DraftStep, MatchOpening};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

fn run_bytes<'py>(
    py: Python<'py>,
    operation: impl FnOnce() -> Result<Vec<u8>, String> + Send,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = py.detach(operation).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// All-controlled match opening. A completed draft has no active seat.
#[pyclass]
pub(crate) struct NativeMatchOpening {
    pub(super) state: MatchOpening,
}

type DraftReply<'py> = (Bound<'py, PyBytes>, usize, bool, &'static str);
pub(super) type RoundReply<'py> = (Bound<'py, PyBytes>, u64, Vec<(bool, i64, f64)>);

pub(super) type ResetReply<'py> = (
    Bound<'py, NativeMatchOpening>,
    Bound<'py, PyBytes>,
    u32,
    &'static str,
    Option<&'static str>,
    usize,
    Vec<Option<&'static str>>,
);

pub(super) struct Reset {
    state: MatchOpening,
    wire: Vec<u8>,
    header: DraftHeader,
}

impl Reset {
    pub(super) fn prepare(
        mode: &str,
        seed: u32,
        seats: usize,
        loadout: &[u8],
    ) -> Result<Self, String> {
        let state = MatchOpening::reset(mode, seed, seats)?;
        state.validate_r1_loadout(loadout)?;
        let header = state.draft_header()?;
        let wire = state.visible_wire()?;
        Ok(Self {
            state,
            wire,
            header,
        })
    }

    pub(super) fn commit<'py>(
        self,
        py: Python<'py>,
        previous: Option<PyRefMut<'py, NativeMatchOpening>>,
    ) -> PyResult<(ResetReply<'py>, Option<MatchOpening>)> {
        let Self {
            state,
            wire,
            header,
        } = self;
        let (opening, retired) = if let Some(mut existing) = previous {
            let old = std::mem::replace(&mut existing.state, state);
            (existing.into_pyobject(py)?, Some(old))
        } else {
            (Bound::new(py, NativeMatchOpening { state })?, None)
        };
        let reply = (
            opening,
            PyBytes::new(py, &wire),
            header.seed,
            header.stage,
            header.boss,
            header.active,
            header.bands,
        );
        Ok((reply, retired))
    }
}

pub(super) fn draft_reply(py: Python<'_>, step: DraftStep) -> DraftReply<'_> {
    (
        PyBytes::new(py, &step.wire),
        step.next,
        step.prep,
        step.band,
    )
}

impl NativeMatchOpening {
    pub(super) fn prep_action(&mut self, action: [i64; 3]) -> Result<Vec<u8>, String> {
        let seat = self.state.prep_seat().ok_or("no active prep seat")?;
        let [primary, slot, direction] = action;
        match primary {
            0..=4 => self.state.buy(seat, primary as usize),
            5 => self.state.refresh(seat),
            7 => self.state.freeze(seat),
            6 | 8..=30 | 55..=62 => self.state.inventory_action(seat, primary as usize, 0),
            32..=36 => self.state.inventory_action(
                seat,
                primary as usize,
                usize::try_from(slot).map_err(|_| "invalid target")?,
            ),
            37..=54 => self.state.place(
                seat,
                (primary - 37) as usize,
                slot.clamp(0, 35) as usize,
                direction.clamp(0, 3) as usize,
            ),
            63 if self.state.ready_continues_prep() => self
                .state
                .ready(seat)?
                .ok_or("unexpected final Ready".into()),
            _ => Err(format!("unsupported prep action {primary}")),
        }
    }

    /// The Gym consumes per-seat rewards and the next frame. Keep large battle
    /// receipts in the match and avoid a JSON round trip through Python for each.
    pub(super) fn complete_round<'py>(
        &mut self,
        py: Python<'py>,
        pool: Option<&rayon::ThreadPool>,
    ) -> PyResult<RoundReply<'py>> {
        let (wire, round, seats) = py
            .detach(|| {
                // Each stage memoizes its boundary. An unsupported continuation
                // can be retried without executing the last Ready a second time.
                let normal = self.state.resolve_normal_fields_with(pool)?;
                let post = self.state.resolve_post_combat()?;
                let settlement = self.state.settle_round_one()?;
                let round = settlement["round"]
                    .as_u64()
                    .ok_or("invalid settled round")?;
                let fields = normal.as_array().ok_or("invalid field receipts")?;
                let seats = settlement["seats"].as_array().ok_or("invalid settlement")?;
                let mut rewards = Vec::with_capacity(seats.len());
                for (i, seat) in seats.iter().enumerate() {
                    let pid = format!("p_{i}");
                    // When present, the later unite receipt overrides the
                    // normal field ratio, exactly as in the scalar Gym.
                    let mut ratio = 0.0;
                    for field in fields.iter().chain(post.get("uniteReceipt")) {
                        if let Some(player) = field["result"]["perPlayer"].get(&pid) {
                            let killed = player["killed"].as_f64().ok_or("missing killed")?;
                            let total = player["total"].as_f64().ok_or("missing total")?;
                            ratio = (killed.max(0.0) / total.max(1.0)).min(1.0);
                        }
                    }
                    rewards.push((
                        seat["alive"].as_bool().ok_or("missing alive")?,
                        seat["lp"].as_i64().ok_or("missing lp")?,
                        ratio,
                    ));
                }
                let wire = self.state.advance_prep_wire()?;
                Ok::<_, String>((wire, round, rewards))
            })
            .map_err(PyValueError::new_err)?;
        Ok((PyBytes::new(py, &wire), round, seats))
    }

    pub(super) fn resolve_fields<'py>(
        &mut self,
        py: Python<'py>,
        pool: Option<&rayon::ThreadPool>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || {
            Ok(self
                .state
                .resolve_normal_fields_with(pool)?
                .to_string()
                .into_bytes())
        })
    }
}

#[pymethods]
impl NativeMatchOpening {
    /// The compiled track is independent of the caller's current directory.
    #[staticmethod]
    fn ruleset() -> (&'static str, &'static str, &'static str) {
        use ash_sim::data::{REVISION, TRACK, VERSION};
        (TRACK, REVISION, VERSION)
    }

    fn prep_view<'py>(&self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || {
            serde_json::to_vec(&self.state.prep_view(seat)?).map_err(|e| e.to_string())
        })
    }

    fn prep_command(&mut self, py: Python<'_>, seat: usize, bytes: &[u8]) -> PyResult<()> {
        py.detach(|| {
            let command = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
            self.state.prep_command(seat, &command)
        })
        .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn resolve_mode(format: &str, difficulty: &str) -> PyResult<&'static str> {
        MatchOpening::resolve_mode(format, difficulty).map_err(PyValueError::new_err)
    }
    #[new]
    fn new(mode: &str, seed: u32, seats: usize) -> PyResult<Self> {
        let state = MatchOpening::reset(mode, seed, seats).map_err(PyValueError::new_err)?;
        Ok(Self { state })
    }

    #[staticmethod]
    #[pyo3(signature = (mode, seed, seats, loadout, previous=None))]
    fn reset_wire<'py>(
        py: Python<'py>,
        mode: &str,
        seed: u32,
        seats: usize,
        loadout: &[u8],
        previous: Option<PyRefMut<'py, Self>>,
    ) -> PyResult<ResetReply<'py>> {
        let prepared = py
            .detach(|| Reset::prepare(mode, seed, seats, loadout))
            .map_err(PyValueError::new_err)?;
        let (reply, retired) = prepared.commit(py, previous)?;
        if let Some(old) = retired {
            py.detach(move || drop(old));
        }
        Ok(reply)
    }

    fn save_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.state.save_state().map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    fn from_snapshot(input: &[u8]) -> PyResult<Self> {
        Ok(Self {
            state: MatchOpening::from_snapshot(input).map_err(PyValueError::new_err)?,
        })
    }

    fn setup<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.state.setup().to_string().as_bytes())
    }
    fn validate_r1_loadout(&self, config: &[u8]) -> PyResult<()> {
        self.state
            .validate_r1_loadout(config)
            .map_err(PyValueError::new_err)
    }

    fn observation<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.state.observation().to_string().as_bytes())
    }

    fn pick(&mut self, seat: usize, strategy: &str) -> PyResult<()> {
        self.state
            .pick(seat, strategy)
            .map_err(PyValueError::new_err)
    }

    fn skip(&mut self, seat: usize) -> PyResult<()> {
        self.state.skip(seat).map_err(PyValueError::new_err)
    }

    fn primary_mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mask = self.state.tactical_mask().map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &mask))
    }

    fn visible_wire<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.state.visible_wire().map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn draft_step<'py>(
        &mut self,
        py: Python<'py>,
        seat: usize,
        primary: usize,
    ) -> PyResult<DraftReply<'py>> {
        let step = py
            .detach(|| self.state.draft_step(seat, primary))
            .map_err(PyValueError::new_err)?;
        Ok(draft_reply(py, step))
    }

    fn ready_continues_prep(&self) -> bool {
        self.state.ready_continues_prep()
    }

    fn finish_round<'py>(&mut self, py: Python<'py>) -> PyResult<RoundReply<'py>> {
        self.complete_round(py, None)
    }

    fn advance_prep_wire<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.advance_prep_wire())
    }

    fn start_round_one<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || {
            Ok(self.state.start_round_one()?.to_string().into_bytes())
        })
    }

    fn boss_round(&self) -> f64 {
        self.state.boss_round()
    }

    fn prep_seat(&self) -> Option<usize> {
        self.state.prep_seat()
    }

    fn prep_steps(&self) -> usize {
        self.state.prep_steps()
    }
    fn ready<'py>(
        &mut self,
        py: Python<'py>,
        seat: usize,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        Ok(py
            .detach(|| self.state.ready(seat))
            .map_err(PyValueError::new_err)?
            .as_deref()
            .map(|s| PyBytes::new(py, s)))
    }
    fn ready_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let output = self.state.ready_snapshot().map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, output.to_string().as_bytes()))
    }
    fn normal_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let fields = self.state.normal_fields().map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, fields.to_string().as_bytes()))
    }
    fn end_prep_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let state = self
            .state
            .end_prep_snapshot()
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, state.to_string().as_bytes()))
    }
    fn resolve_normal_fields<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.resolve_fields(py, None)
    }
    fn resolve_post_combat<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || {
            Ok(self.state.resolve_post_combat()?.to_string().into_bytes())
        })
    }

    fn settle_round_one<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || {
            Ok(self.state.settle_round_one()?.to_string().into_bytes())
        })
    }

    fn start_after_settlement<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || {
            Ok(self
                .state
                .start_after_settlement()?
                .to_string()
                .into_bytes())
        })
    }
    fn next_prep_wire<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.next_prep_wire())
    }

    fn place<'py>(
        &mut self,
        py: Python<'py>,
        seat: usize,
        source: usize,
        tile: usize,
        dir: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.place(seat, source, tile, dir))
    }

    fn inventory_action<'py>(
        &mut self,
        py: Python<'py>,
        seat: usize,
        primary: usize,
        target: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.inventory_action(seat, primary, target))
    }

    fn purchase_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let state = self.state.purchase_state().map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, state.to_string().as_bytes()))
    }

    fn freeze<'py>(&mut self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.freeze(seat))
    }

    fn refresh<'py>(&mut self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.refresh(seat))
    }

    fn buy<'py>(
        &mut self,
        py: Python<'py>,
        seat: usize,
        slot: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.buy(seat, slot))
    }

    fn first_prep_wire<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        run_bytes(py, || self.state.first_prep_wire())
    }

    fn step_primary(&mut self, seat: usize, primary: usize) -> PyResult<()> {
        self.state
            .step_primary(seat, primary)
            .map_err(PyValueError::new_err)
    }
}
