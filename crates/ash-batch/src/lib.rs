//! In-process field batches and verified opening transitions.
#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod opening;
use ash_sim::{
    battle::{Battle, encode_batch, restore_batch},
    data::{Case, CaseCatalog},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use rayon::{ThreadPool, prelude::*};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
};

type Field = Battle<Arc<Case>>;

#[pyclass(frozen, module = "ash_battle_batch")]
struct BattleSnapshot {
    fields: Arc<Vec<Field>>,
}

#[pymethods]
impl BattleSnapshot {
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        result_bytes(py, &self.fields)
    }
}

#[pyclass(module = "ash_battle_batch")]
struct BattleBatch {
    fields: Vec<Field>,
    workers: Arc<ThreadPool>,
}

type Completion = (u64, Result<Vec<Field>, String>);

/// Bounded asynchronous branch evaluation on the verified fixed battles.
#[pyclass(frozen, module = "ash_battle_batch")]
struct AsyncBattlePool {
    workers: Arc<ThreadPool>,
    capacity: usize,
    pending: AtomicUsize,
    next_ticket: AtomicU64,
    tx: mpsc::Sender<Completion>,
    rx: Mutex<mpsc::Receiver<Completion>>,
    buffers: Arc<Mutex<Vec<Vec<Field>>>>,
}

impl AsyncBattlePool {
    fn receive(&self, py: Python<'_>) -> PyResult<(u64, Vec<Field>)> {
        py.detach(|| {
            let rx = self
                .rx
                .lock()
                .map_err(|_| PyRuntimeError::new_err("battle receiver poisoned"))?;
            if self.pending.load(Ordering::Acquire) == 0 {
                return Err(PyValueError::new_err("no submitted battles"));
            }
            let (ticket, result) = rx
                .recv()
                .map_err(|_| PyRuntimeError::new_err("battle queue closed"))?;
            self.pending.fetch_sub(1, Ordering::AcqRel);
            Ok((ticket, result.map_err(PyRuntimeError::new_err)?))
        })
    }
}

#[pymethods]
impl AsyncBattlePool {
    /// The queue owns a private branch. Every successful send has exactly one receipt.
    #[pyo3(signature = (state, *, recycle=false, events=false))]
    fn send(&self, state: &BattleSnapshot, recycle: bool, events: bool) -> PyResult<u64> {
        self.pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.capacity).then_some(n + 1)
            })
            .map_err(|_| PyValueError::new_err("battle queue full"))?;
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        let tx = self.tx.clone();
        let snapshot = Arc::clone(&state.fields);
        let buffers = Arc::clone(&self.buffers);
        self.workers.spawn(move || {
            let result = std::panic::catch_unwind(move || {
                let mut fields = if recycle {
                    buffers
                        .lock()
                        .expect("battle buffers")
                        .pop()
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                fields.clone_from(&snapshot);
                if events {
                    fields.par_iter_mut().for_each(|f| {
                        while f.reason.is_none() {
                            f.advance_to_event();
                        }
                    });
                } else {
                    fields.par_iter_mut().for_each(Battle::run);
                }
                fields
            })
            .map_err(|_| "native battle rollout panicked".to_owned());
            let _ = tx.send((ticket, result));
        });
        Ok(ticket)
    }

    fn recv(&self, py: Python<'_>) -> PyResult<(u64, BattleSnapshot)> {
        let (ticket, fields) = self.receive(py)?;
        Ok((
            ticket,
            BattleSnapshot {
                fields: Arc::new(fields),
            },
        ))
    }

    /// Return only the packed public result and keep its private allocation for the next job.
    fn recv_rows<'py>(&self, py: Python<'py>) -> PyResult<(u64, Bound<'py, PyBytes>)> {
        let (ticket, fields) = self.receive(py)?;
        let result = result_bytes(py, &fields)?;
        let mut free = self
            .buffers
            .lock()
            .map_err(|_| PyRuntimeError::new_err("battle buffers poisoned"))?;
        if free.len() < self.capacity {
            free.push(fields);
        }
        Ok((ticket, result))
    }
}

#[pymethods]
impl BattleBatch {
    #[new]
    fn new(
        py: Python<'_>,
        protocol: PathBuf,
        scenarios: Vec<(usize, u32)>,
        threads: usize,
    ) -> PyResult<Self> {
        if threads == 0 || scenarios.is_empty() {
            return Err(PyValueError::new_err(
                "expected positive threads and a non-empty batch",
            ));
        }
        for &(round, seed) in &scenarios {
            if !matches!((round, seed), (1, 67 | 603) | (2, 43) | (3, 362)) {
                return Err(PyValueError::new_err(format!(
                    "unsupported battle fixture R{round} seed {seed}"
                )));
            }
        }
        py.detach(move || {
            let catalog = CaseCatalog::load(&protocol)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            let mut cases = HashMap::new();
            let mut fields = Vec::with_capacity(scenarios.len());
            for (round, seed) in scenarios {
                let case = match cases.entry((round, seed)) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let case = Case::from_catalog(&catalog, round, Some(seed))
                            .map_err(|err| PyValueError::new_err(err.to_string()))?;
                        e.insert(Arc::new(case))
                    }
                };
                fields.push(Battle::new(Arc::clone(case)));
            }
            let workers = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            Ok(Self {
                fields,
                workers: Arc::new(workers),
            })
        })
    }

    fn reset(&mut self, py: Python<'_>) {
        py.detach(|| {
            self.workers
                .install(|| self.fields.par_iter_mut().for_each(Battle::reset))
        });
    }

    fn save_state(&self) -> BattleSnapshot {
        BattleSnapshot {
            fields: Arc::new(self.fields.clone()),
        }
    }

    fn export_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| encode_batch(&self.fields).map_err(|err| err.to_string()))
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn import_state(&mut self, py: Python<'_>, bytes: &[u8]) -> PyResult<()> {
        py.detach(|| restore_batch(&mut self.fields, bytes).map_err(|err| err.to_string()))
            .map_err(PyValueError::new_err)
    }

    fn async_pool(&self, capacity: usize) -> PyResult<AsyncBattlePool> {
        if capacity == 0 {
            return Err(PyValueError::new_err("expected positive queue capacity"));
        }
        let (tx, rx) = mpsc::channel();
        Ok(AsyncBattlePool {
            workers: Arc::clone(&self.workers),
            capacity,
            pending: AtomicUsize::new(0),
            next_ticket: AtomicU64::new(0),
            tx,
            rx: Mutex::new(rx),
            buffers: Arc::default(),
        })
    }

    fn load_state(&mut self, state: &BattleSnapshot) {
        self.fields.clone_from(&state.fields);
    }

    fn fork_state(&self) -> Self {
        Self {
            fields: self.fields.clone(),
            workers: Arc::clone(&self.workers),
        }
    }

    fn batch_step(&mut self, py: Python<'_>, ticks: u32) {
        py.detach(|| {
            self.workers.install(|| {
                self.fields.par_iter_mut().for_each(|field| {
                    for _ in 0..ticks {
                        if field.reason.is_some() {
                            break;
                        }
                        field.step();
                    }
                })
            })
        });
    }

    fn batch_rollout(&mut self, py: Python<'_>) {
        py.detach(|| {
            self.workers
                .install(|| self.fields.par_iter_mut().for_each(Battle::run))
        });
    }

    /// Little-endian u32 rows [ticks, kills, leaks, done], in input order.
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        result_bytes(py, &self.fields)
    }
}

fn result_bytes<'py>(py: Python<'py>, fields: &[Field]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, 16 * fields.len(), |buf| {
        for (row, f) in buf.as_chunks_mut::<16>().0.iter_mut().zip(fields) {
            for (out, v) in row.as_chunks_mut::<4>().0.iter_mut().zip([
                f.ticks,
                f.killed,
                f.leaked,
                u32::from(f.reason.is_some()),
            ]) {
                out.copy_from_slice(&v.to_le_bytes());
            }
        }
        Ok(())
    })
}

/// Independent live fields resolved at battle granularity, preserving input order.
#[pyclass]
struct NativeFieldPool {
    pool: ThreadPool,
}

#[pymethods]
impl NativeFieldPool {
    #[new]
    fn new(threads: usize) -> PyResult<Self> {
        if threads == 0 {
            return Err(PyValueError::new_err("threads must be positive"));
        }
        Ok(Self {
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        })
    }
    // Only diagnostic builds expose boundary clocks. Load, rules and wire settlement
    // follow the same implementation as NativeFieldPool.resolve.
    #[cfg(feature = "profile-field")]
    fn timed_catalog(&self) -> PyResult<u64> {
        let start = std::time::Instant::now();
        ash_sim::raw_field::FieldCatalog::pinned().map_err(PyValueError::new_err)?;
        Ok(start.elapsed().as_nanos() as u64)
    }

    #[cfg(feature = "profile-field")]
    #[pyo3(signature = (fields, raw=false))]
    fn timed_field<'py>(
        &self,
        py: Python<'py>,
        fields: &Bound<'py, PyAny>,
        raw: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, [u64; 5])> {
        use std::time::Instant;
        let start = Instant::now();
        let fields: Vec<Vec<u8>> = fields.extract()?;
        if fields.len() != 1 {
            return Err(PyValueError::new_err(
                "timed_field expects a one-field batch",
            ));
        }
        let extract = start.elapsed().as_nanos() as u64;
        let (receipt, load, ticks, settle) = py
            .detach(|| {
                self.pool.install(|| {
                    let start = Instant::now();
                    let field = if raw {
                        ash_sim::raw_field::FieldCatalog::pinned()?.construct(&fields[0])?
                    } else {
                        ash_sim::field::Field::load(fields[0].as_slice(), "tick")?
                    };
                    let load = start.elapsed().as_nanos() as u64;
                    field
                        .timed_battle()
                        .map(|(bytes, ticks, settle)| (bytes, load, ticks, settle))
                })
            })
            .map_err(PyValueError::new_err)?;
        let start = Instant::now();
        let bytes = PyBytes::new(py, &receipt);
        let output = start.elapsed().as_nanos() as u64;
        Ok((bytes, [extract, load, ticks, settle, output]))
    }

    fn resolve<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<Vec<u8>>,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        self.resolve_with(py, fields, |raw| {
            ash_sim::field::Field::load(raw, "tick")?.run_battle()
        })
    }

    /// Construct fields from match options using the embedded static rules.
    fn resolve_raw<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<Vec<u8>>,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let catalog = ash_sim::raw_field::FieldCatalog::pinned().map_err(PyValueError::new_err)?;
        self.resolve_with(py, fields, |raw| catalog.construct(raw)?.run_battle())
    }

    fn resolve_opening<'py>(
        &self,
        py: Python<'py>,
        opening: &mut opening::NativeMatchOpening,
    ) -> PyResult<Bound<'py, PyBytes>> {
        opening.resolve_fields(py, Some(&self.pool))
    }

    fn finish_round<'py>(
        &self,
        py: Python<'py>,
        opening: &mut opening::NativeMatchOpening,
    ) -> PyResult<opening::RoundReply<'py>> {
        opening.complete_round(py, Some(&self.pool))
    }

    /// Reset a homogeneous group, including release of prior states in the pool.
    /// Finish every fallible validation before changing any Python-owned match.
    fn reset_openings<'py>(
        &self,
        py: Python<'py>,
        mode: &str,
        seeds: Vec<u32>,
        seats: usize,
        loadout: &[u8],
        previous: Vec<Option<PyRefMut<'py, opening::NativeMatchOpening>>>,
    ) -> PyResult<Vec<opening::ResetReply<'py>>> {
        if previous.len() != seeds.len() {
            return Err(PyValueError::new_err("expected one slot per seed"));
        }
        let prepared = py
            .detach(|| {
                self.pool.install(|| {
                    seeds
                        .into_par_iter()
                        .map(|seed| opening::Reset::prepare(mode, seed, seats, loadout))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .map_err(PyValueError::new_err)?;
        let mut replies = Vec::with_capacity(prepared.len());
        let mut retired = Vec::with_capacity(prepared.len());
        for (reset, slot) in prepared.into_iter().zip(previous) {
            let (reply, old) = reset.commit(py, slot)?;
            replies.push(reply);
            if let Some(old) = old {
                retired.push(old);
            }
        }
        if !retired.is_empty() {
            py.detach(|| self.pool.install(|| retired.into_par_iter().for_each(drop)));
        }
        Ok(replies)
    }

    fn step_drafts<'py>(
        &self,
        py: Python<'py>,
        mut openings: Vec<PyRefMut<'py, opening::NativeMatchOpening>>,
        actions: Vec<(usize, usize)>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        if openings.len() != actions.len() {
            return Err(PyValueError::new_err("expected one action per match"));
        }
        let matches: Vec<_> = openings.iter_mut().map(|guard| &mut guard.state).collect();
        let outcomes = py.detach(move || {
            self.pool.install(|| {
                matches
                    .into_par_iter()
                    .zip(actions)
                    .map(|(state, (seat, primary))| state.draft_step(seat, primary))
                    .collect::<Vec<_>>()
            })
        });
        outcomes
            .into_iter()
            .map(|outcome| {
                Ok(match outcome {
                    Ok(step) => opening::draft_reply(py, step).into_pyobject(py)?.into_any(),
                    Err(error) => pyo3::types::PyString::new(py, &error).into_any(),
                })
            })
            .collect()
    }

    fn step_preparations<'py>(
        &self,
        py: Python<'py>,
        mut openings: Vec<PyRefMut<'py, opening::NativeMatchOpening>>,
        actions: Vec<[i64; 3]>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        if openings.len() != actions.len() {
            return Err(PyValueError::new_err("expected one action per match"));
        }
        let matches: Vec<_> = openings.iter_mut().map(|guard| &mut **guard).collect();
        let outcomes = py.detach(move || {
            self.pool.install(|| {
                matches
                    .into_par_iter()
                    .zip(actions)
                    .map(|(opening, action)| opening.prep_action(action))
                    .collect::<Vec<_>>()
            })
        });
        Ok(outcomes
            .into_iter()
            .map(|outcome| match outcome {
                Ok(wire) => PyBytes::new(py, &wire).into_any(),
                Err(error) => pyo3::types::PyString::new(py, &error).into_any(),
            })
            .collect())
    }

    /// Each job advances all fields sharing one boss pool on a single match clock.
    fn resolve_boss<'py>(
        &self,
        py: Python<'py>,
        groups: Vec<Vec<u8>>,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        self.resolve_with(py, groups, |raw| {
            ash_sim::field::boss_group::BossGroup::load(raw)?.resolve()
        })
    }
}

impl NativeFieldPool {
    fn resolve_with<'py>(
        &self,
        py: Python<'py>,
        fields: Vec<Vec<u8>>,
        resolve: impl Fn(&[u8]) -> Result<Vec<u8>, String> + Sync + Send,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let rows: Result<Vec<Vec<u8>>, String> = py.detach(|| {
            self.pool.install(|| {
                fields
                    .par_iter()
                    .enumerate()
                    .map(|(idx, raw)| resolve(raw).map_err(|e| format!("field {idx}: {e}")))
                    .collect()
            })
        });
        Ok(rows
            .map_err(PyValueError::new_err)?
            .iter()
            .map(|row| PyBytes::new(py, row))
            .collect())
    }
}

#[pymodule]
fn ash_battle_batch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<opening::NativeMatchOpening>()?;
    m.add_class::<NativeFieldPool>()?;
    m.add_class::<BattleBatch>()?;
    m.add_class::<AsyncBattlePool>()?;
    m.add_class::<BattleSnapshot>()
}
