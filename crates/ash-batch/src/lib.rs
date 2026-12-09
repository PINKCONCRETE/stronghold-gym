//! In-process batch of verified battle fixtures. No full-match or policy interface.
use ash_sim::{battle::Battle, data::Case};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use rayon::{ThreadPool, prelude::*};
use std::{collections::HashMap, path::PathBuf, sync::Arc};

type Field = Battle<Arc<Case>>;

#[pyclass(frozen, module = "ash_battle_batch")]
struct BattleSnapshot {
    fields: Vec<Field>,
}

#[pyclass(module = "ash_battle_batch")]
struct BattleBatch {
    fields: Vec<Field>,
    workers: Arc<ThreadPool>,
}

#[pymethods]
impl BattleBatch {
    #[new]
    fn new(protocol: PathBuf, scenarios: Vec<(usize, u32)>, threads: usize) -> PyResult<Self> {
        if threads == 0 || scenarios.is_empty() {
            return Err(PyValueError::new_err(
                "expected positive threads and a non-empty batch",
            ));
        }
        let mut cases = HashMap::new();
        let mut fields = Vec::with_capacity(scenarios.len());
        for (round, seed) in scenarios {
            if !matches!((round, seed), (1, 67 | 603) | (2, 43) | (3, 362)) {
                return Err(PyValueError::new_err(format!(
                    "unsupported battle fixture R{round} seed {seed}"
                )));
            }
            let case = match cases.entry((round, seed)) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let case = Case::load(&protocol, round, Some(seed))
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
    }

    fn save_state(&self) -> BattleSnapshot {
        BattleSnapshot {
            fields: self.fields.clone(),
        }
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
        PyBytes::new_with(py, 16 * self.fields.len(), |buf| {
            for (row, f) in buf.as_chunks_mut::<16>().0.iter_mut().zip(&self.fields) {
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
}

#[pymodule]
fn ash_battle_batch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BattleBatch>()?;
    m.add_class::<BattleSnapshot>()
}
