//! Acceptance rates of the slotmap updates at the production τ = 240 config,
//! and how many vertex evaluations go into accepted against rejected moves:
//! the upper bound on what a cheap pre-rejection stage could save.
//!
//!   cargo run --release --example acceptance -- <table.rmcvtab> [steps=2000000]

use nalgebra::Vector3;
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rmc_ab_initio::model_abinitio::AbInitioModel;
use rmc_ab_initio::vertex_table::VertexTable;
use rmc_core::mc::SteppingUpdateSet;
use rmc_diagmc::{Diagram, Model, update_set_fixed_tau, weight};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Counting(AbInitioModel, AtomicU64);

impl Model for Counting {
    fn n_branches(&self) -> usize {
        self.0.n_branches()
    }
    fn electron_energy(&self, k: Vector3<f64>) -> f64 {
        self.0.electron_energy(k)
    }
    fn phonon_energy(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.0.phonon_energy(q, nu)
    }
    fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, nu: usize) -> Complex64 {
        self.1.fetch_add(1, Relaxed);
        self.0.vertex(k, q, nu)
    }
    fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        self.0.propose_phonon(rng)
    }
    fn propose_phonon_pdf(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.0.propose_phonon_pdf(q, nu)
    }
    fn log_momentum_measure(&self) -> f64 {
        self.0.log_momentum_measure()
    }
    fn phonon_frequency_cutoff(&self) -> f64 {
        self.0.phonon_frequency_cutoff()
    }
    fn arc_weight_estimate(&self, q: Vector3<f64>, nu: usize) -> Option<f64> {
        // DELAYED=0 switches the two-stage acceptance off, for comparison.
        if std::env::var("DELAYED").as_deref() == Ok("0") {
            None
        } else {
            self.0.arc_weight_estimate(q, nu)
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let table = args.next().ok_or("usage: acceptance <table.rmcvtab> [steps]")?;
    let steps: u64 = args.next().map_or(Ok(2_000_000), |value| value.parse())?;
    let model = Arc::new(Counting(
        AbInitioModel::new(Arc::new(VertexTable::load(table)?)),
        AtomicU64::new(0),
    ));
    let mut diagram = Diagram::new(0.0, Vector3::zeros(), 240.0, 0, 256);
    let tail = diagram.tail;
    diagram.set_vertex_tau(tail, 240.0);
    weight::sync_cache(&mut diagram, model.as_ref());
    let mut updates = update_set_fixed_tau(model.clone())?;
    let seed = std::env::var("SEED").map_or(8, |s| s.parse().expect("SEED"));
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    SteppingUpdateSet::<Diagram, rand::rngs::StdRng>::prepare(&mut updates, &mut diagram)?;

    // Per update: [attempts, impossible, accepted, g in accepted, g in rejected].
    let names = ["change-internal-tau", "add-phonon", "remove-phonon"];
    let mut count = [[0u64; 5]; 3];
    let mut order_sum = 0;
    for step in 0..2 * steps {
        let before = model.1.load(Relaxed);
        let outcome = updates.select_and_step(&mut diagram, &mut rng)?;
        if step < steps {
            continue; // warmup
        }
        let row = &mut count[outcome.update_index];
        row[0] += 1;
        row[1] += outcome.impossible as u64;
        row[2] += outcome.accepted as u64;
        row[if outcome.accepted { 3 } else { 4 }] += model.1.load(Relaxed) - before;
        order_sum += diagram.order as u64;
    }
    println!("mean order {:.1}", order_sum as f64 / steps as f64);
    for (name, c) in names.iter().zip(count) {
        println!(
            "{name:20} attempts {:8}  impossible {:5.1}%  accepted {:5.1}%  g/attempt {:5.2}  g in rejected moves {:5.1}%",
            c[0],
            100.0 * c[1] as f64 / c[0] as f64,
            100.0 * c[2] as f64 / c[0] as f64,
            (c[3] + c[4]) as f64 / c[0] as f64,
            100.0 * c[4] as f64 / (c[3] + c[4]).max(1) as f64,
        );
    }
    let (acc, rej) = count.iter().fold((0, 0), |(a, r), c| (a + c[3], r + c[4]));
    println!(
        "g evaluations per step {:.2}, of which in rejected moves {:.1}%",
        (acc + rej) as f64 / steps as f64,
        100.0 * rej as f64 / (acc + rej) as f64
    );
    Ok(())
}
