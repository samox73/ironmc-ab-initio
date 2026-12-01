//! Loading and pre-flight checking of a run's [`DiagConfig`].
//!
//! Configs are YAML (so they can carry comments); JSON is a YAML subset, so
//! the older `.json` configs and job-dir snapshots load through the same
//! parser. Unknown keys are an error (`deny_unknown_fields` on the struct).
//!
//! [`check`] is what `check-config` runs before a job is queued. It calls the
//! engines' own validation functions, so a config that passes cannot be
//! rejected by the run for the same reason later.

use std::path::Path;

use nalgebra::Vector3;
use rmc_diagmc::DiagConfig;

use crate::dump::same_trajectory;
use crate::flat::batched::validate_batched;

type BoxResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Which engine a config is meant for; their config rules differ (the
/// batched engines accept `n_batches = 1` and need `chains` pinned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// `run-cpu`, the slotmap engine.
    Slotmap,
    /// `run-flat` and `run-gpu`, the batched engines.
    Batched,
}

impl std::str::FromStr for Engine {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "cpu" => Ok(Self::Slotmap),
            "flat" | "gpu" => Ok(Self::Batched),
            other => Err(format!("unknown engine '{other}' (expected cpu, flat, or gpu)")),
        }
    }
}

pub fn load(path: impl AsRef<Path>) -> BoxResult<DiagConfig> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)
        .map_err(|error| format!("failed to read config '{}': {error}", path.display()))?;
    serde_saphyr::from_slice(&bytes)
        .map_err(|error| format!("invalid config '{}': {error}", path.display()).into())
}

/// `p` is a point of the `n³` momentum grid (fractional coordinates).
fn on_grid(p: Vector3<f64>, n: usize) -> bool {
    p.iter().all(|x| {
        let scaled = x * n as f64;
        (scaled - scaled.round()).abs() < 1e-9
    })
}

/// What a submission adds to the config file.
#[derive(Default)]
pub struct Submission<'a> {
    /// Independent MC ranks of the job.
    pub ranks: u64,
    /// Table grid `n`; with it, the external momentum must be a grid point.
    pub grid: Option<usize>,
    /// `--p-ext` override of the run, applied before checking.
    pub p_ext: Option<Vector3<f64>>,
    /// The config the run dir was built with so far: this one must continue
    /// its trajectory (only `max_steps` may differ).
    pub against: Option<&'a Path>,
}

/// Everything that can be decided about a config without starting the run.
pub fn check(path: &Path, engine: Engine, submission: &Submission) -> BoxResult<DiagConfig> {
    let config = load(path)?;
    if let Some(previous) = submission.against {
        let previous_config = load(previous)?;
        if !same_trajectory(&previous_config, &config) {
            let (old, new) =
                (serde_json::to_value(&previous_config)?, serde_json::to_value(&config)?);
            let changed: Vec<String> = new
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(key, value)| *key != "max_steps" && old.get(key.as_str()) != Some(value))
                .map(|(key, value)| format!("{key}: {} -> {value}", old[key.as_str()]))
                .collect();
            return Err(format!(
                "'{}' does not continue the run built with '{}' (only max_steps may change): {}",
                path.display(),
                previous.display(),
                changed.join(", ")
            )
            .into());
        }
    }
    let mut config = config;
    if let Some(p_ext) = submission.p_ext {
        config.p_ext = p_ext;
    }
    match engine {
        Engine::Slotmap => config.validate()?,
        Engine::Batched => validate_batched(&config)?,
    }
    // rank r takes chain ids from r * chains: auto-sized chains (0) would give
    // every rank the same RNG streams.
    if submission.ranks > 1 && config.chains == 0 {
        return Err("a multi-rank run must pin `chains` (0 = auto-size would give every rank \
                    the same chain ids, hence identical RNG streams)"
            .into());
    }
    if let Some(n) = submission.grid
        && !on_grid(config.p_ext, n)
    {
        let p = config.p_ext;
        return Err(
            format!("p_ext = [{}, {}, {}] is not a point of the {n}³ grid", p.x, p.y, p.z).into()
        );
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    const YAML: &str = "\
# a comment, the reason configs are YAML
mu: 0.0
p_ext: [0.0, 0.0, 0.0]
max_tau: 240   # integer literal for an f64 field
num_bins: 80
min_order: 0
max_order: 500
tau_fit: 120.0
seed: 12
chains: 8192
max_steps: 1000000
warmup_steps: 1200000
steps_per_cycle: 10
n_batches: 1
fixed_tau: true
";

    fn write(name: &str, text: &str) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("rmc-diag-config-{}-{name}", std::process::id()));
        std::fs::write(&path, text).unwrap();
        path
    }

    fn message(result: BoxResult<DiagConfig>) -> String {
        result.unwrap_err().to_string()
    }

    #[test]
    fn yaml_and_json_load_to_the_same_config() {
        let yaml = load(write("a.yaml", YAML)).unwrap();
        assert_eq!(yaml.max_tau, 240.0);
        let json = load(write("a.json", &serde_json::to_string_pretty(&yaml).unwrap())).unwrap();
        assert_eq!(yaml, json);
    }

    #[test]
    fn check_rejects_what_the_run_would() {
        let path = write("b.yaml", YAML);
        let one_rank = Submission { ranks: 1, ..Default::default() };
        // n_batches = 1 is a batched-engine config, not a slotmap one.
        assert!(check(&path, Engine::Batched, &one_rank).is_ok());
        assert!(message(check(&path, Engine::Slotmap, &one_rank)).contains("n_batches"));

        let typo = write("typo.yaml", &YAML.replace("chains:", "chanis:"));
        assert!(message(check(&typo, Engine::Batched, &one_rank)).contains("chanis"));

        let auto = write(
            "auto.yaml",
            &YAML.replace("chains: 8192", "chains: 0").replace("n_batches: 1", "n_batches: 20"),
        );
        assert!(check(&auto, Engine::Slotmap, &one_rank).is_ok());
        let five_ranks = Submission { ranks: 5, ..Default::default() };
        assert!(message(check(&auto, Engine::Slotmap, &five_ranks)).contains("pin `chains`"));

        let off_grid = Submission {
            ranks: 1,
            grid: Some(20),
            p_ext: Some(Vector3::new(0.05, 0.0, 0.07)),
            ..Default::default()
        };
        assert!(message(check(&path, Engine::Batched, &off_grid)).contains("20³ grid"));
        let on_grid = Submission { p_ext: Some(Vector3::new(0.05, 0.0, 0.05)), ..off_grid };
        assert!(check(&path, Engine::Batched, &on_grid).is_ok());
    }

    #[test]
    fn check_against_allows_only_a_longer_schedule() {
        let previous = write("prev.yaml", YAML);
        let longer =
            write("longer.yaml", &YAML.replace("max_steps: 1000000", "max_steps: 4000000"));
        let other = write(
            "other.yaml",
            &YAML.replace("max_tau: 240", "max_tau: 60").replace("tau_fit: 120.0", "tau_fit: 30.0"),
        );
        let against = Submission { ranks: 1, against: Some(&previous), ..Default::default() };
        assert!(check(&longer, Engine::Batched, &against).is_ok());
        let error = message(check(&other, Engine::Batched, &against));
        assert!(error.contains("max_tau: 240.0 -> 60.0") && error.contains("tau_fit"), "{error}");
    }
}
