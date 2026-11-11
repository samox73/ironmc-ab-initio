//! Feature-gated CubeCL GPU code for the ab-initio engine.
//!
//! `vertex_bench`: the vertex-dot microbenchmark — the GO/NO-GO
//! bandwidth measurement on `g(k,q,ν)` evaluation, validated against
//! `VertexTable::short_indices_capped`. Runtime selection mirrors
//! `rmc_frohlich::gpu::run`: CUDA > HIP > CPU by feature precedence.

pub mod kernel;
pub mod run;
pub mod table_fill;
pub mod vertex_bench;

#[cfg(feature = "gpu-cuda")]
pub type SelectedRuntime = cubecl::cuda::CudaRuntime;
#[cfg(all(feature = "gpu-hip", not(feature = "gpu-cuda")))]
pub type SelectedRuntime = cubecl::hip::HipRuntime;
#[cfg(all(
    feature = "gpu-cpu",
    not(feature = "gpu-hip"),
    not(feature = "gpu-cuda")
))]
pub type SelectedRuntime = cubecl::cpu::CpuRuntime;
