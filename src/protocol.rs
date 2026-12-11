use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
#[allow(dead_code)]
pub enum WorkerCommand<'a> {
    Ping,
    Inspect {
        model_id: &'a str,
    },
    Pull {
        model_id: &'a str,
        dtype: &'a str,
    },
    Load {
        model: &'a str,
        dtype: Option<&'a str>,
    },
    Hit {
        file_path: &'a str,
        top_n: usize,
        recursive: bool,
    },
    List,
    Status,
    Doctor,
    Delete {
        model: String,
    },
    Unload,
    Shutdown,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    Progress {
        id: u64,
        stage: String,
        message: String,
    },
    Ok {
        id: u64,
        data: Value,
    },
    Error {
        id: u64,
        error: String,
    },
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct GpuInfo {
    pub available: bool,
    pub name: Option<String>,
    pub free_mb: f64,
    pub total_mb: f64,
    pub bf16_supported: bool,
}

#[derive(Debug, Deserialize)]
pub struct FormatOption {
    pub dtype: String,
    pub label: String,
    pub est_vram_mb: f64,
    pub supported: bool,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct InspectResult {
    pub model_id: String,
    pub pipeline_tag: String,
    pub architectures: Vec<String>,
    pub num_labels: usize,
    pub weight_format: String,
    pub download_mb: f64,
    pub gpu: GpuInfo,
    pub formats: Vec<FormatOption>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct PullResult {
    pub model_id: String,
    pub alias: String,
    pub dtype: String,
    pub local_path: String,
    pub num_labels: usize,
    pub download_mb: f64,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct LoadResult {
    pub model_id: String,
    pub device: String,
    pub dtype: String,
    pub vram_mb: f64,
    pub est_vram_mb: f64,
    pub num_labels: usize,
    pub input_size: [usize; 2],
    pub smoke_latency_ms: f64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Prediction {
    pub id: usize,
    pub label: String,
    pub probability: f64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ImageHit {
    pub file_path: String,
    pub predictions: Vec<Prediction>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SkippedFile {
    pub file_path: String,
    pub reason: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[allow(dead_code)]
pub struct HitResult {
    pub model_id: String,
    pub target: String,
    pub is_batch: bool,
    pub device: String,
    pub latency_ms: f64,
    pub results: Vec<ImageHit>,
    pub skipped: Vec<SkippedFile>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct ModelEntry {
    pub model_id: String,
    pub alias: String,
    pub dtype: String,
    pub num_labels: usize,
    pub download_mb: f64,
    pub weight_format: String,
}

#[derive(Debug, Deserialize)]
pub struct ListResult {
    pub models: Vec<ModelEntry>,
    pub loaded_model: Option<String>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct DoctorResult {
    pub python_executable: String,
    pub python_version: String,
    pub torch_version: String,
    pub transformers_version: String,
    pub huggingface_hub_version: String,
    pub pillow_version: String,
    pub cuda_available: bool,
    pub gpu: GpuInfo,
    pub registry_path: String,
    pub pulled_models: usize,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct DeleteResult {
    pub model_id: String,
    pub alias: String,
    pub freed_mb: f64,
    pub was_loaded: bool,
}

#[derive(Debug, Deserialize)]
pub struct StatusResult {
    pub loaded: bool,
    pub model_id: Option<String>,
    pub device: Option<String>,
    pub dtype: Option<String>,
    pub vram_mb: f64,
    pub num_labels: usize,
    pub smoke_latency_ms: f64,
    pub gpu: GpuInfo,
}
