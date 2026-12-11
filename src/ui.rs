use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use comfy_table::{presets::UTF8_FULL_CONDENSED, Cell, Color, ContentArrangement, Table};
use crossterm::terminal;
use dialoguer::{theme::ColorfulTheme, Select};
use image::imageops::FilterType;
use reedline::{
    Completer, Prompt, PromptEditMode, PromptHistorySearch, PromptHistorySearchStatus, Span,
    Suggestion,
};

use crate::protocol::{
    DoctorResult, HitResult, InspectResult, ListResult, LoadResult, ModelEntry, StatusResult,
};

const COMMANDS: &[(&str, &str)] = &[
    ("/pull", "Inspect & download an image-classification model from Hugging Face"),
    ("/load", "Check VRAM, load model onto GPU/RAM, and run smoke test"),
    ("/hit", "Run classification on an image or directory (/hit <path> --n 5 --compact -r --json [file])"),
    ("/list", "List locally pulled models"),
    ("/status", "Show currently loaded model and GPU/VRAM status"),
    ("/doctor", "Check Python worker, ML packages, GPU/CUDA, and local registry"),
    ("/delete", "Delete a pulled model from local cache and registry"),
    ("/unload", "Unload the active model and free VRAM"),
    ("/help", "Show available commands"),
    ("/quit", "Exit anyvision"),
];

pub fn term_rule() -> String {
    let width = terminal::size().map(|(w, _)| w as usize).unwrap_or(80);
    let len = width.clamp(40, 100);
    "─".repeat(len)
}

pub fn print_bottom_rule() {
    println!("\x1b[38;5;240m{}\x1b[0m", term_rule());
}

pub fn print_banner() {
    println!("\x1b[1;36manyvision\x1b[0m \x1b[2mv0.1.0 — Hugging Face Vision CLI (Image Classification)\x1b[0m");
    println!("\x1b[2mType /help for commands, Tab to autocomplete, /quit to exit.\x1b[0m\n");
}

pub fn print_help() {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            Cell::new("Command").fg(Color::Cyan),
            Cell::new("Description").fg(Color::Cyan),
        ]);
    for (cmd, desc) in COMMANDS {
        table.add_row(vec![*cmd, *desc]);
    }
    println!("{table}");
}

/// Prompt that draws a horizontal line above the input line; combined with `print_bottom_rule()`
/// after submission, every command sits cleanly between two parallel lines.
pub struct TwoLinePrompt {
    pub active_model: Option<String>,
    pub active_device: Option<String>,
    pub active_vram_mb: Option<f64>,
}

impl Prompt for TwoLinePrompt {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        let rule = term_rule();
        let tag = match (&self.active_model, &self.active_device) {
            (Some(m), Some(d)) => {
                let short = m.split('/').next_back().unwrap_or(m);
                format!(" \x1b[2m[\x1b[32m{short}\x1b[0m\x1b[2m · {d}]\x1b[0m")
            }
            _ => String::new(),
        };
        Cow::Owned(format!("\x1b[38;5;240m{rule}\x1b[0m\n\x1b[1;36manyvision\x1b[0m{tag} \x1b[1;35m❯\x1b[0m "))
    }

    fn render_prompt_right(&self) -> Cow<'_, str> {
        match (&self.active_device, self.active_vram_mb) {
            (Some(dev), Some(mb)) if dev == "cuda" => {
                Cow::Owned(format!("\x1b[2mCUDA · {mb:.1} MB VRAM\x1b[0m"))
            }
            (Some(dev), _) => Cow::Owned(format!("\x1b[2m{}\x1b[0m", dev.to_uppercase())),
            _ => Cow::Borrowed("\x1b[2mready\x1b[0m"),
        }
    }

    fn render_prompt_indicator(&self, _edit_mode: PromptEditMode) -> Cow<'_, str> {
        Cow::Borrowed("")
    }

    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        Cow::Borrowed("... ")
    }

    fn render_prompt_history_search_indicator(
        &self,
        history_search: PromptHistorySearch,
    ) -> Cow<'_, str> {
        let prefix = match history_search.status {
            PromptHistorySearchStatus::Passing => "",
            PromptHistorySearchStatus::Failing => "failing ",
        };
        Cow::Owned(format!("({prefix}search: {}) ", history_search.term))
    }
}

pub struct SlashCompleter;

fn complete_models(partial: &str, start: usize, pos: usize) -> Vec<Suggestion> {
    #[derive(serde::Deserialize, Default)]
    struct RegistryFile {
        #[serde(default)]
        models: HashMap<String, ModelEntry>,
    }
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    let path = home.join(".anyvision").join("models.json");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let parsed: RegistryFile = serde_json::from_str(&raw).unwrap_or_default();
    let mut out = Vec::new();
    for m in parsed.models.values() {
        let label = format!("{} ({} · {})", m.model_id, m.dtype, m.num_labels);
        if m.alias.starts_with(partial) {
            out.push(Suggestion {
                value: m.alias.clone(),
                description: Some(label.clone()),
                style: None,
                extra: None,
                span: Span::new(start, pos),
                append_whitespace: true,
            });
        } else if m.model_id.starts_with(partial) {
            out.push(Suggestion {
                value: m.model_id.clone(),
                description: Some(label),
                style: None,
                extra: None,
                span: Span::new(start, pos),
                append_whitespace: true,
            });
        }
    }
    out.sort_by(|a, b| a.value.cmp(&b.value));
    out
}

fn complete_paths(partial: &str, start: usize, pos: usize) -> Vec<Suggestion> {
    let trimmed = partial.trim_start_matches(['"', '\'']);
    let (expanded, had_tilde) = if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            (home.join(rest).to_string_lossy().into_owned(), true)
        } else {
            (trimmed.to_string(), false)
        }
    } else if trimmed == "~" {
        if let Some(home) = dirs::home_dir() {
            (format!("{}/", home.display()), true)
        } else {
            (trimmed.to_string(), false)
        }
    } else {
        (trimmed.to_string(), false)
    };

    let (dir_to_read, file_prefix, dir_display_prefix) = if expanded.ends_with('/') || expanded.is_empty() {
        let d = if expanded.is_empty() { "." } else { expanded.as_str() };
        let disp = if trimmed.is_empty() { "" } else { trimmed };
        (PathBuf::from(d), "", disp.to_string())
    } else {
        let p = Path::new(&expanded);
        let parent = p.parent().filter(|par| !par.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let disp_parent = match trimmed.rfind('/') {
            Some(idx) => trimmed[..=idx].to_string(),
            None => String::new(),
        };
        (parent.to_path_buf(), fname, disp_parent)
    };

    let Ok(entries) = std::fs::read_dir(&dir_to_read) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') && !file_prefix.starts_with('.') {
            continue;
        }
        if !name.starts_with(file_prefix) {
            continue;
        }
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let suffix = if is_dir { "/" } else { "" };
        let mut val = format!("{dir_display_prefix}{name}{suffix}");
        if val.contains(' ') {
            val = format!("\"{val}\"");
        } else if !had_tilde && val.is_empty() {
            val = name;
        }
        out.push(Suggestion {
            value: val,
            description: Some(if is_dir { "directory" } else { "file" }.to_string()),
            style: None,
            extra: None,
            span: Span::new(start, pos),
            append_whitespace: !is_dir,
        });
    }
    out.sort_by(|a, b| a.value.cmp(&b.value));
    out
}

impl Completer for SlashCompleter {
    fn complete(&mut self, line: &str, pos: usize) -> Vec<Suggestion> {
        let prefix = &line[..pos];
        if !prefix.starts_with('/') {
            return Vec::new();
        }
        if let Some(space_idx) = prefix.find(' ') {
            let cmd = &prefix[..space_idx];
            let rest = &prefix[space_idx + 1..];
            // Complete only the first positional argument (not flags)
            if rest.contains(' ') && !rest.starts_with('"') && !rest.starts_with('\'') {
                return Vec::new();
            }
            let arg_start = space_idx + 1;
            return match cmd {
                "/load" | "/delete" => complete_models(rest, arg_start, pos),
                "/hit" => complete_paths(rest, arg_start, pos),
                _ => Vec::new(),
            };
        }
        COMMANDS
            .iter()
            .filter(|(cmd, _)| cmd.starts_with(prefix))
            .map(|(cmd, desc)| Suggestion {
                value: format!("{cmd} "),
                description: Some((*desc).to_string()),
                style: None,
                extra: None,
                span: Span::new(0, pos),
                append_whitespace: false,
            })
            .collect()
    }
}

pub fn prompt_format_choice(info: &InspectResult) -> anyhow::Result<String> {
    println!();
    println!(
        "\x1b[1mModel:\x1b[0m {}  \x1b[2m({} · {} labels · {})\x1b[0m",
        info.model_id, info.pipeline_tag, info.num_labels, info.weight_format
    );
    if info.gpu.available {
        println!(
            "\x1b[1mGPU:\x1b[0m   {}  \x1b[2m({:.1} MB free / {:.1} MB total)\x1b[0m",
            info.gpu.name.as_deref().unwrap_or("CUDA"),
            info.gpu.free_mb,
            info.gpu.total_mb
        );
    } else {
        println!("\x1b[1mGPU:\x1b[0m   None detected (will run on CPU/RAM)");
    }

    let items: Vec<String> = info
        .formats
        .iter()
        .map(|fmt| {
            let note = if fmt.supported { "" } else { " [unsupported on GPU]" };
            format!(
                "{:<4}  ~{:>6.1} MB VRAM  —  {}{}",
                fmt.dtype, fmt.est_vram_mb, fmt.label, note
            )
        })
        .collect();

    println!();
    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select target precision (↑/↓ + Enter)")
        .items(&items)
        .default(0)
        .interact()?;

    Ok(info.formats[selection].dtype.clone())
}

pub fn print_load_result(res: &LoadResult) {
    println!(
        "\x1b[1;32m✓ Ready:\x1b[0m {} on \x1b[1m{}\x1b[0m ({}) · input {}x{} · {} labels · smoke test {:.1} ms{}",
        res.model_id,
        res.device.to_uppercase(),
        res.dtype,
        res.input_size[0],
        res.input_size[1],
        res.num_labels,
        res.smoke_latency_ms,
        if res.device == "cuda" {
            format!(" · {:.1} MB VRAM", res.vram_mb)
        } else {
            String::new()
        }
    );
}

fn print_image_thumbnail(path: &str) {
    let Ok(img) = image::open(path) else {
        return;
    };
    let thumb = img.resize_exact(28, 14, FilterType::Triangle).to_rgb8();
    let (w, h) = thumb.dimensions();
    for y in (0..h).step_by(2) {
        let mut line = String::from("  ");
        for x in 0..w {
            let top = thumb.get_pixel(x, y);
            let bot = thumb.get_pixel(x, (y + 1).min(h - 1));
            line.push_str(&format!(
                "\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m▀",
                top[0], top[1], top[2], bot[0], bot[1], bot[2]
            ));
        }
        println!("{line}\x1b[0m");
    }
}

fn render_predictions_table(predictions: &[crate::protocol::Prediction]) {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            Cell::new("Rank").fg(Color::Cyan),
            Cell::new("Class ID").fg(Color::Cyan),
            Cell::new("Label").fg(Color::Cyan),
            Cell::new("Probability").fg(Color::Cyan),
            Cell::new("Confidence").fg(Color::Cyan),
        ]);

    for (idx, p) in predictions.iter().enumerate() {
        let pct = p.probability * 100.0;
        let filled = ((pct / 100.0) * 20.0).round() as usize;
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(20 - filled));
        let bar_color = if pct >= 70.0 {
            Color::Green
        } else if pct >= 25.0 {
            Color::Yellow
        } else {
            Color::DarkGrey
        };
        table.add_row(vec![
            Cell::new(format!("#{}", idx + 1)),
            Cell::new(p.id.to_string()),
            Cell::new(&p.label),
            Cell::new(format!("{pct:6.2}%")).fg(bar_color),
            Cell::new(bar).fg(bar_color),
        ]);
    }
    println!("{table}");
}

pub fn print_hit_result(res: &HitResult, compact: bool) {
    if !res.is_batch {
        if let Some(item) = res.results.first() {
            println!(
                "\n\x1b[1mInference:\x1b[0m {} \x1b[2m({} · {:.1} ms)\x1b[0m",
                item.file_path, res.device, res.latency_ms
            );
            print_image_thumbnail(&item.file_path);
            render_predictions_table(&item.predictions);
        }
        return;
    }

    println!(
        "\n\x1b[1mBatch Inference:\x1b[0m {} \x1b[2m({} · {} processed, {} skipped · {:.1} ms)\x1b[0m",
        res.target,
        res.device,
        res.results.len(),
        res.skipped.len(),
        res.latency_ms
    );

    if compact && !res.results.is_empty() {
        let mut table = Table::new();
        table
            .load_preset(UTF8_FULL_CONDENSED)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec![
                Cell::new("File").fg(Color::Cyan),
                Cell::new("Class ID").fg(Color::Cyan),
                Cell::new("Top-1 Label").fg(Color::Cyan),
                Cell::new("Confidence").fg(Color::Cyan),
            ]);

        for item in &res.results {
            let name = Path::new(&item.file_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&item.file_path);
            if let Some(top) = item.predictions.first() {
                table.add_row(vec![
                    name.to_string(),
                    top.id.to_string(),
                    top.label.clone(),
                    format!("{:6.2}%", top.probability * 100.0),
                ]);
            }
        }
        println!("{table}");
    } else {
        for item in &res.results {
            let name = Path::new(&item.file_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&item.file_path);
            println!("\n\x1b[1;36m▸ {name}\x1b[0m \x1b[2m({})\x1b[0m", item.file_path);
            render_predictions_table(&item.predictions);
        }
    }

    if !res.skipped.is_empty() {
        println!("\n\x1b[1;33mSkipped {} unsupported/corrupted file(s):\x1b[0m", res.skipped.len());
        for s in &res.skipped {
            let name = Path::new(&s.file_path)
                .file_name()
                .and_then(|v| v.to_str())
                .unwrap_or(&s.file_path);
            println!("  \x1b[33m• {name}:\x1b[0m {}", s.reason);
        }
    }
}

pub fn print_list_result(res: &ListResult) {
    if res.models.is_empty() {
        println!("\x1b[2mNo models pulled yet. Run `/pull google/vit-base-patch16-224` to get started.\x1b[0m");
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_header(vec!["Status", "Model ID", "Alias", "Dtype", "Labels", "Size"]);

    for m in &res.models {
        let active = res.loaded_model.as_deref() == Some(m.model_id.as_str());
        table.add_row(vec![
            if active { "● loaded" } else { "" }.to_string(),
            m.model_id.clone(),
            m.alias.clone(),
            m.dtype.clone(),
            m.num_labels.to_string(),
            format!("{:.1} MB", m.download_mb),
        ]);
    }
    println!("{table}");
}

pub fn print_status_result(res: &StatusResult) {
    if res.loaded {
        println!(
            "\x1b[1;32mLoaded:\x1b[0m {} on \x1b[1m{}\x1b[0m ({}) · {} labels · {:.1} MB VRAM · smoke {:.1} ms",
            res.model_id.as_deref().unwrap_or("-"),
            res.device.as_deref().unwrap_or("-").to_uppercase(),
            res.dtype.as_deref().unwrap_or("-"),
            res.num_labels,
            res.vram_mb,
            res.smoke_latency_ms
        );
    } else {
        println!("\x1b[2mNo model loaded.\x1b[0m");
    }
    if res.gpu.available {
        let used = (res.gpu.total_mb - res.gpu.free_mb).max(0.0);
        let ratio = if res.gpu.total_mb > 0.0 {
            (used / res.gpu.total_mb).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let filled = (ratio * 16.0).round() as usize;
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(16 - filled));
        println!(
            "\x1b[1mGPU:\x1b[0m {} [{bar}] {:.1} / {:.1} MB used ({:.1} MB free)",
            res.gpu.name.as_deref().unwrap_or("CUDA"),
            used,
            res.gpu.total_mb,
            res.gpu.free_mb
        );
    } else {
        println!("\x1b[1mGPU:\x1b[0m None (CPU mode)");
    }
}

pub fn print_doctor_result(res: &DoctorResult) {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            Cell::new("Check").fg(Color::Cyan),
            Cell::new("Value").fg(Color::Cyan),
        ]);

    table.add_row(vec!["Python", &format!("{} ({})", res.python_version, res.python_executable)]);
    table.add_row(vec!["PyTorch", &res.torch_version]);
    table.add_row(vec!["Transformers", &res.transformers_version]);
    table.add_row(vec!["HF Hub", &res.huggingface_hub_version]);
    table.add_row(vec!["Pillow", &res.pillow_version]);
    let gpu_str = if res.gpu.available {
        format!(
            "{} ({:.1} / {:.1} MB free, bf16={})",
            res.gpu.name.as_deref().unwrap_or("CUDA"),
            res.gpu.free_mb,
            res.gpu.total_mb,
            res.gpu.bf16_supported
        )
    } else {
        "None (CPU mode)".to_string()
    };
    table.add_row(vec!["CUDA / GPU", &gpu_str]);
    table.add_row(vec![
        "Registry",
        &format!("{} ({} pulled)", res.registry_path, res.pulled_models),
    ]);
    println!("{table}");
}
