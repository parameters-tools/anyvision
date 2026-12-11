use std::borrow::Cow;
use std::io::{self, Write};

use comfy_table::{presets::UTF8_FULL_CONDENSED, Cell, Color, ContentArrangement, Table};
use crossterm::terminal;
use reedline::{
    Completer, Prompt, PromptEditMode, PromptHistorySearch, PromptHistorySearchStatus, Span,
    Suggestion,
};

use crate::protocol::{HitResult, InspectResult, ListResult, LoadResult, StatusResult};

const COMMANDS: &[(&str, &str)] = &[
    ("/pull", "Inspect & download an image-classification model from Hugging Face"),
    ("/load", "Check VRAM, load model onto GPU/RAM, and run smoke test"),
    ("/hit", "Run classification on an image or directory (/hit <path> --n 5 --json [file])"),
    ("/list", "List locally pulled models"),
    ("/status", "Show currently loaded model and GPU/VRAM status"),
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
        Cow::Borrowed("")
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

impl Completer for SlashCompleter {
    fn complete(&mut self, line: &str, pos: usize) -> Vec<Suggestion> {
        let prefix = &line[..pos];
        if !prefix.starts_with('/') || prefix.contains(' ') {
            return Vec::new();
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

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_header(vec!["#", "Precision", "Est. VRAM", "Notes"]);

    for (idx, fmt) in info.formats.iter().enumerate() {
        let status = if fmt.supported { "" } else { " (unsupported on this GPU)" };
        table.add_row(vec![
            format!("{}", idx + 1),
            fmt.dtype.clone(),
            format!("{:.1} MB", fmt.est_vram_mb),
            format!("{}{}", fmt.label, status),
        ]);
    }
    println!("{table}");
    print!("Select format [1-{} or press Enter for fp16]: ", info.formats.len());
    io::stdout().flush()?;

    let mut choice = String::new();
    io::stdin().read_line(&mut choice)?;
    let trimmed = choice.trim();

    if trimmed.is_empty() {
        return Ok("fp16".to_string());
    }
    if let Ok(num) = trimmed.parse::<usize>() {
        if let Some(fmt) = info.formats.get(num.saturating_sub(1)) {
            return Ok(fmt.dtype.clone());
        }
    }
    if matches!(trimmed, "fp16" | "bf16" | "fp32") {
        return Ok(trimmed.to_string());
    }
    println!("\x1b[33mUnrecognized choice '{}', defaulting to fp16.\x1b[0m", trimmed);
    Ok("fp16".to_string())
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
        table.add_row(vec![
            format!("#{}", idx + 1),
            p.id.to_string(),
            p.label.clone(),
            format!("{pct:6.2}%"),
            bar,
        ]);
    }
    println!("{table}");
}

pub fn print_hit_result(res: &HitResult) {
    if !res.is_batch {
        if let Some(item) = res.results.first() {
            println!(
                "\n\x1b[1mInference:\x1b[0m {} \x1b[2m({} · {:.1} ms)\x1b[0m",
                item.file_path, res.device, res.latency_ms
            );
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

    for item in &res.results {
        let name = std::path::Path::new(&item.file_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&item.file_path);
        println!("\n\x1b[1;36m▸ {name}\x1b[0m \x1b[2m({})\x1b[0m", item.file_path);
        render_predictions_table(&item.predictions);
    }

    if !res.skipped.is_empty() {
        println!("\n\x1b[1;33mSkipped {} unsupported/corrupted file(s):\x1b[0m", res.skipped.len());
        for s in &res.skipped {
            let name = std::path::Path::new(&s.file_path)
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
        println!(
            "\x1b[1mGPU:\x1b[0m {} ({:.1} MB free / {:.1} MB total)",
            res.gpu.name.as_deref().unwrap_or("CUDA"),
            res.gpu.free_mb,
            res.gpu.total_mb
        );
    } else {
        println!("\x1b[1mGPU:\x1b[0m None (CPU mode)");
    }
}
