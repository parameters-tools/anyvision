mod commands;
mod protocol;
mod ui;
mod worker;

use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use reedline::{
    default_emacs_keybindings, ColumnarMenu, Emacs, FileBackedHistory, KeyCode, KeyModifiers,
    MenuBuilder, Reedline, ReedlineEvent, ReedlineMenu, Signal,
};

use crate::commands::{parse_command, Command};
use crate::protocol::{
    DeleteResult, DoctorResult, HitResult, InspectResult, ListResult, LoadResult, ModelEntry,
    PullResult, StatusResult, WorkerCommand,
};
use crate::ui::{
    print_banner, print_bottom_rule, print_doctor_result, print_help, print_hit_result,
    print_list_result, print_load_result, print_status_result, prompt_format_choice,
    SlashCompleter, TwoLinePrompt,
};
use crate::worker::WorkerClient;

fn read_local_registry(loaded_model: Option<String>) -> Result<ListResult> {
    #[derive(serde::Deserialize, Default)]
    struct RegistryFile {
        #[serde(default)]
        models: HashMap<String, ModelEntry>,
    }

    let Some(home) = dirs::home_dir() else {
        return Ok(ListResult {
            models: Vec::new(),
            loaded_model,
        });
    };
    let path = home.join(".anyvision").join("models.json");
    if !path.exists() {
        return Ok(ListResult {
            models: Vec::new(),
            loaded_model,
        });
    }

    let raw = std::fs::read_to_string(&path)?;
    let parsed: RegistryFile = serde_json::from_str(&raw).unwrap_or_default();
    let mut models: Vec<ModelEntry> = parsed.models.into_values().collect();
    models.sort_by(|a, b| a.model_id.cmp(&b.model_id));

    Ok(ListResult {
        models,
        loaded_model,
    })
}

fn ensure_worker(worker: &mut Option<WorkerClient>) -> Result<&mut WorkerClient> {
    if worker.is_none() {
        println!("\x1b[2mStarting ML engine...\x1b[0m");
        *worker = Some(WorkerClient::spawn()?);
    }
    Ok(worker.as_mut().expect("worker initialized"))
}

fn call_with_spinner(
    worker: &mut WorkerClient,
    cmd: WorkerCommand<'_>,
    initial_msg: &str,
) -> Result<serde_json::Value> {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("  {spinner:.cyan} {msg}")
            .unwrap_or_else(|_| ProgressStyle::default_spinner()),
    );
    pb.set_message(initial_msg.to_string());
    pb.enable_steady_tick(Duration::from_millis(80));

    let res = worker.call(cmd, |stage, msg| {
        if stage == "download_pct" {
            let parts: Vec<&str> = msg.splitn(4, '|').collect();
            if parts.len() == 4 {
                let pct: usize = parts[0].parse().unwrap_or(0).min(100);
                let filled = (pct * 20) / 100;
                let bar = format!("{}{}", "█".repeat(filled), "░".repeat(20 - filled));
                pb.set_message(format!(
                    "[downloading] [{bar}] {:3}% ({}/{} MB) {}",
                    pct, parts[1], parts[2], parts[3]
                ));
                return;
            }
        }
        if stage == "warn" {
            pb.suspend(|| {
                println!("  \x1b[33m[warn]\x1b[0m {msg}");
            });
        } else {
            pb.set_message(format!("[{stage}] {msg}"));
        }
    });

    pb.finish_and_clear();
    res
}

fn build_editor() -> Reedline {
    let completion_menu = Box::new(ColumnarMenu::default().with_name("completion_menu"));
    let mut keybindings = default_emacs_keybindings();
    keybindings.add_binding(
        KeyModifiers::NONE,
        KeyCode::Tab,
        ReedlineEvent::UntilFound(vec![
            ReedlineEvent::Menu("completion_menu".to_string()),
            ReedlineEvent::MenuNext,
        ]),
    );

    let mut editor = Reedline::create()
        .with_completer(Box::new(SlashCompleter))
        .with_menu(ReedlineMenu::EngineCompleter(completion_menu))
        .with_edit_mode(Box::new(Emacs::new(keybindings)));

    if let Some(home) = dirs::home_dir() {
        let dir = home.join(".anyvision");
        let _ = std::fs::create_dir_all(&dir);
        if let Ok(history) = FileBackedHistory::with_file(500, dir.join("history.txt")) {
            editor = editor.with_history(Box::new(history));
        }
    }

    editor
}

fn main() -> Result<()> {
    print_banner();

    let mut line_editor = build_editor();
    let mut prompt = TwoLinePrompt {
        active_model: None,
        active_device: None,
        active_vram_mb: None,
    };
    let mut worker: Option<WorkerClient> = None;

    loop {
        match line_editor.read_line(&prompt) {
            Ok(Signal::Success(buffer)) => {
                print_bottom_rule();

                let cmd = match parse_command(&buffer) {
                    Ok(Some(c)) => c,
                    Ok(None) => continue,
                    Err(e) => {
                        eprintln!("\x1b[1;31mError:\x1b[0m {e}");
                        continue;
                    }
                };

                match cmd {
                    Command::Help => print_help(),
                    Command::Quit => {
                        if let Some(mut w) = worker.take() {
                            w.shutdown();
                        }
                        println!("\x1b[2mBye!\x1b[0m");
                        break;
                    }
                    Command::Pull { model_id } => {
                        let res = (|| -> Result<()> {
                            let w = ensure_worker(&mut worker)?;
                            let val = call_with_spinner(
                                w,
                                WorkerCommand::Inspect {
                                    model_id: &model_id,
                                },
                                "Inspecting Hugging Face Hub...",
                            )?;
                            let info: InspectResult = serde_json::from_value(val)?;
                            let dtype = prompt_format_choice(&info)?;

                            let pull_val = call_with_spinner(
                                w,
                                WorkerCommand::Pull {
                                    model_id: &model_id,
                                    dtype: &dtype,
                                },
                                "Downloading model...",
                            )?;
                            let pulled: PullResult = serde_json::from_value(pull_val)?;
                            println!(
                                "\x1b[1;32m✓ Pulled:\x1b[0m {} (alias: \x1b[1m{}\x1b[0m · default dtype: {} · {} labels)",
                                pulled.model_id, pulled.alias, pulled.dtype, pulled.num_labels
                            );
                            println!(
                                "  \x1b[2mNext: run `/load {}`\x1b[0m",
                                pulled.alias
                            );
                            Ok(())
                        })();
                        if let Err(e) = res {
                            eprintln!("\x1b[1;31mPull failed:\x1b[0m {e}");
                        }
                    }
                    Command::Load { model, dtype } => {
                        let res = (|| -> Result<()> {
                            let w = ensure_worker(&mut worker)?;
                            let val = call_with_spinner(
                                w,
                                WorkerCommand::Load {
                                    model: &model,
                                    dtype: dtype.as_deref(),
                                },
                                "Checking VRAM & loading model...",
                            )?;
                            let loaded: LoadResult = serde_json::from_value(val)?;
                            prompt.active_model = Some(loaded.model_id.clone());
                            prompt.active_device = Some(loaded.device.clone());
                            prompt.active_vram_mb = Some(loaded.vram_mb);
                            print_load_result(&loaded);
                            Ok(())
                        })();
                        if let Err(e) = res {
                            eprintln!("\x1b[1;31mLoad failed:\x1b[0m {e}");
                        }
                    }
                    Command::Hit {
                        file_path,
                        top_n,
                        json_out,
                        compact,
                        recursive,
                    } => {
                        let res = (|| -> Result<()> {
                            let w = ensure_worker(&mut worker)?;
                            let val = call_with_spinner(
                                w,
                                WorkerCommand::Hit {
                                    file_path: &file_path,
                                    top_n,
                                    recursive,
                                },
                                "Running inference...",
                            )?;
                            let hit: HitResult = serde_json::from_value(val)?;
                            print_hit_result(&hit, compact);

                            if let Some(maybe_path) = json_out {
                                let out_path = match maybe_path {
                                    Some(p) => std::path::PathBuf::from(p),
                                    None => {
                                        let ts = std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .map(|d| d.as_secs())
                                            .unwrap_or(0);
                                        std::path::PathBuf::from(format!("anyvision_hit_{ts}.json"))
                                    }
                                };
                                if let Some(parent) = out_path.parent() {
                                    if !parent.as_os_str().is_empty() {
                                        std::fs::create_dir_all(parent)?;
                                    }
                                }
                                let json = serde_json::to_string_pretty(&hit)?;
                                std::fs::write(&out_path, json)?;
                                println!(
                                    "\x1b[1;32m✓ Saved JSON:\x1b[0m {}",
                                    out_path.display()
                                );
                            }
                            Ok(())
                        })();
                        if let Err(e) = res {
                            eprintln!("\x1b[1;31mInference failed:\x1b[0m {e}");
                        }
                    }
                    Command::List => {
                        match read_local_registry(prompt.active_model.clone()) {
                            Ok(list) => print_list_result(&list),
                            Err(e) => eprintln!("\x1b[1;31mList failed:\x1b[0m {e}"),
                        }
                    }
                    Command::Status => {
                        let res = (|| -> Result<()> {
                            let w = ensure_worker(&mut worker)?;
                            let val = call_with_spinner(w, WorkerCommand::Status, "Checking status...")?;
                            let status: StatusResult = serde_json::from_value(val)?;
                            print_status_result(&status);
                            Ok(())
                        })();
                        if let Err(e) = res {
                            eprintln!("\x1b[1;31mStatus failed:\x1b[0m {e}");
                        }
                    }
                    Command::Doctor => {
                        let res = (|| -> Result<()> {
                            let w = ensure_worker(&mut worker)?;
                            let val = call_with_spinner(w, WorkerCommand::Doctor, "Running diagnostics...")?;
                            let doc: DoctorResult = serde_json::from_value(val)?;
                            print_doctor_result(&doc);
                            Ok(())
                        })();
                        if let Err(e) = res {
                            eprintln!("\x1b[1;31mDoctor failed:\x1b[0m {e}");
                        }
                    }
                    Command::Delete { model } => {
                        let res = (|| -> Result<()> {
                            let w = ensure_worker(&mut worker)?;
                            let val = call_with_spinner(
                                w,
                                WorkerCommand::Delete {
                                    model: model.clone(),
                                },
                                "Deleting model...",
                            )?;
                            let del: DeleteResult = serde_json::from_value(val)?;
                            if del.was_loaded {
                                prompt.active_model = None;
                                prompt.active_device = None;
                                prompt.active_vram_mb = None;
                            }
                            println!(
                                "\x1b[1;32m✓ Deleted:\x1b[0m {} \x1b[2m(freed ~{:.1} MB)\x1b[0m",
                                del.model_id, del.freed_mb
                            );
                            Ok(())
                        })();
                        if let Err(e) = res {
                            eprintln!("\x1b[1;31mDelete failed:\x1b[0m {e}");
                        }
                    }
                    Command::Unload => {
                        if let Some(w) = worker.as_mut() {
                            match call_with_spinner(w, WorkerCommand::Unload, "Unloading model...") {
                                Ok(_) => {
                                    prompt.active_model = None;
                                    prompt.active_device = None;
                                    prompt.active_vram_mb = None;
                                    println!("\x1b[32m✓ Model unloaded and memory freed.\x1b[0m");
                                }
                                Err(e) => eprintln!("\x1b[1;31mUnload failed:\x1b[0m {e}"),
                            }
                        } else {
                            println!("\x1b[2mNo model is currently loaded.\x1b[0m");
                        }
                    }
                }
            }
            Ok(Signal::CtrlC) => {
                println!("\x1b[2m(Use /quit or Ctrl-D to exit)\x1b[0m");
            }
            Ok(Signal::CtrlD) => {
                if let Some(mut w) = worker.take() {
                    w.shutdown();
                }
                println!("\n\x1b[2mBye!\x1b[0m");
                break;
            }
            Err(err) => {
                eprintln!("\x1b[1;31mInput error:\x1b[0m {err}");
                break;
            }
        }
    }

    Ok(())
}
