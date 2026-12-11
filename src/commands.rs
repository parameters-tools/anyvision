use anyhow::{bail, Result};

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Pull {
        model_id: String,
    },
    Load {
        model: String,
        dtype: Option<String>,
    },
    Hit {
        file_path: String,
        top_n: usize,
        json_out: Option<Option<String>>,
        compact: bool,
        recursive: bool,
    },
    List,
    Status,
    Doctor,
    Delete {
        model: String,
    },
    Unload,
    Help,
    Quit,
}

/// Split a command line into tokens, respecting single and double quotes.
fn tokenize(input: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => {
                quote = None;
            }
            Some(_) => {
                current.push(c);
            }
            None if c == '"' || c == '\'' => {
                quote = Some(c);
            }
            None if c.is_whitespace() => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            None => {
                current.push(c);
            }
        }
    }

    if quote.is_some() {
        bail!("Unclosed quote in command.");
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    Ok(tokens)
}

pub fn parse_command(input: &str) -> Result<Option<Command>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let tokens = tokenize(trimmed)?;
    if tokens.is_empty() {
        return Ok(None);
    }

    let cmd = tokens[0].to_lowercase();
    let args = &tokens[1..];

    match cmd.as_str() {
        "/pull" => {
            if args.len() != 1 {
                bail!("Usage: /pull <HF_MODEL> (e.g. /pull google/vit-base-patch16-224)");
            }
            Ok(Some(Command::Pull {
                model_id: args[0].clone(),
            }))
        }
        "/load" => {
            if args.is_empty() {
                bail!("Usage: /load <model_name> [--dtype fp16|bf16|fp32]");
            }
            let model = args[0].clone();
            let mut dtype = None;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--dtype" {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| anyhow::anyhow!("Missing value after --dtype"))?;
                    if !matches!(val.as_str(), "fp16" | "bf16" | "fp32") {
                        bail!("Invalid --dtype '{}'. Choose fp16, bf16, or fp32.", val);
                    }
                    dtype = Some(val.clone());
                    i += 2;
                } else {
                    bail!("Unknown flag '{}' for /load", args[i]);
                }
            }
            Ok(Some(Command::Load { model, dtype }))
        }
        "/hit" => {
            if args.is_empty() {
                bail!("Usage: /hit <file_or_dir> [--n 5] [--compact] [--recursive|-r] [--json [out.json]]");
            }
            let file_path = args[0].clone();
            let mut top_n: usize = 5;
            let mut json_out: Option<Option<String>> = None;
            let mut compact = false;
            let mut recursive = false;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--n" || args[i] == "-n" {
                    let val = args
                        .get(i + 1)
                        .ok_or_else(|| anyhow::anyhow!("Missing number after {}", args[i]))?;
                    top_n = val
                        .parse::<usize>()
                        .map_err(|_| anyhow::anyhow!("Invalid number for --n: '{}'", val))?;
                    if top_n == 0 {
                        bail!("--n must be at least 1.");
                    }
                    i += 2;
                } else if args[i] == "--compact" {
                    compact = true;
                    i += 1;
                } else if args[i] == "--recursive" || args[i] == "-r" {
                    recursive = true;
                    i += 1;
                } else if args[i] == "--json" {
                    if let Some(next) = args.get(i + 1) {
                        if !next.starts_with('-') {
                            json_out = Some(Some(next.clone()));
                            i += 2;
                            continue;
                        }
                    }
                    json_out = Some(None);
                    i += 1;
                } else {
                    bail!("Unknown flag '{}' for /hit", args[i]);
                }
            }
            Ok(Some(Command::Hit {
                file_path,
                top_n,
                json_out,
                compact,
                recursive,
            }))
        }
        "/list" => Ok(Some(Command::List)),
        "/status" => Ok(Some(Command::Status)),
        "/doctor" => Ok(Some(Command::Doctor)),
        "/delete" => {
            if args.len() != 1 {
                bail!("Usage: /delete <model_name> (e.g. /delete vit-base-patch16-224)");
            }
            Ok(Some(Command::Delete {
                model: args[0].clone(),
            }))
        }
        "/unload" => Ok(Some(Command::Unload)),
        "/help" => Ok(Some(Command::Help)),
        "/quit" | "/exit" => Ok(Some(Command::Quit)),
        _ => bail!("Unknown command '{}'. Type /help for available commands.", tokens[0]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pull() {
        assert_eq!(
            parse_command("/pull google/vit-base-patch16-224").unwrap(),
            Some(Command::Pull {
                model_id: "google/vit-base-patch16-224".into()
            })
        );
    }

    #[test]
    fn parses_load_with_dtype() {
        assert_eq!(
            parse_command("/load vit-base-patch16-224 --dtype bf16").unwrap(),
            Some(Command::Load {
                model: "vit-base-patch16-224".into(),
                dtype: Some("bf16".into())
            })
        );
    }

    #[test]
    fn parses_hit_quoted_path_and_n() {
        assert_eq!(
            parse_command(r#"/hit "/tmp/my cat.jpg" --n 3"#).unwrap(),
            Some(Command::Hit {
                file_path: "/tmp/my cat.jpg".into(),
                top_n: 3,
                json_out: None,
                compact: false,
                recursive: false,
            })
        );
    }

    #[test]
    fn parses_hit_with_json_auto_and_explicit() {
        assert_eq!(
            parse_command("/hit ./imgs --json --compact -r").unwrap(),
            Some(Command::Hit {
                file_path: "./imgs".into(),
                top_n: 5,
                json_out: Some(None),
                compact: true,
                recursive: true,
            })
        );
        assert_eq!(
            parse_command("/hit ./imgs --json out.json --n 3 --recursive").unwrap(),
            Some(Command::Hit {
                file_path: "./imgs".into(),
                top_n: 3,
                json_out: Some(Some("out.json".into())),
                compact: false,
                recursive: true,
            })
        );
    }

    #[test]
    fn parses_doctor() {
        assert_eq!(parse_command("/doctor").unwrap(), Some(Command::Doctor));
    }

    #[test]
    fn parses_delete() {
        assert_eq!(
            parse_command("/delete vit-base-patch16-224").unwrap(),
            Some(Command::Delete {
                model: "vit-base-patch16-224".into()
            })
        );
        assert!(parse_command("/delete").is_err());
    }

    #[test]
    fn rejects_invalid_n() {
        assert!(parse_command("/hit cat.jpg --n 0").is_err());
    }
}
