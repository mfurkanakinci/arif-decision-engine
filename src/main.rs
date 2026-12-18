mod arif;
mod openvino;

use clap::{Args, Parser, Subcommand};
use openvino::Session;
use std::{
    error::Error,
    fs,
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    time::Instant,
};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(
    name = "bilge-decision",
    version,
    about = "ARIF Decision 1 • OpenVINO CPU"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Read one JSON request from a file or stdin (-).
    Decide {
        #[command(flatten)]
        opts: Options,
        #[arg(long, default_value = "-")]
        input: PathBuf,
    },
    /// Load once and answer one JSON request per line.
    Stream {
        #[command(flatten)]
        opts: Options,
    },
    /// Read configuration metadata without running inference.
    Info {
        #[arg(long)]
        model: PathBuf,
    },
}
#[derive(Args)]
struct Options {
    /// Directory containing arif.xml, arif.bin, tokenizer.json and config.json.
    #[arg(long)]
    model: PathBuf,
    #[arg(long,default_value_t=0,value_parser=clap::value_parser!(i32).range(0..=1024))]
    threads: i32,
    #[arg(long,default_value_t=1536,value_parser=clap::value_parser!(u32).range(1..=1536))]
    max_seq: u32,
    /// Include private token IDs and model scores for diagnostics.
    #[arg(long)]
    trace: bool,
}

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn answer(
    engine: &mut Session,
    tok: &Tokenizer,
    text: &str,
    opts: &Options,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let req: arif::Request = serde_json::from_str(text)?;
    let x = req.encode(|s, special| {
        tok.encode(s, special)
            .map(|e| e.get_ids().iter().map(|&id| id as i32).collect())
            .map_err(|e| e.to_string())
    })?;
    if x.ids.len() > opts.max_seq as usize {
        return Err("Input exceeds --max-seq".into());
    }
    let logits = engine.forward(&x.ids, &x.positions)?;
    let answers = x.decode_with_temperatures(&logits, engine.temperatures)?;
    let mut out = serde_json::json!({"answers":answers,"seq_len":x.ids.len(),"latency_ms": start.elapsed().as_secs_f64()*1000.0,"backend":"OpenVINO CPU / CORTEX v47"});
    if opts.trace {
        out["trace"] = serde_json::json!({"input_ids":x.ids,"readout_locs":x.positions,"logits":logits.as_chunks::<255>().0.iter().map(|r|r.as_slice()).collect::<Vec<_>>()});
    }
    Ok(out)
}

fn main() -> Result<()> {
    let (opts, input) = match Cli::parse().command {
        Command::Decide { opts, input } => (opts, Some(input)),
        Command::Stream { opts } => (opts, None),
        Command::Info { model } => {
            let config: serde_json::Value =
                serde_json::from_slice(&fs::read(model.join("config.json"))?)?;
            println!(
                "{}",
                serde_json::json!({"engine":env!("CARGO_PKG_VERSION"),"model":config["model_revision"],"precision":config["cpu_precision"],"confidence_status":config["calibration_status"],"max_seq":arif::MAX_LEN})
            );
            return Ok(());
        }
    };
    let cfg = serde_json::from_slice(&fs::read(opts.model.join("config.json"))?)?;
    let mut tok =
        Tokenizer::from_file(opts.model.join("tokenizer.json")).map_err(|e| e.to_string())?;
    tok.with_padding(None);
    tok.with_truncation(None).map_err(|e| e.to_string())?;
    let mut engine = Session::open(
        &opts.model.join("arif.xml"),
        &cfg,
        opts.threads,
        opts.max_seq,
    )?;
    if let Some(path) = input {
        let mut text = String::new();
        if path.as_os_str() == "-" {
            io::stdin().read_to_string(&mut text)?;
        } else {
            text = fs::read_to_string(path)?;
        }
        println!("{}", answer(&mut engine, &tok, &text, &opts)?);
    } else {
        let mut out = io::stdout().lock();
        for line in io::stdin().lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row = answer(&mut engine, &tok, &line, &opts)
                .unwrap_or_else(|e| serde_json::json!({"error":e.to_string()}));
            writeln!(out, "{row}")?;
            out.flush()?;
        }
    }
    Ok(())
}
