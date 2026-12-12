//! amd-engine developer CLI: what the model file says, without the GPU (`USAGE`).
use std::io::Read;

const USAGE: &str = "\
amd-engine: look at the model file (no GPU involved)

  amd-engine [--model FILE] quant-check               compare tensor layout to UD-IQ4_XS
  amd-engine [--model FILE] info                      the model's configuration
  amd-engine [--model FILE] tokenize [--special] TEXT token ids of TEXT (TEXT - reads stdin)
  amd-engine [--model FILE] render < request.json     an OpenAI chat request as the rendered prompt
                                                      and its token ids
  amd-engine --help | --version

--model FILE  first shard of the model. Default: AMD_ENGINE_MODEL, else that file in ./models/,
              ~/.local/share/amd-engine/ or ~/Downloads/
";

fn fail(msg: &str) -> ! {
    eprintln!("amd-engine: {msg}");
    std::process::exit(2)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_arg = None;
    if args.first().is_some_and(|a| a == "--model") {
        if args.len() < 2 {
            fail("--model needs a value");
        }
        model_arg = Some(std::path::PathBuf::from(args.remove(1)));
        args.remove(0);
    }
    match args.first().map(String::as_str) {
        Some("info" | "tokenize" | "render" | "quant-check") => {}
        Some("--help" | "-h") => return print!("{USAGE}"),
        Some("--version") => return println!("amd-engine {}", env!("CARGO_PKG_VERSION")),
        Some(other) => fail(&format!("unknown command {other:?}; --help lists them")),
        None => {
            eprint!("{USAGE}");
            std::process::exit(2)
        }
    }
    let model_path = model_arg.unwrap_or_else(|| {
        model::gguf::locate::find_model().unwrap_or_else(|e| {
            eprintln!("amd-engine: {e}");
            std::process::exit(1)
        })
    });
    if args[0] == "quant-check" {
        let m = model::gguf::Model::open(&model_path).unwrap_or_else(|e| fail(&e.to_string()));
        model::Config::from_gguf(&m).unwrap_or_else(|e| fail(&e.to_string()));
        let mut count = 0;
        for diff in m.tensors().iter().filter_map(model::verify::mismatch) {
            println!("{diff}");
            count += 1;
        }
        println!("{} tensors, {count} layout mismatches", m.tensors().len());
        model::verify::check(&m).unwrap_or_else(|e| fail(&e.to_string()));
        println!("UD-IQ4_XS layout matches. Weight contents and inference were not tested.");
        return;
    }
    let w = model::Weights::open(&model_path).unwrap_or_else(|e| {
        eprintln!("cannot open model {}: {e}", model_path.display());
        std::process::exit(1)
    });
    let model_path = model_path.display();
    match args.first().map(String::as_str) {
        Some("info") => {
            let c = &w.cfg;
            println!("model    {model_path}");
            let census: Vec<String> = model::verify::census(&w.model)
                .iter()
                .map(|(ty, n)| format!("{n} {ty:?}"))
                .collect();
            println!("tensors  {}", census.join(", "));
            println!(
                "mtp      {}",
                model::verify::mtp_revision(&w.model, c.n_layer).name()
            );
            println!(
                "layers   {} trunk ({} GDN, {} attention) + MTP",
                c.n_layer,
                c.recurrent.iter().filter(|&&r| r).count(),
                c.recurrent.iter().filter(|&&r| !r).count()
            );
            println!(
                "embd     {}  heads {}/{} x {}  experts {} top-{} ff {}",
                c.n_embd,
                c.n_head,
                c.n_head_kv,
                c.head_dim,
                c.n_expert,
                c.n_expert_used,
                c.expert_ff
            );
            println!("tensors  {}  vocab {}", w.model.tensors().len(), c.vocab);
        }
        Some("tokenize") => {
            let special = args.iter().any(|a| a == "--special");
            let text = args
                .iter()
                .skip(1)
                .find(|a| *a != "--special")
                .cloned()
                .unwrap_or_else(|| "-".into());
            let text = if text == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).unwrap();
                s
            } else {
                text
            };
            let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
            println!("{:?}", tok.encode(&text, special));
        }
        Some("render") => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).unwrap();
            let req: serde_json::Value = serde_json::from_str(&s).expect("request JSON");
            let effort = req
                .get("reasoning_effort")
                .and_then(|e| e.as_str())
                .map(|e| {
                    template::Effort::parse(e).unwrap_or_else(|m| {
                        eprintln!("{m}");
                        std::process::exit(2)
                    })
                });
            let t = template::ChatTemplate::from_gguf(&w.model).unwrap();
            let tools = req.get("tools").map(template::normalize_tools);
            let prompt = t
                .render(
                    &template::normalize_messages(&req["messages"]),
                    tools.as_ref(),
                    effort,
                    true,
                )
                .unwrap_or_else(|e| {
                    eprintln!("template error: {e}");
                    std::process::exit(2)
                });
            let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
            let ids = tok.encode(&prompt, true);
            println!("{prompt}\n---\n{} tokens: {ids:?}", ids.len());
        }
        _ => unreachable!("commands are checked above"),
    }
}
