//! Trainer: builds the LLaMA-Factory dataset and launches QLoRA training.
//! Shells out to `llamafactory-cli train` — the training stack (ROCm torch,
//! bitsandbytes, PEFT) stays pinned outside this repo.

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use serde_json::json;

use crate::config::Config;
use crate::curator::{build_dataset, build_preference_dataset, curate};
use crate::store::Store;

pub fn prepare_dataset(store: &Store, cfg: &Config) -> Result<(String, String, i64)> {
    curate(store, cfg)?;
    build_dataset(store, cfg)
}

pub fn train(
    store: &Store,
    cfg: &Config,
    dataset_version: Option<&str>,
    pref: bool,
) -> Result<serde_json::Value> {
    let (dataset_version, ds_path, n) = match dataset_version {
        Some(v) => {
            let (path, n) = store.dataset(v)?.context("dataset not found")?;
            if n == 0 {
                anyhow::bail!("dataset {v} is empty");
            }
            (v.to_string(), path, n)
        }
        None => {
            if pref {
                build_preference_dataset(store, cfg)?
            } else {
                prepare_dataset(store, cfg)?
            }
        }
    };

    let parent = store.current_version()?;
    let parent_v = parent.map(|p| p.version);
    let new_version = store.next_version_id("m_")?;
    let out_dir = format!("{}/adapters_{new_version}", cfg.paths.workdir);

    // Materialize LLaMA-Factory config with output_dir and dataset_dir.
    let lf_cfg_path = Path::new(&cfg.training.config);
    let mut lf_cfg: serde_yaml::Value = serde_yaml::from_str(
        &std::fs::read_to_string(lf_cfg_path)
            .with_context(|| format!("reading {}", lf_cfg_path.display()))?,
    )?;
    if let serde_yaml::Value::Mapping(ref mut m) = lf_cfg {
        m.insert(
            serde_yaml::Value::String("output_dir".into()),
            serde_yaml::Value::String(out_dir.clone()),
        );
        m.insert(
            serde_yaml::Value::String("dataset_dir".into()),
            serde_yaml::Value::String(format!("{}/lf-data", cfg.paths.workdir)),
        );
        if pref {
            // SFT base config -> preference training. ORPO needs no reference
            // model, which is what makes it fit an 8 GB student GPU.
            m.insert(serde_yaml::Value::String("stage".into()), "dpo".into());
            m.insert(serde_yaml::Value::String("pref_loss".into()), "orpo".into());
            m.insert(serde_yaml::Value::String("pref_beta".into()), 0.1.into());
            m.insert(serde_yaml::Value::String("dataset".into()), "selfed_pref".into());
            m.insert(
                serde_yaml::Value::String("learning_rate".into()),
                1.0e-5.into(),
            );
        }
    }
    let cfg_path = format!("{}/lf_{new_version}.yaml", cfg.paths.workdir);
    std::fs::create_dir_all(&cfg.paths.workdir)?;
    std::fs::write(&cfg_path, serde_yaml::to_string(&lf_cfg)?)?;

    // Write dataset_info.json for LLaMA-Factory.
    let data_dir = Path::new(&cfg.paths.workdir).join("lf-data");
    std::fs::create_dir_all(&data_dir)?;
    let file_name = Path::new(&ds_path)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    // LLaMA-Factory resolves file_name relative to dataset_dir; make sure the
    // dataset actually lives there (build_dataset writes it into workdir root).
    std::fs::copy(&ds_path, data_dir.join(&file_name))
        .with_context(|| format!("copying dataset into {}/lf-data", cfg.paths.workdir))?;
    // build_dataset emits sharegpt records: {"conversations": [{"from": "human"|"gpt", "value": ...}]}
    // preference records are alpaca-style {prompt, chosen, rejected}; LLaMA-Factory
    // loads them under stage="rm", hence ranking=true. The column map is explicit
    // because LLaMA-Factory's alpaca defaults are prompt="instruction" and
    // chosen/rejected=None; specifying `columns` resets every unlisted column to
    // None, so all three we use must be listed.
    let info = if pref {
        json!({"selfed_pref": {
            "file_name": file_name,
            "ranking": true,
            "columns": {
                "prompt": "prompt",
                "chosen": "chosen",
                "rejected": "rejected"
            }
        }})
    } else {
        json!({"selfed_pool": {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt"
            }
        }})
    };
    std::fs::write(
        data_dir.join("dataset_info.json"),
        serde_json::to_string_pretty(&info)?,
    )?;

    let status = Command::new("llamafactory-cli")
        .arg("train")
        .arg(&cfg_path)
        .env("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
        .status()
        .context("launching llamafactory-cli (is LLaMA-Factory installed?)")?;
    if !status.success() {
        anyhow::bail!("llamafactory-cli exited with {status}");
    }

    let meta = json!({
        "dataset_version": dataset_version,
        "n_examples": n,
        "parent": parent_v,
        "config": cfg_path,
        "output_dir": out_dir,
    });
    store.add_model_version(
        &new_version,
        "lora",
        &out_dir,
        parent_v.as_deref(),
        Some(&dataset_version),
        &meta,
    )?;
    eprintln!("trainer: trained {new_version} from dataset {dataset_version} ({n} examples)");
    Ok(meta)
}
