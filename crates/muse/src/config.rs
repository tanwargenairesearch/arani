//! The text decoder's config, from a Hugging Face config.json (with the same defaults as
//! transformers and the Python engine).

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub sliding_window: usize,
    /// true: global layer (full attention, no positional encoding); false: sliding window + RoPE
    pub global: Vec<bool>,
    /// 0 = no RoPE on that layer
    pub rope_theta: Vec<f32>,
    pub qk_scale: f32,
    pub output_multiplier: f32,
    pub softcap: f32,
    pub eos_token_ids: Vec<u32>,
    pub quant_group: usize,
}

fn num(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

fn ids(v: Option<&Value>) -> Vec<u32> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect(),
        Some(x) => x.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        None => vec![],
    }
}

impl Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let d: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).context("config.json")?)?;
        let mut cfg = Self::from_json(&d)?;
        if let Ok(g) = std::fs::read_to_string(dir.join("generation_config.json")) {
            let g: Value = serde_json::from_str(&g)?;
            for e in ids(g.get("eos_token_id")) {
                if !cfg.eos_token_ids.contains(&e) {
                    cfg.eos_token_ids.push(e);
                }
            }
        }
        Ok(cfg)
    }

    pub fn from_json(d: &Value) -> Result<Self> {
        let t = d.get("text_config").unwrap_or(d);
        let need = |k: &str| num(t, k).map(|x| x as usize).with_context(|| format!("config: no {k}"));
        let n = need("num_hidden_layers")?;
        let rope = t.get("rope_parameters").cloned().unwrap_or(Value::Null);
        if let Some(kind) = rope.get("rope_type").and_then(Value::as_str) {
            if kind != "default" {
                bail!("unsupported rope_type {kind}");
            }
        }
        let theta = num(&rope, "rope_theta").or(num(t, "rope_theta")).unwrap_or(500_000.0) as f32;
        let global: Vec<bool> = match t.get("layer_types").and_then(Value::as_array) {
            Some(a) => a.iter().map(|x| x.as_str() == Some("full_attention")).collect(),
            None => (0..n).map(|i| (n - 1 - i) % 4 == 0).collect(),
        };
        let rope_theta = match t.get("layer_rope_theta").and_then(Value::as_array) {
            Some(a) => a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect(),
            None => global.iter().map(|&g| if g { 0.0 } else { theta }).collect(),
        };
        let quant = d.get("quantization_config");
        let quant_group = match quant {
            Some(q) if q.get("quant_method").and_then(Value::as_str) == Some("fractional_q4") => {
                num(q, "group_size").unwrap_or(256.0) as usize
            }
            Some(q) => bail!("unsupported quantization {q}"),
            None => bail!("only Meta's packed INT4 checkpoints are supported"),
        };
        if quant_group != 256 {
            bail!("the kernels assume 256-wide quantization groups, got {quant_group}");
        }
        let hidden = need("hidden_size")?;
        let heads = need("num_attention_heads")?;
        let head_dim = num(t, "head_dim").map(|x| x as usize).unwrap_or(hidden / heads);
        if head_dim % 64 != 0 {
            bail!("head_dim {head_dim} must be a multiple of 64");
        }
        let mut eos = ids(t.get("eos_token_id"));
        if eos.is_empty() {
            eos.push(200_001);
        }
        Ok(Self {
            vocab_size: need("vocab_size")?,
            hidden_size: hidden,
            intermediate_size: need("intermediate_size")?,
            num_layers: n,
            num_heads: heads,
            num_kv_heads: need("num_key_value_heads")?,
            head_dim,
            rms_norm_eps: num(t, "rms_norm_eps").unwrap_or(1e-5) as f32,
            post_norm_eps: num(t, "post_norm_eps").unwrap_or(1e-8) as f32,
            sliding_window: num(t, "sliding_window").unwrap_or(2048.0) as usize,
            global,
            rope_theta,
            qk_scale: num(t, "qk_scale_factor").unwrap_or(3.87) as f32,
            output_multiplier: num(t, "output_multiplier").unwrap_or(0.196_116_135_138_184_04) as f32,
            softcap: num(t, "final_logit_softcapping").unwrap_or(20.0) as f32,
            eos_token_ids: eos,
            quant_group,
        })
    }
}
