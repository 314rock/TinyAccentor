//! Zero-dependency binary reader for `.tacc2` (`TACCST2\0`, Stage 1+2)
//! and unified `.tacc` / `.tacc3` (`TACCST3\0`, Stage 1+2+3).

use crate::char_cnn::{CharStressCnn, LayerNorm1d, QConv1d, ResBlock};
use crate::context::{
    Backbone, BiGruLayer, GruDirWeights, LinearLayer, Ln1d, QEmb, RoutingConfig,
    Stage3ContextualModel, Stage3Vocab, TxBlock, WeightStorage,
};
use crate::dict::{ExceptionTable, HomographTable};
use std::collections::HashMap;

pub struct Stage2Bundle {
    pub cnn: CharStressCnn,
    pub exceptions: ExceptionTable,
    pub homographs: HomographTable,
    pub context: Option<Stage3ContextualModel>,
}

#[derive(Debug)]
struct TensorDesc {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or("EOF reading u32")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Minimal zero-dep JSON value parser strictly for `.tacc` / `.tacc2` metadata.
#[derive(Debug, Clone)]
enum JVal {
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(HashMap<String, JVal>),
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        let ch = *self.b.get(self.i).ok_or("unexpected EOF in JSON")?;
        match ch {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b'-' | b'0'..=b'9' => Ok(JVal::Num(self.parse_num()?)),
            _ => Err(format!("unexpected JSON char {:?}", ch as char)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".to_string());
        }
        self.i += 1;
        let mut out = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return String::from_utf8(out).map_err(|e| e.to_string());
            }
            if c == b'\\' {
                let esc = *self.b.get(self.i).ok_or("EOF in JSON escape")?;
                self.i += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(
                            self.b.get(self.i..self.i + 4).ok_or("EOF in \\u escape")?,
                        )
                        .map_err(|e| e.to_string())?;
                        self.i += 4;
                        let cp = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        let ch = char::from_u32(cp).ok_or("invalid unicode codepoint")?;
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        s.parse::<f64>().map_err(|e| format!("bad number {s}: {e}"))
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(JVal::Arr(items));
            }
            items.push(self.parse()?);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') {
                self.i += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(JVal::Obj(map));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err("expected ':' in JSON object".to_string());
            }
            self.i += 1;
            let v = self.parse()?;
            map.insert(k, v);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') {
                self.i += 1;
            }
        }
    }
}

fn as_obj(v: &JVal) -> Result<&HashMap<String, JVal>, String> {
    match v {
        JVal::Obj(m) => Ok(m),
        _ => Err("expected JSON object".to_string()),
    }
}
fn as_arr(v: &JVal) -> Result<&[JVal], String> {
    match v {
        JVal::Arr(a) => Ok(a),
        _ => Err("expected JSON array".to_string()),
    }
}
fn as_usize(v: &JVal) -> Result<usize, String> {
    match v {
        JVal::Num(n) if *n >= 0.0 => Ok(*n as usize),
        _ => Err("expected non-negative integer".to_string()),
    }
}
fn as_f32(v: &JVal) -> Result<f32, String> {
    match v {
        JVal::Num(n) => Ok(*n as f32),
        _ => Err("expected number".to_string()),
    }
}
fn as_str(v: &JVal) -> Result<&str, String> {
    match v {
        JVal::Str(s) => Ok(s.as_str()),
        _ => Err("expected JSON string".to_string()),
    }
}

fn raw_i8_bytes<'a>(wbuf: &'a [u8], td: &TensorDesc) -> Result<&'a [u8], String> {
    if td.dtype != "int8" {
        return Err(format!("expected int8 for {}, got {}", td.name, td.dtype));
    }
    wbuf.get(td.offset..td.offset + td.nbytes)
        .ok_or_else(|| format!("tensor {} out of bounds", td.name))
}

fn slice_i8(wbuf: &[u8], td: &TensorDesc) -> Result<Vec<i8>, String> {
    let raw = raw_i8_bytes(wbuf, td)?;
    Ok(raw.iter().map(|&u| u as i8).collect())
}

fn slice_f32(wbuf: &[u8], td: &TensorDesc) -> Result<Vec<f32>, String> {
    if td.dtype != "float32" || !td.nbytes.is_multiple_of(4) {
        return Err(format!("expected float32 for {}, got {}", td.name, td.dtype));
    }
    let raw = wbuf
        .get(td.offset..td.offset + td.nbytes)
        .ok_or_else(|| format!("tensor {} out of bounds", td.name))?;
    let mut out = Vec::with_capacity(td.nbytes / 4);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn parse_tmap(root_obj: &HashMap<String, JVal>) -> Result<HashMap<String, TensorDesc>, String> {
    let mut tmap: HashMap<String, TensorDesc> = HashMap::new();
    for tv in as_arr(root_obj.get("tensors").ok_or("missing tensors")?)? {
        let to = as_obj(tv)?;
        let td = TensorDesc {
            name: as_str(to.get("name").ok_or("missing name")?)?.to_string(),
            dtype: as_str(to.get("dtype").ok_or("missing dtype")?)?.to_string(),
            shape: as_arr(to.get("shape").ok_or("missing shape")?)?
                .iter()
                .map(as_usize)
                .collect::<Result<_, _>>()?,
            offset: as_usize(to.get("offset").ok_or("missing offset")?)?,
            nbytes: as_usize(to.get("nbytes").ok_or("missing nbytes")?)?,
        };
        tmap.insert(td.name.clone(), td);
    }
    Ok(tmap)
}

/// Dequantize a 2D tensor `[rows, cols]` stored either as `(name.q, name.scale)` or plain float32 `name`.
fn load_mat_f32(
    tmap: &HashMap<String, TensorDesc>,
    wbuf: &[u8],
    name: &str,
) -> Result<(Vec<f32>, usize, usize), String> {
    let q_key = format!("{name}.q");
    if let Some(q_td) = tmap.get(&q_key) {
        let s_td = tmap
            .get(&format!("{name}.scale"))
            .ok_or_else(|| format!("missing scale for {name}"))?;
        let rows = q_td.shape[0];
        let cols = q_td.shape[1];
        let q = slice_i8(wbuf, q_td)?;
        let s = slice_f32(wbuf, s_td)?;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let sr = s[r];
            for c in 0..cols {
                out[r * cols + c] = (q[r * cols + c] as f32) * sr;
            }
        }
        Ok((out, rows, cols))
    } else if let Some(f_td) = tmap.get(name) {
        let rows = f_td.shape[0];
        let cols = f_td.shape[1];
        Ok((slice_f32(wbuf, f_td)?, rows, cols))
    } else {
        Err(format!("missing 2D tensor {name}"))
    }
}

fn load_vec_f32(
    tmap: &HashMap<String, TensorDesc>,
    wbuf: &[u8],
    name: &str,
) -> Result<Vec<f32>, String> {
    let td = tmap.get(name).ok_or_else(|| format!("missing vector {name}"))?;
    slice_f32(wbuf, td)
}

/// Load a 2D tensor `[rows, cols]` compactly as INT8 `(q, scale)` without FP32 expansion,
/// or as FP32 fallback if stored unquantized.
fn load_mat_storage(
    tmap: &HashMap<String, TensorDesc>,
    wbuf: &[u8],
    name: &str,
) -> Result<(WeightStorage, usize, usize), String> {
    let q_key = format!("{name}.q");
    if let Some(q_td) = tmap.get(&q_key) {
        let s_td = tmap
            .get(&format!("{name}.scale"))
            .ok_or_else(|| format!("missing scale for {name}"))?;
        let rows = q_td.shape[0];
        let cols = q_td.shape[1];
        let q = slice_i8(wbuf, q_td)?;
        let s = slice_f32(wbuf, s_td)?;
        Ok((WeightStorage::from_q8(q, s, cols), rows, cols))
    } else if let Some(f_td) = tmap.get(name) {
        let rows = f_td.shape[0];
        let cols = f_td.shape[1];
        Ok((WeightStorage::F32(slice_f32(wbuf, f_td)?), rows, cols))
    } else {
        Err(format!("missing 2D tensor {name}"))
    }
}

fn load_qemb(
    tmap: &HashMap<String, TensorDesc>,
    wbuf: &[u8],
    name: &str,
) -> Result<QEmb, String> {
    let (storage, rows, cols) = load_mat_storage(tmap, wbuf, name)?;
    Ok(QEmb { rows, cols, storage })
}

fn load_linear(
    tmap: &HashMap<String, TensorDesc>,
    wbuf: &[u8],
    prefix: &str,
    has_bias: bool,
) -> Result<LinearLayer, String> {
    let (weight, out_dim, in_dim) = load_mat_storage(tmap, wbuf, &format!("{prefix}.weight"))?;
    let bias = if has_bias {
        Some(load_vec_f32(tmap, wbuf, &format!("{prefix}.bias"))?)
    } else {
        None
    };
    Ok(LinearLayer {
        out_dim,
        in_dim,
        weight,
        bias,
    })
}

fn load_ln(tmap: &HashMap<String, TensorDesc>, wbuf: &[u8], prefix: &str) -> Result<Ln1d, String> {
    Ok(Ln1d {
        weight: load_vec_f32(tmap, wbuf, &format!("{prefix}.weight"))?,
        bias: load_vec_f32(tmap, wbuf, &format!("{prefix}.bias"))?,
    })
}

fn parse_stage3_section(blob: &[u8]) -> Result<Stage3ContextualModel, String> {
    if blob.len() < 20 || &blob[0..8] != b"TACC3M\0\0" {
        return Err("invalid TACC3M header".to_string());
    }
    let mlen = read_u32_le(blob, 8)? as usize;
    let wlen = read_u32_le(blob, 12)? as usize;
    let vlen = read_u32_le(blob, 16)? as usize;
    let p_m = 20;
    let p_w = p_m + mlen;
    let p_v = p_w + wlen;
    let p_end = p_v + vlen;
    if p_end > blob.len() {
        return Err("TACC3M section truncated".to_string());
    }

    let mut jp = JParser { b: &blob[p_m..p_w], i: 0 };
    let root = jp.parse()?;
    let root_obj = as_obj(&root)?;
    let cfg = as_obj(root_obj.get("cfg").ok_or("missing stage3 cfg")?)?;
    let d_model = as_usize(cfg.get("d_model").ok_or("missing d_model")?)?;
    let sub_dim = as_usize(cfg.get("sub_dim").unwrap_or(&JVal::Num(64.0)))?;
    let aff_dim = as_usize(cfg.get("aff_dim").unwrap_or(&JVal::Num(32.0)))?;
    let head_dim = as_usize(cfg.get("head_dim").unwrap_or(&JVal::Num(128.0)))?;
    let n_layers = as_usize(cfg.get("n_layers").ok_or("missing n_layers")?)?;
    let n_heads = as_usize(cfg.get("n_heads").unwrap_or(&JVal::Num(6.0)))?;
    let backbone_str = as_str(cfg.get("backbone").ok_or("missing backbone")?)?;

    let rt_obj = as_obj(root_obj.get("routing").ok_or("missing routing")?)?;
    let routing = RoutingConfig {
        stage2_temp: as_f32(rt_obj.get("stage2_temp").unwrap_or(&JVal::Num(1.2)))?,
        stage3_temp: as_f32(rt_obj.get("stage3_temp").unwrap_or(&JVal::Num(1.0)))?,
        homograph_soft_beta: as_f32(rt_obj.get("homograph_soft_beta").unwrap_or(&JVal::Num(999.0)))?,
        oov_margin_tau: as_f32(rt_obj.get("oov_margin_tau").unwrap_or(&JVal::Num(0.0)))?,
        oov_ctx_lambda: as_f32(rt_obj.get("oov_ctx_lambda").unwrap_or(&JVal::Num(0.0)))?,
        unambig_override_tau: as_f32(rt_obj.get("unambig_override_tau").unwrap_or(&JVal::Num(1.01)))?,
    };

    // Parse compact binary vocab
    let vbuf = &blob[p_v..p_end];
    let mut cur = 0usize;
    let read_str_list = |cur: &mut usize| -> Result<Vec<String>, String> {
        let count = read_u32_le(vbuf, *cur)? as usize;
        *cur += 4;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let slen = *vbuf.get(*cur).ok_or("EOF vocab len")? as usize;
            *cur += 1;
            let s = std::str::from_utf8(vbuf.get(*cur..*cur + slen).ok_or("EOF vocab str")?)
                .map_err(|e| e.to_string())?
                .to_string();
            *cur += slen;
            out.push(s);
        }
        Ok(out)
    };
    let subwords = read_str_list(&mut cur)?;
    let affixes = read_str_list(&mut cur)?;
    let vocab = Stage3Vocab::new(subwords, affixes);

    let tmap = parse_tmap(root_obj)?;
    let wbuf = &blob[p_w..p_v];

    let sub_emb = load_qemb(&tmap, wbuf, "sub_emb.weight")?;
    let sub_proj = load_linear(&tmap, wbuf, "sub_proj", false)?;
    let aff_emb = load_qemb(&tmap, wbuf, "aff_emb.weight")?;
    let aff_proj = load_linear(&tmap, wbuf, "aff_proj", false)?;
    let shape_proj = load_linear(&tmap, wbuf, "shape_proj", true)?;
    let in_norm = load_ln(&tmap, wbuf, "in_norm")?;
    let out_norm = load_ln(&tmap, wbuf, "out_norm")?;

    let backbone = if backbone_str == "transformer" {
        let mut blocks = Vec::with_capacity(n_layers);
        let dh = d_model / n_heads;
        for i in 0..n_layers {
            blocks.push(TxBlock {
                n_heads,
                head_dim: dh,
                norm1: load_ln(&tmap, wbuf, &format!("blocks.{i}.norm1"))?,
                qkv: load_linear(&tmap, wbuf, &format!("blocks.{i}.qkv"), true)?,
                out_proj: load_linear(&tmap, wbuf, &format!("blocks.{i}.out_proj"), true)?,
                norm2: load_ln(&tmap, wbuf, &format!("blocks.{i}.norm2"))?,
                fc1: load_linear(&tmap, wbuf, &format!("blocks.{i}.fc1"), true)?,
                fc2: load_linear(&tmap, wbuf, &format!("blocks.{i}.fc2"), true)?,
            });
        }
        let half = dh / 2;
        let mut rope_cos = vec![0.0f32; 128 * half];
        let mut rope_sin = vec![0.0f32; 128 * half];
        for pos in 0..128 {
            for j in 0..half {
                let inv_freq = 1.0f32 / 10000.0f32.powf((2 * j) as f32 / (dh as f32));
                let ang = (pos as f32) * inv_freq;
                rope_cos[pos * half + j] = ang.cos();
                rope_sin[pos * half + j] = ang.sin();
            }
        }
        Backbone::Transformer { blocks, rope_cos, rope_sin }
    } else if backbone_str == "bigru" {
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let load_dir = |suffix: &str| -> Result<GruDirWeights, String> {
                let (w_ih, three_h, in_dim) = load_mat_f32(&tmap, wbuf, &format!("gru.weight_ih_l{i}{suffix}"))?;
                let (w_hh, _, hidden) = load_mat_f32(&tmap, wbuf, &format!("gru.weight_hh_l{i}{suffix}"))?;
                let b_ih = load_vec_f32(&tmap, wbuf, &format!("gru.bias_ih_l{i}{suffix}"))?;
                let b_hh = load_vec_f32(&tmap, wbuf, &format!("gru.bias_hh_l{i}{suffix}"))?;
                debug_assert_eq!(three_h, 3 * hidden);
                Ok(GruDirWeights { hidden, in_dim, w_ih, w_hh, b_ih, b_hh })
            };
            layers.push(BiGruLayer {
                fwd: load_dir("")?,
                bwd: load_dir("_reverse")?,
            });
        }
        let gru_proj = load_linear(&tmap, wbuf, "gru_proj", true)?;
        Backbone::BiGru { layers, gru_proj }
    } else {
        return Err(format!("unsupported Stage 3 backbone {backbone_str}"));
    };

    let (char_emb, _, _) = load_mat_f32(&tmap, wbuf, "char_emb.weight")?;
    let (vpos_emb, _, _) = load_mat_f32(&tmap, wbuf, "vpos_emb.weight")?;
    let (vrev_emb, _, _) = load_mat_f32(&tmap, wbuf, "vrev_emb.weight")?;
    let (nv_emb, _, _) = load_mat_f32(&tmap, wbuf, "nv_emb.weight")?;
    let vowel_mlp = load_linear(&tmap, wbuf, "vowel_mlp", true)?;
    let vowel_bias = load_linear(&tmap, wbuf, "vowel_bias", true)?;
    let ctx_query = load_linear(&tmap, wbuf, "ctx_query", true)?;
    let ctx_abs_bias = load_linear(&tmap, wbuf, "ctx_abs_bias", true)?;
    let ctx_rev_bias = load_linear(&tmap, wbuf, "ctx_rev_bias", true)?;

    Ok(Stage3ContextualModel {
        d_model,
        sub_dim,
        aff_dim,
        head_dim,
        vocab,
        routing,
        sub_emb,
        sub_proj,
        aff_emb,
        aff_proj,
        shape_proj,
        in_norm,
        backbone,
        out_norm,
        char_emb,
        vpos_emb,
        vrev_emb,
        nv_emb,
        vowel_mlp,
        vowel_bias,
        ctx_query,
        ctx_abs_bias,
        ctx_rev_bias,
    })
}

impl Stage2Bundle {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let is_v3 = bytes.len() >= 28 && &bytes[0..8] == b"TACCST3\0";
        let is_v2 = bytes.len() >= 24 && &bytes[0..8] == b"TACCST2\0";
        if !is_v2 && !is_v3 {
            return Err("invalid TACCST2/TACCST3 header".to_string());
        }
        let json_len = read_u32_le(bytes, 8)? as usize;
        let w_len = read_u32_le(bytes, 12)? as usize;
        let exc_len = read_u32_le(bytes, 16)? as usize;
        let hom_len = read_u32_le(bytes, 20)? as usize;
        let (p_json, s3_len) = if is_v3 {
            (28usize, read_u32_le(bytes, 24)? as usize)
        } else {
            (24usize, 0usize)
        };

        let p_w = p_json + json_len;
        let p_exc = p_w + w_len;
        let p_hom = p_exc + exc_len;
        let p_s3 = p_hom + hom_len;
        let p_end = p_s3 + s3_len;
        if p_end > bytes.len() {
            return Err("TACC file truncated".to_string());
        }

        let mut jp = JParser {
            b: &bytes[p_json..p_w],
            i: 0,
        };
        let root = jp.parse()?;
        let root_obj = as_obj(&root)?;
        let cfg = as_obj(root_obj.get("cfg").ok_or("missing cfg")?)?;
        let emb_dim = as_usize(cfg.get("emb_dim").ok_or("missing emb_dim")?)?;
        let channels = as_usize(cfg.get("channels").ok_or("missing channels")?)?;
        let kernel = as_usize(cfg.get("kernel").ok_or("missing kernel")?)?;
        let dilations: Vec<usize> = as_arr(cfg.get("dilations").ok_or("missing dilations")?)?
            .iter()
            .map(as_usize)
            .collect::<Result<_, _>>()?;

        let tmap = parse_tmap(root_obj)?;
        let wbuf = &bytes[p_w..p_exc];
        let get_td = |name: &str| -> Result<&TensorDesc, String> {
            tmap.get(name).ok_or_else(|| format!("missing tensor {name}"))
        };

        let emb_q_td = get_td("emb.q")?;
        let vocab_size = emb_q_td.shape[0];
        let emb_q = slice_i8(wbuf, emb_q_td)?;
        let emb_s = slice_f32(wbuf, get_td("emb.scale")?)?;
        let mut emb = vec![0.0f32; vocab_size * emb_dim];
        for r in 0..vocab_size {
            let s = emb_s[r];
            for c in 0..emb_dim {
                emb[r * emb_dim + c] = (emb_q[r * emb_dim + c] as f32) * s;
            }
        }

        let stem = QConv1d::from_q8_bytes(
            raw_i8_bytes(wbuf, get_td("stem.q")?)?,
            &slice_f32(wbuf, get_td("stem.scale")?)?,
            &slice_f32(wbuf, get_td("stem.bias")?)?,
            channels,
            emb_dim,
            3,
            1,
        )?;
        let stem_norm = LayerNorm1d {
            weight: slice_f32(wbuf, get_td("stem_norm.weight")?)?,
            bias: slice_f32(wbuf, get_td("stem_norm.bias")?)?,
        };

        let mut blocks = Vec::with_capacity(dilations.len());
        for (idx, &dil) in dilations.iter().enumerate() {
            let conv = QConv1d::from_q8_bytes(
                raw_i8_bytes(wbuf, get_td(&format!("blk{idx}.conv.q"))?)?,
                &slice_f32(wbuf, get_td(&format!("blk{idx}.conv.scale"))?)?,
                &slice_f32(wbuf, get_td(&format!("blk{idx}.conv.bias"))?)?,
                channels,
                channels,
                kernel,
                dil,
            )?;
            let norm = LayerNorm1d {
                weight: slice_f32(wbuf, get_td(&format!("blk{idx}.norm.weight"))?)?,
                bias: slice_f32(wbuf, get_td(&format!("blk{idx}.norm.bias"))?)?,
            };
            blocks.push(ResBlock { conv, norm });
        }

        let head_q = slice_i8(wbuf, get_td("head.q")?)?;
        let head_s = slice_f32(wbuf, get_td("head.scale")?)?;
        let head_b = slice_f32(wbuf, get_td("head.bias")?)?[0];
        let head_w: Vec<f32> = head_q.iter().map(|&q| (q as f32) * head_s[0]).collect();

        let cnn = CharStressCnn {
            emb_dim,
            channels,
            emb,
            vocab_size,
            stem,
            stem_norm,
            blocks,
            head_w,
            head_b,
        };
        let exceptions = ExceptionTable::from_bytes(&bytes[p_exc..p_hom])?;
        let homographs = HomographTable::from_bytes(&bytes[p_hom..p_s3])?;
        let context = if is_v3 && s3_len > 0 {
            Some(parse_stage3_section(&bytes[p_s3..p_end])?)
        } else {
            None
        };

        Ok(Self {
            cnn,
            exceptions,
            homographs,
            context,
        })
    }
}
