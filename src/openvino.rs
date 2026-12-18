//! CORTEX parça aralıkları ve tek OpenVINO çıkarım isteği.
use crate::arif;
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("{0}")]
    InvalidArif(String),
    #[error("Invalid model path")]
    InvalidPath,
    #[error(transparent)]
    Config(#[from] serde_json::Error),
}

use serde_json::Value;
use std::{
    ffi::{c_char, c_void, CStr, CString},
    path::Path,
    ptr::NonNull,
};

extern "C" {
    fn arif_ov_open(path: *const c_char, threads: i32, err: *mut c_char, cap: usize)
        -> *mut c_void;
    fn arif_ov_close(handle: *mut c_void);
    fn arif_ov_run(
        handle: *mut c_void,
        ids: *const i64,
        n: usize,
        pos: *const i64,
        r: usize,
        ix: *const i64,
        m: usize,
        k: usize,
        out: *mut f32,
        err: *mut c_char,
        cap: usize,
    ) -> i32;
}
fn invalid(e: &str) -> EngineError {
    EngineError::InvalidArif(e.into())
}
fn error(buf: &[c_char; 1024]) -> EngineError {
    // Arayüz tüm hata yollarında en fazla 1023 bayt ve sonlandırıcı yazar.
    invalid(&unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy())
}
fn spans(ids: &[i32], delims: &[bool]) -> (usize, usize, Vec<i64>) {
    let mut start = 0;
    let mut parts = Vec::new();
    for i in 0..=ids.len() {
        if i == ids.len() || delims[ids[i] as usize] {
            if i >= start + 2 {
                parts.push((start.max(i.saturating_sub(20)), i));
            }
            start = i + 1;
        }
    }
    if parts.is_empty() {
        parts.push((0, ids.len().min(20)));
    }
    let parts = &parts[parts.len().saturating_sub(64)..];
    let width = parts.iter().map(|(a, b)| b - a).max().unwrap();
    let mut ix = vec![-1i64; parts.len() * width];
    for (row, &(a, b)) in parts.iter().enumerate() {
        for j in a..b {
            ix[row * width + j - a] = j as i64;
        }
    }
    (parts.len(), width, ix)
}
fn temperatures(v: &Value) -> Result<arif::Temperatures, EngineError> {
    let Some(meta) = v.get("decision_calibration") else {
        return Ok(Default::default());
    };
    if meta["method"] != "temperature_v1" || v["cpu_precision"] != "i8" {
        return Err(invalid("Kalibrasyon yöntemi veya hassasiyet uyumsuz"));
    }
    let t: arif::Temperatures = serde_json::from_value(meta["openvino_i8"].clone())?;
    t.validate()
        .map_err(|_| invalid("Geçersiz kalibrasyon katsayısı"))?;
    Ok(t)
}

pub(super) struct Session {
    pub temperatures: arif::Temperatures,
    handle: NonNull<c_void>,
    limit: usize,
    delimiters: Vec<bool>,
}

impl Session {
    pub fn open(p: &Path, v: &Value, threads: i32, max_len: u32) -> Result<Self, EngineError> {
        if v["model_type"] != "arif_decision"
            || v["vocab_size"] != 144000
            || v["hidden_size"] != 2048
            || v["num_hidden_layers"] != 16
            || v["is_causal"] != false
            || v["cpu_precision"] != "i8"
        {
            return Err(invalid("ARIF Decision 1 INT8 configuration expected"));
        }
        let temperatures = temperatures(v)?;
        let c = &v["cortex"];
        if v["runtime"] != "openvino"
            || c["version"] != 47
            || c["layer"] != 11
            || c["steps"] != 12
            || c["max_clauses"] != 64
            || c["max_width"] != 20
            || v["decision_scale"] != 0.5
            || !(0..=1024).contains(&threads)
            || max_len == 0
        {
            return Err(invalid("ARIF v47 yapılandırması geçersiz"));
        }
        let mut delimiters = vec![false; 144000];
        let ids: Vec<usize> = serde_json::from_value(c["delimiter_ids"].clone())?;
        if ids.is_empty() {
            return Err(invalid("Ayraçlar eksik"));
        }
        for id in ids {
            let flag = delimiters
                .get_mut(id)
                .ok_or_else(|| invalid("Ayraç kimliği geçersiz"))?;
            if *flag {
                return Err(invalid("Tekrarlanan ayraç"));
            }
            *flag = true;
        }
        let path =
            CString::new(p.as_os_str().as_encoded_bytes()).map_err(|_| EngineError::InvalidPath)?;
        let mut err = [0; 1024];
        let handle = NonNull::new(unsafe {
            arif_ov_open(path.as_ptr(), threads, err.as_mut_ptr(), err.len())
        })
        .ok_or_else(|| error(&err))?;
        Ok(Self {
            temperatures,
            handle,
            limit: max_len.min(1536) as usize,
            delimiters,
        })
    }
    pub fn forward(&mut self, ids: &[i32], locs: &[u32]) -> Result<Vec<f32>, EngineError> {
        if ids.is_empty()
            || ids.len() > self.limit
            || locs.is_empty()
            || locs.len() > ids.len()
            || ids
                .iter()
                .any(|&id| id < 0 || id as usize >= self.delimiters.len())
            || locs.iter().any(|&p| p as usize >= ids.len())
        {
            return Err(invalid("Parça kimliği veya okuma konumu geçersiz"));
        }
        let (m, k, idx) = spans(ids, &self.delimiters);
        let words: Vec<i64> = ids.iter().map(|&t| t.into()).collect();
        let pos: Vec<i64> = locs.iter().map(|&t| t.into()).collect();
        let mut out = vec![0f32; 255 * locs.len()];
        let mut err = [0; 1024];
        let rc = unsafe {
            arif_ov_run(
                self.handle.as_ptr(),
                words.as_ptr(),
                words.len(),
                pos.as_ptr(),
                pos.len(),
                idx.as_ptr(),
                m,
                k,
                out.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(error(&err));
        }
        if !out.iter().all(|x| x.is_finite()) {
            return Err(invalid("Sonlu olmayan puan"));
        }
        Ok(out)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { arif_ov_close(self.handle.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibration_validation() {
        use serde_json::json;
        let mut cfg = json!({"cpu_precision":"i8"});
        assert!(temperatures(&cfg).unwrap().choice.is_none());
        cfg["decision_calibration"] =
            json!({"method":"temperature_v1","openvino_i8":{"choice":1.4,"score":2.0}});
        let t = temperatures(&cfg).unwrap();
        assert_eq!(t.choice, Some(1.4));
        assert_eq!(t.noul, None);
        assert_eq!(t.score, Some(2.0));
        for broken in [
            json!({"noul":-1}),
            json!({"noul":0.7}),
            json!({"noul":5.0}),
            json!({"choice":5.3}),
            json!({"unknown":1.0}),
            json!({"score":"1.3"}),
        ] {
            cfg["decision_calibration"]["openvino_i8"] = broken;
            assert!(temperatures(&cfg).is_err());
        }
        cfg["decision_calibration"] = json!({"method":"unknown","openvino_i8":{}});
        assert!(temperatures(&cfg).is_err());
    }
    #[test]
    fn boundaries() {
        let d = [false, true];
        assert_eq!(
            spans(&[1, 0, 0, 1, 0, 1, 0, 0, 0], &d),
            (2, 3, vec![1, 2, -1, 6, 7, 8])
        );
        assert_eq!(spans(&[1], &d), (1, 1, vec![0]));
        assert_eq!(spans(&[0; 23], &d).2, (3..23).collect::<Vec<i64>>());
        let (m, k, v) = spans(&[0, 0, 1].repeat(66), &d);
        assert_eq!((m, k, v[0], v[127]), (64, 2, 6, 196));
    }
}
