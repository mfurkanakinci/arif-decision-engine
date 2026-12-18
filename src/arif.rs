//! ARIF Decision 1 girdi biçimi ve seçim kuralları.
const MAX_SCORE_K: usize = 16;
const READOUT_SLOTS: usize = 255;
const SCORE_OFFSET: usize = 32;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MAX_LEN: usize = 1536;
const CHOICE_SLOT: usize = 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Noul,
    #[default]
    Choice,
    Score,
}

#[derive(Debug, Deserialize)]
pub struct Question {
    #[serde(default, alias = "type")]
    pub question_type: Kind,
    pub instructions: String,
    pub options: Option<Vec<String>>,
    pub option_descs: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub struct Request {
    pub state: String,
    pub questions: Vec<Question>,
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("Metin ve en az bir soru gerekli")]
    Empty,
    #[error("{0}. sorunun seçenekleri veya açıklamaları geçersiz")]
    Options(usize),
    #[error("Parçalama başarısız: {0}")]
    Tokenizer(String),
    #[error("Boş seçenek veya parça")]
    EmptyPiece,
    #[error("Girdi 1536 parçadan uzun")]
    TooLong,
    #[error("Geçersiz kalibrasyon katsayısı")]
    Calibration,
    #[error("Geçersiz sayısal puan")]
    NonFinite,
    #[error("Expected {expected} logits, got {got}")]
    LogitCountMismatch { expected: usize, got: usize },
}

#[derive(Debug)]
struct Plan {
    kind: Kind,
    start: usize,
    labels: Vec<String>,
}

#[derive(Debug)]
pub struct Encoded {
    pub ids: Vec<i32>,
    pub positions: Vec<u32>,
    plans: Vec<Plan>,
}

#[derive(Debug, Serialize)]
pub struct Answer {
    pub question_type: Kind,
    pub answer: String,
    pub index: usize,
    pub probabilities: Option<Vec<f32>>,
    pub confidence: Option<f32>,
    pub calibrated: bool,
    pub confidence_status: &'static str,
}

/// Yalnız ölçülmüş türlerin katsayıları yer alır.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Temperatures {
    pub choice: Option<f32>,
    pub noul: Option<f32>,
    pub score: Option<f32>,
}

impl Temperatures {
    pub fn validate(&self) -> Result<(), Error> {
        if [self.choice, self.noul, self.score]
            .into_iter()
            .flatten()
            .all(|t| t > 1.0 && t < 5.0)
        {
            Ok(())
        } else {
            Err(Error::Calibration)
        }
    }

    fn get(&self, kind: Kind) -> Option<f32> {
        match kind {
            Kind::Choice => self.choice,
            Kind::Noul => self.noul,
            Kind::Score => self.score,
        }
    }
}

impl Request {
    /// Özellikle [SEC] ayrı bir çağrıda parçalanır. Birleşik metni tek
    /// seferde parçalamak, boşlukları ve okuma konumlarını değiştirebilir.
    pub fn encode(
        self,
        mut tokenize: impl FnMut(&str, bool) -> Result<Vec<i32>, String>,
    ) -> Result<Encoded, Error> {
        if self.state.trim().is_empty() || self.questions.is_empty() {
            return Err(Error::Empty);
        }
        let mut tail = Vec::new();
        let mut positions = Vec::new();
        let mut plans = Vec::new();
        let mut add = |text: &str| -> Result<u32, Error> {
            let part = tokenize(text, false).map_err(Error::Tokenizer)?;
            if part.is_empty() {
                return Err(Error::EmptyPiece);
            }
            if tail.len() + part.len() > MAX_LEN {
                return Err(Error::TooLong);
            }
            tail.extend(part);
            Ok((tail.len() - 1) as u32)
        };
        for (idx, q) in self.questions.into_iter().enumerate() {
            let i = idx + 1;
            let kind = q.question_type;
            let labels = match (q.options, kind) {
                (None, Kind::Noul) => vec!["Hayır".into(), "Evet".into()],
                (Some(labels), _) => labels,
                _ => return Err(Error::Options(i)),
            };
            let desc = q.option_descs.unwrap_or_default();
            if labels.len() < 2
                || (!desc.is_empty() && labels.len() != desc.len())
                || (kind == Kind::Noul && labels != ["Hayır", "Evet"])
                || (kind == Kind::Score && labels.len() > MAX_SCORE_K)
            {
                return Err(Error::Options(i));
            }
            let prefix = format!("\n[S{i}] {}\n", q.instructions);
            let start = positions.len();
            let mut parts = Vec::new();
            if kind == Kind::Choice {
                add(&prefix)?;
            }
            for (j, opt) in labels.iter().enumerate() {
                let d = desc.get(j).map_or("", String::as_str);
                let detail = if d.is_empty() || (kind == Kind::Score && d == opt) {
                    String::new()
                } else {
                    format!(": {d}")
                };
                match kind {
                    Kind::Choice => {
                        let sep = if j == 0 { "" } else { " | " };
                        add(&format!("{sep}{opt}{detail}"))?;
                        positions.push(add(" [SEC]")?);
                    }
                    Kind::Noul => {
                        let tag = if j == 0 { 'A' } else { 'B' };
                        let suffix = if d.is_empty() {
                            String::new()
                        } else {
                            format!(" ({d})")
                        };
                        parts.push(format!("[{tag}] {opt}{suffix}"));
                    }
                    Kind::Score => parts.push(format!("[{j}] {opt}{detail}")),
                }
            }
            if kind == Kind::Choice {
                add("\n[KARAR]")?;
            } else {
                positions.push(add(&format!("{prefix}{}\n[KARAR]", parts.join(" | ")))?);
            }
            plans.push(Plan {
                kind,
                start,
                labels,
            });
        }
        let mut ids =
            tokenize(&format!("[DURUM] {}", self.state), true).map_err(Error::Tokenizer)?;
        if ids.len() + tail.len() > MAX_LEN {
            return Err(Error::TooLong);
        }
        for pos in &mut positions {
            *pos += ids.len() as u32;
        }
        ids.extend(tail);
        Ok(Encoded {
            ids,
            positions,
            plans,
        })
    }
}

impl Encoded {
    #[cfg(test)]
    pub fn decode(&self, logits: &[f32]) -> Result<Vec<Answer>, Error> {
        self.decode_with_temperatures(logits, Temperatures::default())
    }

    pub fn decode_with_temperatures(
        &self,
        logits: &[f32],
        temperatures: Temperatures,
    ) -> Result<Vec<Answer>, Error> {
        temperatures.validate()?;
        let expected = self
            .plans
            .iter()
            .map(|p| {
                if p.kind == Kind::Choice {
                    p.labels.len()
                } else {
                    1
                }
            })
            .sum::<usize>()
            * READOUT_SLOTS;
        if logits.len() != expected {
            return Err(Error::LogitCountMismatch {
                expected,
                got: logits.len(),
            });
        }
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut result = Vec::with_capacity(self.plans.len());
        for p in &self.plans {
            let k = p.labels.len();
            let start = p.start * READOUT_SLOTS;
            let raw = match p.kind {
                Kind::Choice => (0..k)
                    .map(|j| logits[start + j * READOUT_SLOTS + CHOICE_SLOT])
                    .collect(),
                Kind::Noul => logits[start..start + 2].to_vec(),
                Kind::Score => logits[start + SCORE_OFFSET..start + SCORE_OFFSET + k].to_vec(),
            };
            // Sıcaklık şık seçimini etkilemez. Eşitlikte ilk ham puan korunur.
            let index = (1..k).fold(0, |best, j| if raw[j] > raw[best] { j } else { best });
            // Katsayı yoksa şık bildirilir, olasılıklar ve güven boş kalır.
            let probabilities = temperatures.get(p.kind).map(|t| {
                let top = f64::from(raw[index]);
                let mut weights: Vec<_> = raw
                    .iter()
                    .map(|&v| ((f64::from(v) - top) / f64::from(t)).exp())
                    .collect();
                let total: f64 = weights.iter().sum();
                weights.iter_mut().for_each(|w| *w /= total);
                weights.into_iter().map(|p| p as f32).collect::<Vec<_>>()
            });
            result.push(Answer {
                confidence: probabilities.as_ref().map(|v| v[index]),
                calibrated: probabilities.is_some(),
                confidence_status: if probabilities.is_some() {
                    "experimental"
                } else {
                    "unavailable"
                },
                question_type: p.kind,
                index,
                answer: p.labels[index].clone(),
                probabilities,
            });
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn question(kind: Kind, options: &[&str]) -> Question {
        Question {
            question_type: kind,
            instructions: "Soru?".into(),
            options: Some(options.iter().map(|s| s.to_string()).collect()),
            option_descs: None,
        }
    }
    fn mixed() -> Request {
        Request {
            state: "Yazı".into(),
            questions: vec![
                question(Kind::Choice, &["Ön", "Arka", "Yan"]),
                question(Kind::Noul, &["Hayır", "Evet"]),
                question(Kind::Score, &["sıfır", "bir", "iki"]),
            ],
        }
    }
    #[test]
    fn marker_layout_and_outputs() {
        let mut calls = Vec::new();
        let x = mixed()
            .encode(|s, special| {
                calls.push((s.to_owned(), special));
                Ok(if special {
                    vec![0, 3]
                } else if s == " [SEC]" {
                    vec![4, 5]
                } else {
                    vec![9]
                })
            })
            .unwrap();
        assert_eq!(calls[2], (" [SEC]".to_owned(), false));
        assert_eq!(calls[3].0, " | Arka");
        assert_eq!(calls[7].0, "\n[KARAR]");
        assert_eq!(calls[8].0, "\n[S2] Soru?\n[A] Hayır | [B] Evet\n[KARAR]");
        assert_eq!(
            calls[9].0,
            "\n[S3] Soru?\n[0] sıfır | [1] bir | [2] iki\n[KARAR]"
        );
        assert_eq!(calls[10], ("[DURUM] Yazı".to_owned(), true));
        assert_eq!(x.positions, [5, 8, 11, 13, 14]);
        let mut logits = vec![0.; 5 * READOUT_SLOTS];
        let ties = x.decode(&logits).unwrap();
        assert!(ties.iter().all(|a| a.index == 0));
        logits[2] = 99.;
        logits[READOUT_SLOTS + 26] = 5.;
        logits[3 * READOUT_SLOTS + 1] = 3.;
        logits[4 * READOUT_SLOTS + 34] = 4.;
        let answers = x
            .decode_with_temperatures(
                &logits,
                Temperatures {
                    choice: Some(1.1),
                    noul: Some(1.3),
                    score: None,
                },
            )
            .unwrap();
        assert_eq!(
            answers
                .iter()
                .map(|a| a.answer.as_str())
                .collect::<Vec<_>>(),
            ["Arka", "Evet", "iki"]
        );
        let expected = 1.0 / (1.0 + 2.0 * (-5.0_f32 / 1.1).exp());
        assert!((answers[0].probabilities.as_ref().unwrap()[1] - expected).abs() < 1e-6);
        assert!(x.decode(&logits[..20]).is_err());
    }
    #[test]
    fn calibration_keeps_winner_and_separates_kinds() {
        let x = mixed().encode(|_, _| Ok(vec![1])).unwrap();
        let mut z = vec![0.; 5 * READOUT_SLOTS];
        z[READOUT_SLOTS + CHOICE_SLOT] = 9.0_f32.ln();
        z[3 * READOUT_SLOTS] = 4.;
        z[4 * READOUT_SLOTS + SCORE_OFFSET + 1] = 5.;
        let orig = x.decode(&z).unwrap();
        assert!(orig.iter().all(|a| !a.calibrated && a.confidence.is_none()));
        let t = Temperatures {
            choice: Some(2.),
            noul: Some(1.5),
            score: None,
        };
        let out = x.decode_with_temperatures(&z, t).unwrap();
        for (a, b) in orig.iter().zip(&out) {
            assert_eq!(a.index, b.index);
            assert!(a.probabilities.is_none());
            if let Some(p) = &b.probabilities {
                assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            }
            assert_eq!(b.probabilities.is_some(), b.calibrated);
            assert_eq!(a.confidence_status, "unavailable");
            assert_eq!(b.confidence, b.probabilities.as_ref().map(|p| p[b.index]));
            assert_eq!(
                b.confidence_status,
                if b.calibrated {
                    "experimental"
                } else {
                    "unavailable"
                }
            );
            let json = serde_json::to_value(b).unwrap();
            assert!(json.get("raw_probabilities").is_none());
        }
        assert!((out[0].confidence.unwrap() - 0.6).abs() < 1e-6);
        assert_eq!(out[1].index, 0);
        assert_eq!(
            out[1].confidence,
            Some(out[1].probabilities.as_ref().unwrap()[0])
        );
        assert!(!out[2].calibrated && out[2].confidence.is_none());
        assert!(out[2].probabilities.is_none());
        let mut edge = vec![0.; 5 * READOUT_SLOTS];
        edge[READOUT_SLOTS + CHOICE_SLOT] = 1.0e-7;
        let near = x
            .decode_with_temperatures(
                &edge,
                Temperatures {
                    choice: Some(4.9),
                    ..t
                },
            )
            .unwrap();
        assert_eq!(near[0].index, 1);
        assert_eq!(
            near[0].confidence,
            Some(near[0].probabilities.as_ref().unwrap()[1])
        );
        for temp in [f32::NAN, 0., 0.4, 1., 5., 5.1] {
            assert!(x
                .decode_with_temperatures(
                    &z,
                    Temperatures {
                        score: Some(temp),
                        ..t
                    }
                )
                .is_err());
        }
        z.fill(0.);
        z[CHOICE_SLOT] = f32::MAX;
        z[CHOICE_SLOT + READOUT_SLOTS] = -f32::MAX;
        assert_eq!(
            x.decode_with_temperatures(
                &z,
                Temperatures {
                    choice: Some(1.5),
                    ..t
                }
            )
            .unwrap()[0]
                .confidence,
            Some(1.0)
        );
    }

    #[test]
    fn full_context_is_not_silently_truncated() {
        let x = mixed()
            .encode(|_, special| Ok(vec![1; if special { 900 } else { 1 }]))
            .unwrap();
        assert!(x.ids.len() > 900);
        assert!(mixed()
            .encode(|_, special| Ok(vec![1; if special { 1536 } else { 1 }]))
            .is_err());
    }

    #[test]
    fn invalid_order_is_rejected() {
        let mut request = mixed();
        request.questions[1] = question(Kind::Noul, &["Evet", "Hayır"]);
        assert!(matches!(
            request.encode(|_, _| Ok(vec![0])),
            Err(Error::Options(2))
        ));
    }

    #[test]
    fn long_options_keep_distinct_endings() {
        let prefix = "ö".repeat(90);
        let first = format!("{prefix} evet");
        let second = format!("{prefix} hayır");
        let mut seen = Vec::new();
        let req = Request {
            state: "Deneme".into(),
            questions: vec![
                question(Kind::Choice, &[&first, &second]),
                question(Kind::Score, &[&first, &second]),
            ],
        };
        let encoded = req
            .encode(|text, _| {
                seen.push(text.to_owned());
                Ok(vec![1])
            })
            .unwrap();
        assert_eq!(seen[1], first);
        assert_eq!(seen[3], format!(" | {second}"));
        assert!(seen[6].contains(&first) && seen[6].contains(&second));
        assert_eq!(encoded.positions.len(), 3);
    }

    #[test]
    fn unicode_descriptions_and_many_choices() {
        let long = "İ".repeat(120);
        let mut q = question(Kind::Choice, &[&long, "İki"]);
        q.option_descs = Some(vec![long.clone(), String::new()]);
        let mut extra = question(Kind::Score, &["Az", "Çok"]);
        extra.option_descs = Some(vec!["Az".into(), long.clone()]);
        let req = Request {
            state: "Açıklama".into(),
            questions: vec![q, extra],
        };
        let mut calls = Vec::new();
        req.encode(|text, _| {
            calls.push(text.to_owned());
            Ok(vec![1])
        })
        .unwrap();
        assert_eq!(calls[1], format!("{long}: {long}"));
        assert_eq!(
            calls[6],
            format!("\n[S2] Soru?\n[0] Az | [1] Çok: {}\n[KARAR]", long)
        );
        let many = question(Kind::Choice, &["s"; 25]);
        let req = Request {
            state: "Yazı".into(),
            questions: vec![many],
        };
        let encoded = req.encode(|_, _| Ok(vec![1])).unwrap();
        assert_eq!(encoded.positions.len(), 25);
        let mut logits = vec![0.; 25 * READOUT_SLOTS];
        logits[24 * READOUT_SLOTS + 26] = 3.;
        assert_eq!(encoded.decode(&logits).unwrap()[0].index, 24);
        logits[0] = f32::NAN;
        assert!(encoded.decode(&logits).is_err());
    }
}
