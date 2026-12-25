//! Extraction source health: pause automatic extraction when a source degrades.

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::storage;

pub(super) const MAX_FAILURE_RATE: f32 = 0.05;
pub(super) const MAX_CONFIDENCE_DROP: f32 = 0.10;
pub(super) const MIN_CANDIDATES_FOR_PAUSE: usize = 10;
pub(super) const HEALTH_WINDOW: usize = 10;
/// A paused source probes again after this window instead of latching until a
/// human remembers to run `memory source resume`.
pub(super) const AUTO_RESUME_SECS: i64 = 6 * 60 * 60;

/// One extraction batch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExtractionBatch {
    pub at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub session_id: String,
    pub candidates: usize,
    pub admitted: usize,
    pub queued: usize,
    pub failed: usize,
    pub avg_confidence: f32,
    pub duplicate_ratio: f32,
}

/// Durable extraction health state.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ExtractionHealth {
    #[serde(default)]
    pub paused: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
    /// Machine-readable pause cause: `confidence_drop`, `failure_rate`, or a
    /// legacy file with no kind. A missing kind lets old files self-heal when
    /// their recent non-empty batches look healthy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_resume_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_success_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub batches: Vec<ExtractionBatch>,
}

impl ExtractionHealth {
    pub fn pause(&mut self, kind: &str, reason: impl Into<String>, now: DateTime<Utc>) {
        self.paused = true;
        self.pause_kind = Some(kind.to_string());
        self.pause_reason = Some(reason.into());
        self.paused_at = Some(now);
        self.auto_resume_at = Some(now + chrono::Duration::seconds(AUTO_RESUME_SECS));
    }

    pub fn clear_pause(&mut self) {
        self.paused = false;
        self.pause_kind = None;
        self.pause_reason = None;
        self.paused_at = None;
        self.auto_resume_at = None;
    }

    /// Clear an expired pause. Returns true when the caller should persist.
    pub fn maybe_auto_resume(&mut self, now: DateTime<Utc>) -> bool {
        if !self.paused {
            return false;
        }
        if self.auto_resume_at.is_some_and(|at| at <= now) {
            self.clear_pause();
            return true;
        }
        false
    }

    /// Legacy files predate `pause_kind` and could be paused by a zero-candidate
    /// batch. Treat them as recovered once enough recent non-empty batches look
    /// healthy; genuine low-confidence pauses stay below this bar.
    pub fn looks_recovered(&self) -> bool {
        let recent = self.recent_batches();
        let non_empty: Vec<&ExtractionBatch> = recent
            .iter()
            .filter(|batch| batch.candidates > 0)
            .collect();
        if non_empty.len() < 3 {
            return false;
        }
        let avg = non_empty
            .iter()
            .map(|batch| batch.avg_confidence)
            .sum::<f32>()
            / non_empty.len() as f32;
        let candidates: usize = recent.iter().map(|batch| batch.candidates).sum();
        let failed: usize = recent.iter().map(|batch| batch.failed).sum();
        let failure_rate = if candidates == 0 {
            0.0
        } else {
            failed as f32 / candidates as f32
        };
        avg >= 0.7 && failure_rate <= MAX_FAILURE_RATE
    }

    pub fn failure_rate(&self) -> f32 {
        let candidates: usize = self.batches.iter().map(|batch| batch.candidates).sum();
        let failed: usize = self.batches.iter().map(|batch| batch.failed).sum();
        let total = candidates.max(failed);
        if total == 0 {
            0.0
        } else {
            failed as f32 / total as f32
        }
    }

    pub fn recent_batches(&self) -> &[ExtractionBatch] {
        let start = self.batches.len().saturating_sub(HEALTH_WINDOW);
        &self.batches[start..]
    }

    pub fn summary(&self) -> String {
        let recent = self.recent_batches();
        if recent.is_empty() {
            return "no extraction batches recorded".to_string();
        }
        let candidates: usize = recent.iter().map(|batch| batch.candidates).sum();
        let failed: usize = recent.iter().map(|batch| batch.failed).sum();
        let non_empty: Vec<&ExtractionBatch> = recent
            .iter()
            .filter(|batch| batch.candidates > 0)
            .collect();
        let empty = recent.len().saturating_sub(non_empty.len());
        let avg = if non_empty.is_empty() {
            0.0
        } else {
            non_empty
                .iter()
                .map(|batch| batch.avg_confidence)
                .sum::<f32>()
                / non_empty.len() as f32
        };
        let duplicate = recent
            .iter()
            .map(|batch| batch.duplicate_ratio)
            .sum::<f32>()
            / recent.len() as f32;
        format!(
            "{} batch(es), {} candidate(s), {} empty, {} failure(s), avg confidence {:.2}, duplicate ratio {:.2}{}",
            recent.len(),
            candidates,
            empty,
            failed,
            avg,
            duplicate,
            self.pause_reason
                .as_deref()
                .map(|reason| format!(", PAUSED: {reason}"))
                .unwrap_or_default()
        )
    }
}

pub(super) fn health_path(test_mode: bool) -> Result<PathBuf> {
    let base = if test_mode {
        storage::jcode_dir()?.join("memory").join("test")
    } else {
        storage::jcode_dir()?.join("memory")
    };
    Ok(base.join("extraction_health.json"))
}

pub(super) fn load(path: &std::path::Path) -> Result<ExtractionHealth> {
    if !path.exists() {
        return Ok(ExtractionHealth::default());
    }
    let raw = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw).unwrap_or_default())
}

pub(super) fn save(path: &std::path::Path, health: &ExtractionHealth) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(health)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expired_pause_auto_resumes_once() {
        let mut health = ExtractionHealth::default();
        health.pause(
            "confidence_drop",
            "confidence dropped",
            Utc::now() - chrono::Duration::seconds(AUTO_RESUME_SECS + 1),
        );
        assert!(health.paused);
        assert!(health.maybe_auto_resume(Utc::now()));
        assert!(!health.paused);
        assert!(health.pause_kind.is_none());
        assert!(!health.maybe_auto_resume(Utc::now()));
    }

    #[test]
    fn empty_batches_do_not_lower_the_confidence_baseline() {
        let mut health = ExtractionHealth::default();
        for (candidates, confidence) in [
            (5, 0.95),
            (5, 0.95),
            (5, 0.95),
            (0, 0.0),
            (0, 0.0),
        ] {
            health.batches.push(ExtractionBatch {
                at: Utc::now(),
                session_id: "s".to_string(),
                candidates,
                admitted: candidates,
                queued: 0,
                failed: 0,
                avg_confidence: confidence,
                duplicate_ratio: 0.0,
            });
        }
        assert!(health.looks_recovered());
        assert!(health.summary().contains("2 empty"));
        assert!(health.summary().contains("avg confidence 0.95"));
    }
}
