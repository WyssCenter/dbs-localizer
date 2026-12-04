// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum SimError {
    #[error("XCOM table: {0}")]
    Xcom(String),
    #[error("cannot write {path}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("case {case}: {why}")]
    InvalidCase { case: String, why: String },
    #[error("unknown lead model \"{0}\"")]
    UnknownModel(String),
    #[error("unknown set \"{0}\" (quick, full, null or helical)")]
    UnknownSet(String),
    #[error("detector run for case {case} failed: {why}")]
    Detector { case: String, why: String },
    #[error("reference {path}: {why}")]
    Reference { path: PathBuf, why: String },
}

pub type Result<T> = std::result::Result<T, SimError>;
