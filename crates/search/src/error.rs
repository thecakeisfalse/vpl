use std::{error, fmt, sync::Arc};

/// A planning failure or the original failure of a supplied membership callback.
#[derive(Clone, Debug)]
pub struct Error {
    kind: Kind,
}

#[derive(Clone, Debug, thiserror::Error)]
enum Kind {
    #[error("{0}")]
    Message(String),
    #[error("planner alphabet size {actual} exceeds {maximum}")]
    AlphabetLimit { actual: usize, maximum: usize },
    #[error("coverage_seed_shape")]
    SeedShape,
    #[error("substitution grammar alphabet/word/role limits")]
    GrammarInput,
    #[error("substitution grammar context basis alphabet changed")]
    BasisAlphabetChanged,
    #[error("{0}")]
    Model(model::Error),
    #[error("{0}")]
    Callback(Arc<dyn error::Error + Send + Sync>),
}

impl Error {
    /// Report a failure from a caller-defined proposal policy.
    pub fn message(message: String) -> Self {
        Self {
            kind: Kind::Message(message),
        }
    }

    /// Preserve a membership callback failure without interpreting caller policy.
    pub fn callback(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self {
            kind: Kind::Callback(Arc::new(source)),
        }
    }

    pub(crate) fn alphabet_limit(actual: usize, maximum: usize) -> Self {
        Self {
            kind: Kind::AlphabetLimit { actual, maximum },
        }
    }

    pub(crate) fn seed_shape() -> Self {
        Self {
            kind: Kind::SeedShape,
        }
    }

    pub(crate) fn grammar_input() -> Self {
        Self {
            kind: Kind::GrammarInput,
        }
    }

    pub(crate) fn basis_alphabet_changed() -> Self {
        Self {
            kind: Kind::BasisAlphabetChanged,
        }
    }
}

impl From<model::Error> for Error {
    fn from(error: model::Error) -> Self {
        Self {
            kind: Kind::Model(error),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.kind, formatter)
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match &self.kind {
            Kind::Model(source) => Some(source),
            Kind::Callback(source) => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl serde::Serialize for Error {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(test)]
#[path = "error_test.rs"]
mod tests;
