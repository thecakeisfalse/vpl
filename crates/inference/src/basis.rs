//! Retained representatives and distinguishing contexts for a role assignment.

use crate::tree::TermId;
use kernel::Role;

/// Constructor language used by one observation basis.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TermDomain {
    /// All native VPA constructors, including unmatched calls and returns.
    General,
    /// Only constructors preserving well-matched words.
    WellMatched,
}

/// Observation progress retained independently of prepared fitting matrices.
#[derive(Clone, Debug)]
pub struct Basis {
    pub(crate) roles: Vec<Role>,
    pub(crate) domain: TermDomain,
    pub(crate) representatives: Vec<Vec<TermId>>,
    pub(crate) contexts: Vec<Vec<TermId>>,
}

impl Basis {
    /// Start a rank-one full-word basis from an actually paid positive term.
    /// A learning implementation validates types and observations during preparation.
    pub fn seed(roles: Vec<Role>, domain: TermDomain, positive: TermId) -> Self {
        let mut representatives = vec![vec![]; 2 * (roles.len() + 1)];
        let mut contexts = representatives.clone();
        representatives[1].push(positive);
        contexts[1].push(TermId::HOLE);
        Self::from_components(roles, domain, representatives, contexts)
    }

    /// Assemble retained representatives and contexts without performing observations.
    /// A learning implementation validates types, shapes and observations during preparation.
    /// Every supplied handle must belong to the same observation arena.
    pub fn from_components(
        roles: Vec<Role>,
        domain: TermDomain,
        representatives: Vec<Vec<TermId>>,
        contexts: Vec<Vec<TermId>>,
    ) -> Self {
        Self {
            roles,
            domain,
            representatives,
            contexts,
        }
    }

    /// Retain the basis at a worker checkpoint without copying fitted grids.
    /// Resuming this snapshot deliberately replays observations in `prepare`.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// The fixed visibility assignment interpreted by this basis.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }

    /// The constructor language admitted by this basis.
    pub fn domain(&self) -> TermDomain {
        self.domain
    }

    /// Total dimension across the signature sorts.
    pub fn rank(&self) -> usize {
        self.representatives.iter().map(Vec::len).sum()
    }

    /// Component dimensions in signature-sort order.
    pub fn dimensions(&self) -> impl Iterator<Item = usize> + '_ {
        self.representatives.iter().map(Vec::len)
    }
}
