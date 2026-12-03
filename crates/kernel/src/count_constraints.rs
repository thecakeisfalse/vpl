//! Indexed symbol-count constraints and incremental free-coordinate traversal.
//!
//! This cursor restarts when the kernel rank changes and advances before
//! evaluating a candidate. Arithmetic failure is reported to the learner.

use crate::MAX_ALPHABET_SIZE;
use crate::Role;
use crate::rational::Rational as Q;
use crate::{Error, Result};
/// Check balanced prefixes and final height for the given visibility roles.
/// Unknown symbol indices return false.
pub fn balanced(word: &[usize], theta: &[Role]) -> bool {
    let mut depth = 0usize;

    for &a in word {
        match theta.get(a) {
            Some(Role::Internal) => (),
            Some(Role::Call) => depth += 1,
            Some(Role::Return) => {
                if depth == 0 {
                    return false;
                }

                depth -= 1;
            }
            _ => return false,
        }
    }

    depth == 0
}

/// Exact rational RREF of positive-word symbol counts.
#[derive(Clone, Debug)]
pub struct CountConstraints {
    a: usize,
    rows: Vec<(usize, Vec<Q>)>,
}

impl CountConstraints {
    /// Start with no equations over at most 64 alphabet symbols.
    pub fn new(a: usize) -> Result<Self> {
        if a > MAX_ALPHABET_SIZE {
            return Err(Error::AlphabetLimit { actual: a });
        }
        Ok(Self { a, rows: vec![] })
    }

    /// Number of independent count equations.
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    fn free(&self) -> Vec<usize> {
        (0..self.a)
            .filter(|i| !self.rows.iter().any(|(p, _)| p == i))
            .collect()
    }

    /// Add verified positive evidence, returning whether the rank increased.
    /// Invalid indices and arithmetic failure leave the equations unchanged.
    pub fn add(&mut self, w: &[usize]) -> Result<bool> {
        let mut v = vec![Q::ZERO; self.a];

        for (position, &a) in w.iter().enumerate() {
            let value = v.get_mut(a).ok_or(Error::UnknownSymbol { position })?;
            *value = value.add(Q::integer(1))?;
        }

        for (p, row) in &self.rows {
            let q = v[*p];
            if q.numerator != 0 {
                for j in 0..self.a {
                    v[j] = v[j].sub(q.mul(row[j])?)?;
                }
            }
        }

        let Some(p) = v.iter().position(|q| q.numerator != 0) else {
            return Ok(false);
        };
        let q = v[p];

        for x in &mut v {
            *x = x.div(q)?;
        }

        // Commit the new RREF only after all checked operations succeed.
        let mut next = self.rows.clone();

        for (_, row) in &mut next {
            let q = row[p];
            if q.numerator != 0 {
                for j in 0..self.a {
                    row[j] = row[j].sub(q.mul(v[j])?)?;
                }
            }
        }

        next.push((p, v));
        next.sort_by_key(|(p, _)| *p);
        self.rows = next;
        Ok(true)
    }
}

/// Advance an assignment in Internal/Call/Return lexicographic order.
/// Return false on exhaustion, resetting every role to Internal.
pub fn advance_roles(roles: &mut [Role]) -> bool {
    for role in roles.iter_mut().rev() {
        match role {
            Role::Internal => {
                *role = Role::Call;
                return true;
            }
            Role::Call => {
                *role = Role::Return;
                return true;
            }
            Role::Return => *role = Role::Internal,
        }
    }

    false
}

/// Incremental role traversal that restarts when the observed rank changes.
/// Continue using the same kernel, extended only through `CountConstraints::add`.
#[derive(Clone)]
pub struct Cursor {
    rank: usize,
    digits: Vec<Role>,
    done: bool,
}

impl Cursor {
    /// Start traversal in free-coordinate order, all-internal first.
    pub fn new(k: &CountConstraints) -> Self {
        Self {
            rank: k.rank(),
            digits: vec![Role::Internal; k.free().len()],
            done: false,
        }
    }

    /// None = completed; Some(None) = one non-ternary vector rejected.
    /// Prefix/visited/certificate validation is the caller's responsibility.
    pub fn step(&mut self, k: &CountConstraints) -> Result<Option<Option<Vec<Role>>>> {
        if self.rank != k.rank() {
            *self = Self::new(k);
        }

        if self.done {
            return Ok(None);
        }

        let free = k.free();
        let mut h = vec![Q::ZERO; k.a];

        for (&i, &d) in free.iter().zip(&self.digits) {
            h[i] = Q::integer(d.delta());
        }

        self.done = !advance_roles(&mut self.digits);

        for (p, row) in &k.rows {
            let mut q = Q::ZERO;
            for &j in &free {
                q = q.add(row[j].mul(h[j])?)?;
            }
            h[*p] = q.neg()?;
        }

        let mut theta = vec![];

        for q in h {
            if q.denominator != 1 || !(-1..=1).contains(&q.numerator) {
                return Ok(Some(None));
            }

            theta.push(match q.numerator {
                0 => Role::Internal,
                1 => Role::Call,
                -1 => Role::Return,
                _ => unreachable!(),
            });
        }

        Ok(Some(Some(theta)))
    }
}

#[cfg(test)]
#[path = "count_constraints_test.rs"]
mod tests;
