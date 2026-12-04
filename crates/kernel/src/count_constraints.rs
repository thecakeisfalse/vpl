//! Indexed symbol-count constraints and incremental free-coordinate traversal.
//!
//! Traversal restarts when the constraint rank changes. Every step examines at
//! most one free-coordinate assignment and preserves checked rational arithmetic.

use crate::rational::Rational;
use crate::{CountSpace, Error, MAX_ALPHABET_SIZE, Result, Role, RoleStep};

/// Check balanced prefixes and final height for indexed visibility roles.
/// Unknown symbol indices return false.
pub fn balanced(word: &[usize], roles: &[Role]) -> bool {
    let mut depth = 0usize;

    for &symbol in word {
        match roles.get(symbol) {
            Some(Role::Internal) => (),
            Some(Role::Call) => depth += 1,
            Some(Role::Return) if depth > 0 => depth -= 1,
            _ => return false,
        }
    }

    depth == 0
}

fn subtract_scaled_row(
    row: &mut [Rational],
    pivot_row: &[Rational],
    coefficient: Rational,
) -> Result<()> {
    if coefficient.numerator == 0 {
        return Ok(());
    }

    for (value, &pivot_value) in row.iter_mut().zip(pivot_row) {
        *value = value.sub(coefficient.mul(pivot_value)?)?;
    }

    Ok(())
}

/// Exact rational RREF of positive-word symbol counts.
#[derive(Clone, Debug)]
pub struct CountConstraints {
    alphabet_size: usize,
    rows: Vec<(usize, Vec<Rational>)>,
}

impl CountConstraints {
    /// Start with no equations over at most 64 alphabet symbols.
    ///
    /// # Errors
    /// Rejects an alphabet larger than the supported representation.
    pub fn new(alphabet_size: usize) -> Result<Self> {
        if alphabet_size > MAX_ALPHABET_SIZE {
            return Err(Error::AlphabetLimit {
                actual: alphabet_size,
            });
        }

        Ok(Self {
            alphabet_size,
            rows: vec![],
        })
    }

    /// Number of independent count equations.
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    fn free_columns(&self) -> Vec<usize> {
        (0..self.alphabet_size)
            .filter(|column| !self.rows.iter().any(|(pivot, _)| pivot == column))
            .collect()
    }

    /// Add verified positive evidence, returning whether the rank increased.
    ///
    /// # Errors
    /// Invalid indices and arithmetic failure leave the equations unchanged.
    pub fn add(&mut self, word: &[usize]) -> Result<bool> {
        let mut equation = vec![Rational::ZERO; self.alphabet_size];

        for (position, &symbol) in word.iter().enumerate() {
            let count = equation
                .get_mut(symbol)
                .ok_or(Error::UnknownSymbol { position })?;

            *count = count.add(Rational::integer(1))?;
        }

        for (pivot, row) in &self.rows {
            let coefficient = equation[*pivot];

            subtract_scaled_row(&mut equation, row, coefficient)?;
        }

        let Some(pivot) = equation.iter().position(|value| value.numerator != 0) else {
            return Ok(false);
        };
        let divisor = equation[pivot];

        for value in &mut equation {
            *value = value.div(divisor)?;
        }

        let mut updated_rows = self.rows.clone();

        for (_, row) in &mut updated_rows {
            let coefficient = row[pivot];

            subtract_scaled_row(row, &equation, coefficient)?;
        }

        updated_rows.push((pivot, equation));
        updated_rows.sort_by_key(|(pivot, _)| *pivot);
        self.rows = updated_rows;
        Ok(true)
    }
}

impl CountSpace for CountConstraints {
    type Scan = Cursor;

    fn rank(&self) -> usize {
        CountConstraints::rank(self)
    }

    fn add(&mut self, word: &[usize]) -> Result<bool> {
        CountConstraints::add(self, word)
    }

    fn scan(&self) -> Self::Scan {
        Cursor::new(self)
    }

    fn step(&self, scan: &mut Self::Scan) -> Result<RoleStep> {
        scan.step(self)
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
/// Continue using the same constraints, extended only through `CountConstraints::add`.
#[derive(Clone, Debug)]
pub struct Cursor {
    rank: usize,
    free_roles: Vec<Role>,
    exhausted: bool,
}

impl Cursor {
    /// Start traversal in free-coordinate order, all-internal first.
    pub fn new(constraints: &CountConstraints) -> Self {
        Self {
            rank: constraints.rank(),
            free_roles: vec![Role::Internal; constraints.free_columns().len()],
            exhausted: false,
        }
    }

    /// Examine one assignment, yielding a candidate, a skipped assignment or exhaustion.
    /// Prefix, visited-set and certificate checks remain the caller's responsibility.
    ///
    /// # Errors
    /// Returns checked rational arithmetic failures while reconstructing dependent roles.
    pub fn step(&mut self, constraints: &CountConstraints) -> Result<RoleStep> {
        if self.rank != constraints.rank() {
            *self = Self::new(constraints);
        }

        if self.exhausted {
            return Ok(RoleStep::Exhausted);
        }

        let free_columns = constraints.free_columns();
        let mut assignment = vec![Rational::ZERO; constraints.alphabet_size];

        for (&column, &role) in free_columns.iter().zip(&self.free_roles) {
            assignment[column] = Rational::integer(role.delta());
        }

        self.exhausted = !advance_roles(&mut self.free_roles);

        for (pivot, row) in &constraints.rows {
            let mut sum = Rational::ZERO;

            for &column in &free_columns {
                sum = sum.add(row[column].mul(assignment[column])?)?;
            }

            assignment[*pivot] = sum.neg()?;
        }

        let mut roles = Vec::with_capacity(constraints.alphabet_size);

        for value in assignment {
            let role = match (value.denominator, value.numerator) {
                (1, 0) => Role::Internal,
                (1, 1) => Role::Call,
                (1, -1) => Role::Return,
                _ => return Ok(RoleStep::Pending),
            };

            roles.push(role);
        }

        Ok(RoleStep::Candidate(roles))
    }
}

#[cfg(test)]
#[path = "count_constraints_test.rs"]
mod tests;
