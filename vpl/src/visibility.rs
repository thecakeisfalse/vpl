use crate::rational::Rational;
use crate::{Error, Result, Word};

/// A candidate visibility role, independent of GF(2) algebra coefficients.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Role {
    /// Leaves the stack height unchanged.
    Internal,
    /// Pushes onto the stack.
    Call,
    /// Pops from the stack (not permitted at depth zero in well-matched words).
    Return,
}

impl Role {
    /// Signed stack-height change.
    pub fn height_delta(self) -> i8 {
        match self {
            Self::Internal => 0,
            Self::Call => 1,
            Self::Return => -1,
        }
    }
}

/// Exactly one candidate role per symbol, in alphabet order.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Partition {
    roles: Vec<Role>,
}

impl Partition {
    /// Construct a partition. This does not certify anything about a language.
    pub fn new(roles: Vec<Role>) -> Self {
        Self { roles }
    }

    /// Role assignments in the original alphabet order.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }

    /// Check every prefix has nonnegative height and the final height is zero.
    pub fn is_well_matched(&self, word: &Word) -> Result<bool> {
        word.check_alphabet(self.roles.len())?;
        let mut depth = 0usize;
        for &symbol in word.as_indices() {
            match self.roles[symbol] {
                Role::Internal => (),
                Role::Call => depth += 1,
                Role::Return if depth == 0 => return Ok(false),
                Role::Return => depth -= 1,
            }
        }
        Ok(depth == 0)
    }
}

/// Exact rational count constraints from observed positive words.
///
/// If all positive words are well matched for a true partition, their symbol
/// count vectors are orthogonal to its height-change vector. R01 computes an
/// exact RREF and enumerates ternary vectors in its nullspace. These constraints
/// are necessary, not sufficient: prefixes and language structure require
/// separate validation. The all-internal partition always satisfies counts.
#[derive(Clone, Debug)]
pub struct VisibilityKernel {
    alphabet_size: usize,
    rows: Vec<(usize, Vec<Rational>)>,
}

impl VisibilityKernel {
    /// Construct an empty kernel, preserving R01's alphabet limit of 64.
    pub fn new(alphabet_size: usize) -> Result<Self> {
        if alphabet_size > 64 {
            return Err(Error::AlphabetLimit {
                actual: alphabet_size,
            });
        }
        Ok(Self {
            alphabet_size,
            rows: Vec::new(),
        })
    }

    /// Number of alphabet entries.
    pub fn alphabet_size(&self) -> usize {
        self.alphabet_size
    }

    /// Rank of the symbol-count equations, not the number of automaton states.
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    /// Number of free rational coordinates.
    pub fn nullity(&self) -> usize {
        self.alphabet_size - self.rank()
    }

    /// Add a word known to be positive; return whether the rank increased.
    ///
    /// The caller must obtain the positive label from the real membership
    /// function. Invalid input or arithmetic failure leaves the kernel intact.
    /// A dependent row can still add a new prefix constraint, so the learner
    /// must keep the original positive words even when this returns `false`.
    pub fn observe_positive(&mut self, word: &Word) -> Result<bool> {
        word.check_alphabet(self.alphabet_size)?;
        let mut vector = vec![Rational::ZERO; self.alphabet_size];
        for &symbol in word.as_indices() {
            // Counts are bounded by the allocated word length (usize).
            vector[symbol].numerator += 1;
        }
        for (pivot, row) in &self.rows {
            let coefficient = vector[*pivot];
            if coefficient.numerator != 0 {
                subtract_scaled(&mut vector, row, coefficient)?;
            }
        }
        let Some(pivot) = vector.iter().position(|q| q.numerator != 0) else {
            return Ok(false);
        };
        let coefficient = vector[pivot];
        for value in &mut vector {
            *value = value.div(coefficient)?;
        }
        // Transactional commit: no partially reduced kernel on overflow.
        let mut next = self.rows.clone();
        for (_, row) in &mut next {
            let coefficient = row[pivot];
            if coefficient.numerator != 0 {
                subtract_scaled(row, &vector, coefficient)?;
            }
        }
        next.push((pivot, vector));
        next.sort_by_key(|(pivot, _)| *pivot);
        self.rows = next;
        Ok(true)
    }

    /// Begin R01's free-coordinate enumeration for a snapshot of this kernel.
    ///
    /// An owned snapshot lets a controller retain its cursor between queries
    /// without self-references. Recreate it when count constraints change;
    /// existing cursors keep enumerating their original snapshot.
    pub fn candidates(&self) -> RoleCandidates {
        let free = (0..self.alphabet_size)
            .filter(|i| !self.rows.iter().any(|(pivot, _)| pivot == i))
            .collect::<Vec<_>>();
        RoleCandidates {
            kernel: self.clone(),
            digits: vec![0; free.len()],
            free,
            done: false,
        }
    }
}

fn subtract_scaled(target: &mut [Rational], row: &[Rational], coefficient: Rational) -> Result<()> {
    for (value, &basis) in target.iter_mut().zip(row) {
        *value = value.sub(coefficient.mul(basis)?)?;
    }
    Ok(())
}

/// One unit of free-coordinate enumeration (including rejected vectors).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RoleStep {
    /// A ternary vector satisfying the count equations; prefixes are unchecked.
    Candidate(Partition),
    /// This free-coordinate assignment induces a non-ternary pivot value.
    NonTernary,
    /// All assignments were enumerated. This is not language equivalence.
    Exhausted,
}

/// Bounded-work cursor over the nullspace of an immutable count-kernel snapshot.
///
/// Without arithmetic failure there are exactly `3^nullity` non-exhausted steps.
/// This retains R01's candidate order, including all-internal first.
pub struct RoleCandidates {
    kernel: VisibilityKernel,
    free: Vec<usize>,
    digits: Vec<u8>,
    done: bool,
}

impl RoleCandidates {
    /// Try one assignment. Overflow is an error, never a rejected partition.
    /// On error the cursor does not advance, so no assignment is silently lost.
    pub fn step(&mut self) -> Result<RoleStep> {
        if self.done {
            return Ok(RoleStep::Exhausted);
        }
        let mut heights = vec![Rational::ZERO; self.kernel.alphabet_size];
        for (&i, &digit) in self.free.iter().zip(&self.digits) {
            heights[i] = Rational::integer([0, 1, -1][digit as usize]);
        }
        for (pivot, row) in &self.kernel.rows {
            let mut value = Rational::ZERO;
            for &j in &self.free {
                value = value.add(row[j].mul(heights[j])?)?;
            }
            heights[*pivot] = value.neg()?;
        }
        let mut roles = Vec::with_capacity(heights.len());
        let mut step = RoleStep::NonTernary;
        for value in heights {
            if value.denominator != 1 {
                break;
            }
            let role = match value.numerator {
                0 => Role::Internal,
                1 => Role::Call,
                -1 => Role::Return,
                _ => break,
            };
            roles.push(role);
        }
        if roles.len() == self.kernel.alphabet_size {
            step = RoleStep::Candidate(Partition::new(roles));
        }
        self.done = true;
        for digit in self.digits.iter_mut().rev() {
            if *digit < 2 {
                *digit += 1;
                self.done = false;
                break;
            }
            *digit = 0;
        }
        Ok(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Alphabet;

    #[test]
    fn arithmetic_failure_preserves_kernel_and_cursor() {
        // A synthetic exact RREF forces an overflowing elimination intermediate
        // without allocating an unrealistically long membership-query word.
        let mut kernel = VisibilityKernel {
            alphabet_size: 3,
            rows: vec![(
                0,
                vec![
                    Rational::integer(1),
                    Rational::integer(i128::MAX),
                    Rational::integer(-i128::MAX),
                ],
            )],
        };
        let before = kernel.rows.clone();
        let word = Alphabet::new(0..3).unwrap().word([1, 2]).unwrap();
        assert_eq!(kernel.observe_positive(&word), Err(Error::ArithmeticLimit));
        assert_eq!(kernel.rows, before);

        kernel.rows[0].1[2] = Rational::integer(i128::MAX);
        let mut cursor = kernel.candidates();
        cursor.digits = vec![1, 1];
        assert_eq!(cursor.step(), Err(Error::ArithmeticLimit));
        assert_eq!(cursor.digits, vec![1, 1]);
        assert_eq!(cursor.step(), Err(Error::ArithmeticLimit));
        assert!(!cursor.done);
    }
}
