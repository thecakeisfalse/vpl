/// A candidate visibility role, independent of GF(2) algebra coefficients.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, serde::Serialize)]
pub enum Role {
    /// Leaves the stack height unchanged.
    Internal,
    /// Pushes onto the stack.
    Call,
    /// Pops from the stack (not permitted at depth zero in well-matched words).
    Return,
}

impl Role {
    /// Roles in the order used by finite assignment enumeration.
    pub const ALL: [Self; 3] = [Self::Internal, Self::Call, Self::Return];

    /// Integer encoding used by constraint solvers.
    pub const fn code(self) -> u8 {
        match self {
            Self::Internal => 0,
            Self::Call => 1,
            Self::Return => 2,
        }
    }

    /// Decode a solver value, rejecting values outside the role domain.
    pub const fn from_code(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::Internal),
            1 => Some(Self::Call),
            2 => Some(Self::Return),
            _ => None,
        }
    }

    /// Contribution to stack height: internal=0, call=+1, return=-1.
    pub const fn delta(self) -> i128 {
        match self {
            Self::Internal => 0,
            Self::Call => 1,
            Self::Return => -1,
        }
    }
}
