#![forbid(unsafe_code)]
//! Alphabets, exact visibility constraints and packed binary linear algebra.
//!
//! The kernel performs no membership queries and starts no external processes.
//!
//! ```
//! use kernel::RoleStep;
//! use kernel::count_constraints::{CountConstraints, Cursor, balanced};
//!
//! let mut constraints = CountConstraints::new(3)?;
//!
//! constraints.add(&[2])?;
//! constraints.add(&[0, 2, 1])?;
//!
//! let mut cursor = Cursor::new(&constraints);
//!
//! loop {
//!     match cursor.step(&constraints)? {
//!         RoleStep::Candidate(roles) if balanced(&[0, 2, 1], &roles) => {
//!             println!("candidate roles: {roles:?}");
//!         }
//!         RoleStep::Candidate(_) | RoleStep::Pending => (),
//!         RoleStep::Exhausted => break,
//!     }
//! }
//!
//! # Ok::<(), kernel::Error>(())
//! ```

mod alphabet;
pub mod count_constraints;
mod error;
pub mod gf2;
mod kernel;
mod limits;
mod rational;
mod role;

pub use alphabet::{Alphabet, Word};
pub use count_constraints::RoleStep;
pub use error::{Error, Result};
pub use kernel::{CountSpace, ExactKernel, Kernel, RoleScan};
pub use limits::{MAX_ALPHABET_SIZE, MAX_DIMENSION, PACKED_BITS};
pub use rational::gcd;
pub use role::Role;
