#![forbid(unsafe_code)]
//! Alphabets, exact visibility constraints and packed binary linear algebra.
//!
//! The kernel performs no membership queries and starts no external processes.
//!
//! ```
//! use kernel::count::{Cursor, Kernel, balanced};
//!
//! let mut kernel = Kernel::new(3)?;
//!
//! kernel.add(&[2])?;
//! kernel.add(&[0, 2, 1])?;
//!
//! let mut cursor = Cursor::new(&kernel);
//!
//! while let Some(candidate) = cursor.step(&kernel)? {
//!     if let Some(roles) = candidate
//!         && balanced(&[0, 2, 1], &roles)
//!     {
//!         // A necessary visibility constraint, not language equivalence.
//!     }
//! }
//!
//! # Ok::<(), kernel::Error>(())
//! ```

mod alphabet;
mod backend;
pub mod count;
mod error;
pub mod gf2;
mod rational;
mod role;

pub use alphabet::{Alphabet, Word};
pub use backend::{CountSpace, ExactKernel, Kernel, RoleScan, RoleStep, SharedKernel};
pub use error::{Error, Result};
pub use rational::gcd;
pub use role::Role;
