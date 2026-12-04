#![forbid(unsafe_code)]
//! Checked linear models, equivalent VPA expansion and replaceable presentation.
//! No membership oracle, learner state or solver is required.

mod automaton;
mod automaton_display;
mod error;
mod linear_tree_automaton;
mod model;
mod operation;
mod printer;
mod tree_automaton;

pub use automaton::{ExportLimits, StackAction, StackSymbol, Transition, Vpa};
pub use error::{Error, ExportError, Result};
pub use linear_tree_automaton::{LinearTreeAutomaton, LinearTreeData};
pub use model::{Model, ModelData};
pub use operation::{Op as ModelOperation, signature};
pub use printer::{DotPrinter, ModelPrinter};
pub use tree_automaton::TreeAutomaton;
