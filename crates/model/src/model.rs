//! Word-language hypotheses combining visibility roles with tree transitions.

use crate::{
    Error, LinearTreeAutomaton, LinearTreeData, ModelOperation, ModelOperation as Op, Result,
    signature,
};
use kernel::{Kernel, MAX_ALPHABET_SIZE, Role, Word};
use std::collections::BTreeMap;

/// Coefficient data proposed for construction; this value has no validity claim.
/// `Model::new` consumes it and checks the full representation before prediction.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ModelData {
    /// Visibility roles in the original alphabet order.
    pub roles: Vec<Role>,
    /// Flat sort dimensions, B_s then F_s for each module.
    pub dimensions: Vec<usize>,
    /// Complete canonical operation tables with packed GF(2) output vectors.
    #[serde(serialize_with = "crate::linear_tree_automaton::serialize_tables")]
    pub tables: BTreeMap<ModelOperation, Vec<u64>>,
    /// Packed accepting functional for the root output sort.
    pub final_vector: u64,
}

/// Immutable GF(2) representation, checked with its borrowed kernel.
/// Its language need not equal a membership oracle used by a learner.
/// The caller owns the kernel; a model cannot outlive that borrow.
///
/// ```compile_fail
/// use kernel::ExactKernel;
/// use model::Model;
///
/// let model;
///
/// {
///     let kernel = ExactKernel;
///
///     model = Model::rejecting(&kernel, 1).expect("one-symbol empty model is valid");
/// }
///
/// assert!(!model.accepts_indices(&[]).expect("empty word is in the alphabet"));
/// ```
#[derive(Debug, serde::Serialize)]
#[serde(bound(serialize = ""))]
pub struct Model<'k, K: Kernel> {
    roles: Vec<Role>,
    #[serde(flatten)]
    automaton: LinearTreeAutomaton<'k, K>,
}

impl<'k, K: Kernel> Model<'k, K> {
    /// Check visibility roles and the complete linear tree representation.
    pub fn new(kernel: &'k K, data: ModelData) -> Result<Self> {
        let ModelData {
            roles,
            dimensions,
            tables,
            final_vector,
        } = data;
        let automaton = LinearTreeAutomaton::new(
            kernel,
            &roles,
            LinearTreeData {
                dimensions,
                tables,
                final_vector,
            },
        )?;

        Ok(Self { roles, automaton })
    }

    /// The tree automaton interpreted by this word-language hypothesis.
    pub fn automaton(&self) -> &LinearTreeAutomaton<'k, K> {
        &self.automaton
    }

    /// Construct the empty language using the supplied mathematical implementation.
    pub fn rejecting(kernel: &'k K, alphabet_size: usize) -> Result<Self> {
        if alphabet_size > MAX_ALPHABET_SIZE {
            return Err(Error::InvalidModel {
                reason: "alphabet size exceeds 64",
            });
        }

        let roles = vec![Role::Internal; alphabet_size];
        let data = ModelData {
            tables: signature(&roles)
                .into_iter()
                .map(|op| (op, if op.arity() == 0 { vec![0] } else { vec![] }))
                .collect(),
            roles,
            dimensions: vec![0; 2 * (alphabet_size + 1)],
            final_vector: 0,
        };

        Self::new(kernel, data)
    }

    /// Predict membership after checking the word's alphabet size.
    pub fn accepts(&self, word: &Word) -> Result<bool> {
        word.check_alphabet(self.alphabet_size())?;
        self.accepts_indices(word.as_indices())
    }

    /// Predict membership after validating every compact symbol index.
    pub fn accepts_indices(&self, indices: &[usize]) -> Result<bool> {
        if let Some(position) = indices.iter().position(|&i| i >= self.alphabet_size()) {
            return Err(kernel::Error::UnknownSymbol { position }.into());
        }
        Ok(self.predict(indices))
    }

    /// Size of the ordered alphabet used for this model.
    pub fn alphabet_size(&self) -> usize {
        self.roles.len()
    }

    /// Inferred roles in the caller's original alphabet order.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }

    /// Total GF(2) rank, distinct from an explicit VPA state count.
    pub fn rank(&self) -> usize {
        self.automaton.rank()
    }

    /// Dimensions in canonical sort order.
    pub fn dimensions(&self) -> &[usize] {
        self.automaton.dimensions()
    }

    /// Root acceptance functional.
    pub fn final_vector(&self) -> u64 {
        self.automaton.final_vector()
    }

    /// Canonical operation coefficient tables.
    pub fn tables(&self) -> &BTreeMap<ModelOperation, Vec<u64>> {
        self.automaton.tables()
    }

    /// The one borrowed mathematical implementation.
    pub fn kernel(&self) -> &K {
        self.automaton.kernel()
    }

    /// Evaluate an operation through the checked tree automaton.
    pub fn evaluate(&self, operation: Op, left: u64, right: u64) -> Result<u64> {
        self.automaton.evaluate(operation, left, right)
    }

    pub(crate) fn apply(&self, operation: Op, left: u64, right: u64) -> u64 {
        self.automaton.apply(operation, left, right)
    }

    fn predict(&self, w: &[usize]) -> bool {
        if self.automaton.dimensions()[1] == 0 {
            return false;
        }

        let mut s = 0;
        let mut v = self.apply(Op::E(0), 0, 0);
        let mut g = (0..self.automaton.dimensions()[1])
            .map(|i| 1 << i)
            .collect::<Vec<u64>>();
        let mut stack = vec![];

        for &a in w {
            match self.roles[a] {
                Role::Internal => v = self.apply(Op::I(s, a), v, 0),
                Role::Call => {
                    let j = (0..self.automaton.dimensions()[2 * (a + 1) + 1])
                        .map(|i| self.apply(Op::K(s, a), v, 1 << i))
                        .collect::<Vec<_>>();

                    stack.push((s, v, g.clone(), a));
                    g = j.iter().map(|&x| self.kernel().combine(x, &g)).collect();
                    s = a + 1;
                    v = self.apply(Op::E(s), 0, 0);
                }
                Role::Return => {
                    if let Some((s0, v0, g0, c)) = stack.pop() {
                        v = self.apply(Op::P(s0, c, a), v0, v);
                        s = s0;
                        g = g0;
                    } else {
                        debug_assert_eq!(s, 0);
                        v = self.apply(Op::D(a), v, 0);
                    }
                }
            }
        }

        self.kernel().dot(
            self.kernel().combine(self.apply(Op::U(s), v, 0), &g),
            self.automaton.final_vector(),
        )
    }

    /// Serialize the model data as JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("model fields are serializable")
    }
}

#[cfg(test)]
#[path = "model_test.rs"]
mod tests;
