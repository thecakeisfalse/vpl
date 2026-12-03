//! A checked, immutable representation independent of the learning process.

use crate::{Error, ModelOperation, ModelOperation as Op, Result, signature};
use kernel::{Kernel, MAX_ALPHABET_SIZE, MAX_DIMENSION, Role, Word};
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
    #[serde(serialize_with = "serialize_tables")]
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
pub struct Model<'k, K: Kernel> {
    #[serde(skip)]
    kernel: &'k K,
    rank: usize,
    #[serde(flatten)]
    data: ModelData,
}

impl<'k, K: Kernel> Model<'k, K> {
    /// Check every dimension, table and coefficient before accepting the data.
    /// The alphabet may be empty; at most 64 symbols and rank 63 are supported.
    pub fn new(kernel: &'k K, data: ModelData) -> Result<Self> {
        let bad = |reason| Error::InvalidModel { reason };
        let alphabet_size = data.roles.len();

        if alphabet_size > MAX_ALPHABET_SIZE {
            return Err(bad("alphabet size exceeds 64"));
        }
        if data.dimensions.len() != 2 * (alphabet_size + 1) {
            return Err(bad("invalid component dimension count"));
        }

        let rank = data.dimensions.iter().try_fold(0usize, |sum, &dim| {
            if dim > MAX_DIMENSION {
                return Err(bad("component dimension exceeds 63"));
            }

            sum.checked_add(dim)
                .ok_or_else(|| bad("dimension sum overflows"))
        })?;

        if rank > MAX_DIMENSION {
            return Err(bad("invalid total rank"));
        }

        for (symbol, role) in data.roles.iter().enumerate() {
            if *role != Role::Call && data.dimensions[2 * (symbol + 1)..2 * (symbol + 2)] != [0, 0]
            {
                return Err(bad("non-call symbol has an active module"));
            }
        }

        let signature = signature(&data.roles);

        if signature.len() != data.tables.len() {
            return Err(bad("operation table count does not match signature"));
        }

        for op in signature {
            let table = data
                .tables
                .get(&op)
                .ok_or_else(|| bad("missing operation table"))?;

            let size = op.input_sorts().iter().try_fold(1usize, |size, &sort| {
                size.checked_mul(data.dimensions[sort])
                    .ok_or_else(|| bad("operation table size overflows"))
            })?;

            if table.len() != size {
                return Err(bad("operation table has wrong shape"));
            }

            let sort = op
                .output_sort()
                .ok_or_else(|| bad("hole in model signature"))?;
            let mask = mask(data.dimensions[sort]);

            if table.iter().any(|&value| value & !mask != 0) {
                return Err(bad("operation table has bits above output dimension"));
            }
        }

        if data.final_vector & !mask(data.dimensions[1]) != 0 {
            return Err(bad("final vector has bits above root output dimension"));
        }

        Ok(Self { kernel, rank, data })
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
        self.data.roles.len()
    }

    /// Inferred roles in the caller's original alphabet order.
    pub fn roles(&self) -> &[Role] {
        &self.data.roles
    }

    /// Total GF(2) rank (not a claim about a minimal VPA state count).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Dimensions in canonical flat sort order, B_s then F_s for each module.
    pub fn dimensions(&self) -> &[usize] {
        &self.data.dimensions
    }

    /// The final packed GF(2) root-output vector.
    pub fn final_vector(&self) -> u64 {
        self.data.final_vector
    }

    /// Immutable canonical algebra tables; coefficients lie in GF(2).
    pub fn tables(&self) -> &BTreeMap<ModelOperation, Vec<u64>> {
        &self.data.tables
    }

    /// The mathematical implementation borrowed when the model was constructed.
    pub fn kernel(&self) -> &K {
        self.kernel
    }

    /// Evaluate a canonical operation on packed input vectors.
    /// Unused operands are ignored; used operands must fit their declared sorts.
    pub fn evaluate(&self, operation: ModelOperation, left: u64, right: u64) -> Result<u64> {
        if !self.data.tables.contains_key(&operation) {
            return Err(Error::UnknownOperation { operation });
        }

        for (input, sort) in operation.input_sorts().into_iter().enumerate() {
            let value = [left, right][input];

            if value & !mask(self.data.dimensions[sort]) != 0 {
                return Err(Error::InvalidOperand { operation, input });
            }
        }

        Ok(self.apply(operation, left, right))
    }

    pub(crate) fn apply(&self, op: Op, x: u64, y: u64) -> u64 {
        let table = &self.data.tables[&op];
        let inputs = op.input_sorts();

        match inputs.as_slice() {
            [] => table[0],
            [_] => self.kernel.combine(x, table),
            [s, t] => {
                let mut z = 0;
                let width = self.data.dimensions[*t];

                for i in 0..self.data.dimensions[*s] {
                    if x >> i & 1 != 0 {
                        z ^= self.kernel.combine(y, &table[i * width..(i + 1) * width]);
                    }
                }

                z
            }
            _ => unreachable!(),
        }
    }

    fn predict(&self, w: &[usize]) -> bool {
        if self.data.dimensions[1] == 0 {
            return false;
        }

        let mut s = 0;
        let mut v = self.apply(Op::E(0), 0, 0);
        let mut g = (0..self.data.dimensions[1])
            .map(|i| 1 << i)
            .collect::<Vec<u64>>();
        let mut stack = vec![];

        for &a in w {
            match self.data.roles[a] {
                Role::Internal => v = self.apply(Op::I(s, a), v, 0),
                Role::Call => {
                    let j = (0..self.data.dimensions[2 * (a + 1) + 1])
                        .map(|i| self.apply(Op::K(s, a), v, 1 << i))
                        .collect::<Vec<_>>();

                    stack.push((s, v, g.clone(), a));
                    g = j.iter().map(|&x| self.kernel.combine(x, &g)).collect();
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

        self.kernel.dot(
            self.kernel.combine(self.apply(Op::U(s), v, 0), &g),
            self.data.final_vector,
        )
    }

    /// Serialize the model data as JSON.
    pub fn to_json(&self) -> String {
        // Every data field is an integer, enum or sequence; this String writer
        // cannot fail on these values and performs no external I/O.
        serde_json::to_string(self).expect("model fields are serializable")
    }
}

fn mask(dimension: usize) -> u64 {
    (1u64 << dimension) - 1
}

fn serialize_tables<S: serde::Serializer>(
    tables: &BTreeMap<ModelOperation, Vec<u64>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(tables.iter())
}

#[cfg(test)]
#[path = "model_test.rs"]
mod tests;
