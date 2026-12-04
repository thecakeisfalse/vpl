//! Packed multilinear tree transitions over the canonical typed VPA signature.

use crate::{Error, ModelOperation, ModelOperation as Op, Result, TreeAutomaton, signature};
use kernel::{Kernel, MAX_ALPHABET_SIZE, MAX_DIMENSION, Role};
use std::collections::BTreeMap;

/// Coefficient data proposed for construction; this value has no validity claim.
/// [`LinearTreeAutomaton::new`] consumes it and checks the full representation before prediction.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LinearTreeData {
    /// Flat sort dimensions, B_s then F_s for each module.
    pub dimensions: Vec<usize>,
    /// Complete canonical operation tables with packed GF(2) output vectors.
    #[serde(serialize_with = "serialize_tables")]
    pub tables: BTreeMap<ModelOperation, Vec<u64>>,
    /// Packed accepting functional for the root output sort.
    pub final_vector: u64,
}

/// Checked GF(2) tree transitions with a root acceptance functional.
/// The caller owns the kernel; this automaton cannot outlive that borrow.
#[derive(Debug, serde::Serialize)]
pub struct LinearTreeAutomaton<'k, K: Kernel> {
    #[serde(skip)]
    kernel: &'k K,
    rank: usize,
    #[serde(flatten)]
    data: LinearTreeData,
}

impl<'k, K: Kernel> LinearTreeAutomaton<'k, K> {
    /// Check every dimension, table and coefficient before accepting the data.
    /// The alphabet may be empty; at most 64 symbols and rank 63 are supported.
    pub fn new(kernel: &'k K, roles: &[Role], data: LinearTreeData) -> Result<Self> {
        let bad = |reason| Error::InvalidModel { reason };
        let alphabet_size = roles.len();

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

        for (symbol, role) in roles.iter().enumerate() {
            if *role != Role::Call && data.dimensions[2 * (symbol + 1)..2 * (symbol + 2)] != [0, 0]
            {
                return Err(bad("non-call symbol has an active module"));
            }
        }

        let signature = signature(roles);

        if signature.len() != data.tables.len() {
            return Err(bad("operation table count does not match signature"));
        }

        for op in signature {
            let table = data
                .tables
                .get(&op)
                .ok_or_else(|| bad("missing operation table"))?;

            let size = op
                .table_rows(&data.dimensions)
                .ok_or_else(|| bad("operation table size overflows"))?;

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

    /// Construct a constant language with all symbols interpreted as internal.
    ///
    /// # Errors
    /// Rejects an alphabet outside the packed representation limit.
    pub fn constant(kernel: &'k K, alphabet_size: usize, accepted: bool) -> Result<Self> {
        if alphabet_size > MAX_ALPHABET_SIZE {
            return Err(Error::InvalidModel {
                reason: "alphabet size exceeds 64",
            });
        }

        let roles = vec![Role::Internal; alphabet_size];
        let mut dimensions = vec![0; 2 * (alphabet_size + 1)];

        dimensions[0] = usize::from(accepted);
        dimensions[1] = usize::from(accepted);

        let tables = signature(&roles)
            .into_iter()
            .map(|operation| {
                let rows = if operation.arity() == 0 || accepted {
                    1
                } else {
                    0
                };
                (operation, vec![u64::from(accepted); rows])
            })
            .collect();

        Self::new(
            kernel,
            &roles,
            LinearTreeData {
                dimensions,
                tables,
                final_vector: u64::from(accepted),
            },
        )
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

    fn apply_linear(&self, coefficients: u64, columns: usize, rows: &[u64]) -> u64 {
        let vector = gf2::Vector::from_bits(rows.len(), coefficients)
            .expect("checked operands fit the operation's input sort");
        let matrix = gf2::MatrixView::from_packed_slice(columns, rows)
            .expect("checked tables fit their output sort");

        self.kernel
            .combine(vector, matrix)
            .expect("kernel multiplication is total for compatible checked operands")
            .bits()
    }

    pub(crate) fn scalar_product(&self, sort: usize, left: u64, right: u64) -> bool {
        let dimension = self.data.dimensions[sort];
        let left = gf2::Vector::from_bits(dimension, left)
            .expect("reachable model states fit their declared sort");
        let right = gf2::Vector::from_bits(dimension, right)
            .expect("checked functionals fit their declared sort");

        self.kernel
            .dot(left, right)
            .expect("kernel scalar products are total for equally sized checked vectors")
    }

    pub(crate) fn apply(&self, op: Op, x: u64, y: u64) -> u64 {
        let table = &self.data.tables[&op];
        let inputs = op.input_sorts();
        let output = op.output_sort().expect("model tables contain no holes");
        let columns = self.data.dimensions[output];

        match inputs.as_slice() {
            [] => table[0],
            [_] => self.apply_linear(x, columns, table),
            [s, t] => {
                let mut z = 0;
                let width = self.data.dimensions[*t];

                for i in 0..self.data.dimensions[*s] {
                    if x >> i & 1 != 0 {
                        z ^= self.apply_linear(y, columns, &table[i * width..(i + 1) * width]);
                    }
                }

                z
            }
            _ => unreachable!(),
        }
    }
}

impl<K: Kernel> TreeAutomaton for LinearTreeAutomaton<'_, K> {
    type State = u64;

    fn operations(&self) -> impl Iterator<Item = Op> {
        self.data.tables.keys().copied()
    }

    fn transition(&self, operation: Op, children: &[u64]) -> Result<u64> {
        if children.len() != operation.arity() {
            return Err(Error::InvalidArity {
                operation,
                expected: operation.arity(),
                actual: children.len(),
            });
        }

        self.evaluate(
            operation,
            children.first().copied().unwrap_or(0),
            children.get(1).copied().unwrap_or(0),
        )
    }

    fn is_accepting(&self, state: &u64) -> bool {
        self.scalar_product(1, *state, self.data.final_vector)
    }
}

fn mask(dimension: usize) -> u64 {
    (1u64 << dimension) - 1
}

pub(crate) fn serialize_tables<S: serde::Serializer>(
    tables: &BTreeMap<ModelOperation, Vec<u64>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(tables.iter())
}
