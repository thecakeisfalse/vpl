//! Checked model shape and predictions through its retained mathematical kernel.

use crate::ModelOperation;
use crate::{Error, Result, algebra::Hyp, tree};
use kernel::{Role, Word};
use std::collections::BTreeMap;

/// A checked GF(2) model for the caller's ordered alphabet.
///
/// Its roles are inferred candidate roles. Its acceptance predictions are an
/// approximation; neither the roles nor predictions carry an exactness claim.
#[derive(Clone, Debug)]
pub struct Model {
    hypothesis: Hyp,
}

impl Model {
    pub(crate) fn checked(hypothesis: Hyp, alphabet_size: usize) -> Result<Self> {
        let bad = |reason| Error::InvalidModel { reason };

        if hypothesis.roles.len() != alphabet_size {
            return Err(bad("role count does not match alphabet"));
        }

        if hypothesis.dims.len() != 2 * (alphabet_size + 1) {
            return Err(bad("invalid component dimension count"));
        }

        let rank = hypothesis.dims.iter().try_fold(0usize, |sum, &dim| {
            if dim > 63 {
                return Err(bad("component dimension exceeds 63"));
            }

            sum.checked_add(dim)
                .ok_or_else(|| bad("dimension sum overflows"))
        })?;

        if rank != hypothesis.n || rank > 63 {
            return Err(bad("invalid total rank"));
        }

        for (symbol, role) in hypothesis.roles.iter().enumerate() {
            if *role != Role::Call && hypothesis.dims[2 * (symbol + 1)..2 * (symbol + 2)] != [0, 0]
            {
                return Err(bad("non-call symbol has an active module"));
            }
        }

        let signature = tree::signature(&hypothesis.roles);

        if signature.len() != hypothesis.rows.len() {
            return Err(bad("operation table count does not match signature"));
        }

        for op in signature {
            let table = hypothesis
                .rows
                .get(&op)
                .ok_or_else(|| bad("missing operation table"))?;

            let size = op.input_sorts().iter().try_fold(1usize, |size, &sort| {
                size.checked_mul(hypothesis.dims[sort])
                    .ok_or_else(|| bad("operation table size overflows"))
            })?;

            if table.len() != size {
                return Err(bad("operation table has wrong shape"));
            }

            let sort = op
                .output_sort()
                .ok_or_else(|| bad("hole in model signature"))?;
            let mask = mask(hypothesis.dims[sort]);

            if table.iter().any(|&value| value & !mask != 0) {
                return Err(bad("operation table has bits above output dimension"));
            }
        }

        if hypothesis.final_ & !mask(hypothesis.dims[1]) != 0 {
            return Err(bad("final vector has bits above root output dimension"));
        }

        Ok(Self { hypothesis })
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
        Ok(self.hypothesis.accepts(indices))
    }

    /// Size of the ordered alphabet used for this model.
    pub fn alphabet_size(&self) -> usize {
        self.hypothesis.roles.len()
    }

    /// Inferred roles in the caller's original alphabet order.
    pub fn roles(&self) -> &[Role] {
        &self.hypothesis.roles
    }

    /// Total GF(2) rank (not a claim about a minimal VPA state count).
    pub fn rank(&self) -> usize {
        self.hypothesis.n
    }

    /// Dimensions in canonical flat sort order, B_s then F_s for each module.
    pub fn dimensions(&self) -> &[usize] {
        &self.hypothesis.dims
    }

    /// The final packed GF(2) root-output vector.
    pub fn final_vector(&self) -> u64 {
        self.hypothesis.final_
    }

    /// Immutable canonical algebra tables; coefficients lie in GF(2).
    pub fn tables(&self) -> &BTreeMap<ModelOperation, Vec<u64>> {
        &self.hypothesis.rows
    }

    /// Serialize the model data as JSON.
    pub fn to_json(&self) -> String {
        self.hypothesis.json()
    }
}

fn mask(dimension: usize) -> u64 {
    (1u64 << dimension) - 1
}

#[cfg(test)]
#[path = "model_test.rs"]
mod tests;
