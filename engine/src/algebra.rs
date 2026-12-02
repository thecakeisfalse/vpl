use crate::run_error::{RunError, StopReason};
use crate::tree::{Arena, Id, Op, Result, signature};
use kernel::Role;
use kernel::{Kernel, SharedKernel};
use std::collections::BTreeMap;

pub fn inv(kernel: &dyn Kernel, rows: &[u64]) -> Result<Vec<u64>> {
    kernel.invert(rows).map_err(|error| match error {
        kernel::Error::DimensionLimit { .. } => {
            RunError::Stopped(StopReason::KernelLimit { source: error })
        }
        other => RunError::Kernel(other),
    })
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Hyp {
    #[serde(skip)]
    pub kernel: SharedKernel,
    pub n: usize,
    pub roles: Vec<Role>,
    pub dims: Vec<usize>,
    #[serde(serialize_with = "serialize_tables")]
    pub rows: BTreeMap<Op, Vec<u64>>,
    pub final_: u64,
}

impl Hyp {
    pub fn zero_with_kernel(a: usize, kernel: SharedKernel) -> Self {
        let roles = vec![Role::Internal; a];

        Self {
            kernel,
            n: 0,
            dims: vec![0; 2 * (a + 1)],
            rows: signature(&roles)
                .into_iter()
                .map(|op| (op, if op.arity() == 0 { vec![0] } else { vec![] }))
                .collect(),
            roles,
            final_: 0,
        }
    }

    pub fn apply(&self, op: Op, x: u64, y: u64) -> u64 {
        let table = &self.rows[&op];
        let inputs = op.input_sorts();

        match inputs.as_slice() {
            [] => table[0],
            [_] => self.kernel.combine(x, table),
            [s, t] => {
                let mut z = 0;
                let width = self.dims[*t];

                for i in 0..self.dims[*s] {
                    if x >> i & 1 != 0 {
                        z ^= self.kernel.combine(y, &table[i * width..(i + 1) * width]);
                    }
                }

                z
            }
            _ => unreachable!(),
        }
    }

    pub fn vector(&self, a: &Arena, t: Id) -> u64 {
        fn go(h: &Hyp, a: &Arena, t: Id, memo: &mut BTreeMap<Id, u64>) -> u64 {
            if let Some(&v) = memo.get(&t) {
                return v;
            }

            let node = &a.nodes[t];

            if node.coarse.is_none() {
                return 0;
            }

            let x = node.kids.first().map(|&k| go(h, a, k, memo)).unwrap_or(0);
            let y = node.kids.get(1).map(|&k| go(h, a, k, memo)).unwrap_or(0);
            let v = h.apply(node.op, x, y);

            memo.insert(t, v);
            v
        }

        go(self, a, t, &mut BTreeMap::new())
    }

    pub fn value(&self, a: &Arena, t: Id) -> bool {
        a.nodes[t].coarse == Some(1) && self.kernel.dot(self.vector(a, t), self.final_)
    }

    pub fn accepts(&self, w: &[usize]) -> bool {
        if self.dims[1] == 0 {
            return false;
        }

        let mut s = 0;
        let mut v = self.apply(Op::E(0), 0, 0);
        let mut g = (0..self.dims[1]).map(|i| 1 << i).collect::<Vec<u64>>();
        let mut stack = vec![];

        for &a in w {
            match self.roles[a] {
                Role::Internal => v = self.apply(Op::I(s, a), v, 0),
                Role::Call => {
                    let j = (0..self.dims[2 * (a + 1) + 1])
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
            self.final_,
        )
    }

    pub fn json(&self) -> String {
        // Tables serialize as sequences; every remaining field is a finite
        // integer/enum/vector. This String writer has no external I/O failure.
        serde_json::to_string(self).expect("model fields are serializable")
    }
}

fn serialize_tables<S: serde::Serializer>(
    tables: &BTreeMap<Op, Vec<u64>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(tables.iter())
}
