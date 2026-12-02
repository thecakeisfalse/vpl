use crate::engine::tree::{Arena, Id, Op, Result, signature};
use std::collections::BTreeMap;
pub fn dot(x: u64, y: u64) -> bool {
    (x & y).count_ones() % 2 == 1
}
pub fn lin(x: u64, vectors: &[u64]) -> u64 {
    vectors
        .iter()
        .enumerate()
        .fold(0, |v, (i, &r)| v ^ if x >> i & 1 != 0 { r } else { 0 })
}
pub fn inv(rows: &[u64]) -> Result<Vec<u64>> {
    let n = rows.len();
    if n > 63 {
        return Err("rank_limit".into());
    }
    let mut a = rows.to_vec();
    let mut b = (0..n).map(|i| 1 << i).collect::<Vec<u64>>();
    for c in 0..n {
        let p = (c..n)
            .find(|&i| a[i] >> c & 1 != 0)
            .ok_or("singular_basis")?;
        a.swap(c, p);
        b.swap(c, p);
        for i in 0..n {
            if i != c && a[i] >> c & 1 != 0 {
                a[i] ^= a[c];
                b[i] ^= b[c];
            }
        }
    }
    Ok(b)
}
#[derive(Clone, Debug)]
pub struct Hyp {
    pub n: usize,
    pub roles: Vec<u8>,
    pub dims: Vec<usize>,
    pub rows: BTreeMap<Op, Vec<u64>>,
    pub final_: u64,
}
impl Hyp {
    pub fn zero(a: usize) -> Self {
        let roles = vec![0; a];
        Self {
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
            [_] => lin(x, table),
            [s, t] => {
                let mut z = 0;
                let width = self.dims[*t];
                for i in 0..self.dims[*s] {
                    if x >> i & 1 != 0 {
                        z ^= lin(y, &table[i * width..(i + 1) * width]);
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
        a.nodes[t].coarse == Some(1) && dot(self.vector(a, t), self.final_)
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
                0 => v = self.apply(Op::I(s, a), v, 0),
                1 => {
                    let j = (0..self.dims[2 * (a + 1) + 1])
                        .map(|i| self.apply(Op::K(s, a), v, 1 << i))
                        .collect::<Vec<_>>();
                    stack.push((s, v, g.clone(), a));
                    g = j.iter().map(|&x| lin(x, &g)).collect();
                    s = a + 1;
                    v = self.apply(Op::E(s), 0, 0);
                }
                2 => {
                    if let Some((s0, v0, g0, c)) = stack.pop() {
                        v = self.apply(Op::P(s0, c, a), v0, v);
                        s = s0;
                        g = g0;
                    } else {
                        debug_assert_eq!(s, 0);
                        v = self.apply(Op::D(a), v, 0);
                    }
                }
                _ => unreachable!(),
            }
        }
        dot(lin(self.apply(Op::U(s), v, 0), &g), self.final_)
    }
    pub fn json(&self) -> String {
        let tables = self
            .rows
            .iter()
            .map(|(&op, v)| {
                let (k, s, a, b) = op.code();
                format!("[{k},{s},{a},{b},{v:?}]")
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"codec":"canonical-prefix-typed-v1","rank":{},"dimensions":{:?},"roles":{:?},"final":{},"tables":[{}]}}"#,
            self.n, self.dims, self.roles, self.final_, tables
        )
    }
}
