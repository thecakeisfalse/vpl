//! Exact positive-word kernel. Checked arithmetic failure is never UNSAT.
use crate::engine::tree::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q {
    n: i128,
    d: i128,
}
impl Q {
    const ZERO: Self = Self { n: 0, d: 1 };
    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }
    fn new(mut n: i128, mut d: i128) -> Result<Self> {
        if d == 0 {
            return Err("BUG:zero_rational_denominator".into());
        }
        if d < 0 {
            n = n.checked_neg().ok_or("kernel_arithmetic_limit")?;
            d = d.checked_neg().ok_or("kernel_arithmetic_limit")?;
        }
        let g = Self::gcd(n.unsigned_abs(), d as u128) as i128;
        Ok(Self { n: n / g, d: d / g })
    }
    fn integer(n: i128) -> Self {
        Self { n, d: 1 }
    }
    fn neg(self) -> Result<Self> {
        Ok(Self {
            n: self.n.checked_neg().ok_or("kernel_arithmetic_limit")?,
            d: self.d,
        })
    }
    fn add(self, y: Self) -> Result<Self> {
        let g = Self::gcd(self.d as u128, y.d as u128) as i128;
        let l = self
            .n
            .checked_mul(y.d / g)
            .ok_or("kernel_arithmetic_limit")?;
        let r =
            y.n.checked_mul(self.d / g)
                .ok_or("kernel_arithmetic_limit")?;
        Self::new(
            l.checked_add(r).ok_or("kernel_arithmetic_limit")?,
            self.d
                .checked_mul(y.d / g)
                .ok_or("kernel_arithmetic_limit")?,
        )
    }
    fn sub(self, y: Self) -> Result<Self> {
        self.add(y.neg()?)
    }
    fn mul(self, y: Self) -> Result<Self> {
        let g = Self::gcd(self.n.unsigned_abs(), y.d as u128) as i128;
        let h = Self::gcd(y.n.unsigned_abs(), self.d as u128) as i128;
        Self::new(
            (self.n / g)
                .checked_mul(y.n / h)
                .ok_or("kernel_arithmetic_limit")?,
            (self.d / h)
                .checked_mul(y.d / g)
                .ok_or("kernel_arithmetic_limit")?,
        )
    }
    fn div(self, y: Self) -> Result<Self> {
        self.mul(Self::new(y.d, y.n)?)
    }
}

pub fn balanced(word: &[usize], theta: &[u8]) -> bool {
    let mut depth = 0usize;
    for &a in word {
        match theta[a] {
            0 => (),
            1 => depth += 1,
            2 => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            _ => return false,
        }
    }
    depth == 0
}

#[derive(Clone, Debug)]
pub struct Kernel {
    a: usize,
    rows: Vec<(usize, Vec<Q>)>,
}
impl Kernel {
    pub fn new(a: usize) -> Result<Self> {
        if a > 64 {
            return Err("kernel_alphabet_limit".into());
        }
        Ok(Self { a, rows: vec![] })
    }
    pub fn rank(&self) -> usize {
        self.rows.len()
    }
    fn free(&self) -> Vec<usize> {
        (0..self.a)
            .filter(|i| !self.rows.iter().any(|(p, _)| p == i))
            .collect()
    }
    pub fn add(&mut self, w: &[usize]) -> Result<bool> {
        let mut v = vec![Q::ZERO; self.a];
        for &a in w {
            v[a] = v[a].add(Q::integer(1))?;
        }
        for (p, row) in &self.rows {
            let q = v[*p];
            if q.n != 0 {
                for j in 0..self.a {
                    v[j] = v[j].sub(q.mul(row[j])?)?;
                }
            }
        }
        let Some(p) = v.iter().position(|q| q.n != 0) else {
            return Ok(false);
        };
        let q = v[p];
        for x in &mut v {
            *x = x.div(q)?;
        }
        // Commit the new RREF only after all checked operations succeed.
        let mut next = self.rows.clone();
        for (_, row) in &mut next {
            let q = row[p];
            if q.n != 0 {
                for j in 0..self.a {
                    row[j] = row[j].sub(q.mul(v[j])?)?;
                }
            }
        }
        next.push((p, v));
        next.sort_by_key(|(p, _)| *p);
        self.rows = next;
        Ok(true)
    }
}

pub struct Cursor {
    rank: usize,
    digits: Vec<u8>,
    done: bool,
}
impl Cursor {
    pub fn new(k: &Kernel) -> Self {
        Self {
            rank: k.rank(),
            digits: vec![0; k.free().len()],
            done: false,
        }
    }
    /// None = completed; Some(None) = one non-ternary vector rejected.
    /// Prefix/visited/certificate validation is the caller's responsibility.
    pub fn step(&mut self, k: &Kernel) -> Result<Option<Option<Vec<u8>>>> {
        if self.rank != k.rank() {
            *self = Self::new(k);
        }
        if self.done {
            return Ok(None);
        }
        let free = k.free();
        let mut h = vec![Q::ZERO; k.a];
        for (&i, &d) in free.iter().zip(&self.digits) {
            h[i] = Q::integer([0, 1, -1][d as usize]);
        }
        self.done = true;
        for d in self.digits.iter_mut().rev() {
            if *d < 2 {
                *d += 1;
                self.done = false;
                break;
            }
            *d = 0;
        }
        for (p, row) in &k.rows {
            let mut q = Q::ZERO;
            for &j in &free {
                q = q.add(row[j].mul(h[j])?)?;
            }
            h[*p] = q.neg()?;
        }
        let mut theta = vec![];
        for q in h {
            if q.d != 1 || !(-1..=1).contains(&q.n) {
                return Ok(Some(None));
            }
            theta.push(match q.n {
                0 => 0,
                1 => 1,
                -1 => 2,
                _ => unreachable!(),
            });
        }
        Ok(Some(Some(theta)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    fn candidates(k: &Kernel, ws: &[Vec<usize>]) -> (usize, BTreeSet<Vec<u8>>) {
        let mut c = Cursor::new(k);
        let mut out = BTreeSet::new();
        let mut n = 0;
        while let Some(t) = c.step(k).unwrap() {
            n += 1;
            if let Some(t) = t
                && ws.iter().all(|w| balanced(w, &t))
            {
                out.insert(t);
            }
        }
        (n, out)
    }
    #[test]
    fn exact_free_coordinates_match_independent_ternary_enumeration() {
        let mut rng = 70913u64;
        for a in 0usize..=5 {
            for _ in 0..16 {
                let mut ws = vec![vec![]];
                if a > 0 {
                    for _ in 0..7 {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let len = (rng % 9) as usize;
                        let mut w = vec![];
                        for _ in 0..len {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            w.push((rng % a as u64) as usize);
                        }
                        ws.push(w);
                    }
                }
                let mut k = Kernel::new(a).unwrap();
                for w in &ws {
                    k.add(w).unwrap();
                }
                let (n, got) = candidates(&k, &ws);
                assert_eq!(n, 3usize.pow((a - k.rank()) as u32));
                let expected = (0..3usize.pow(a as u32))
                    .filter_map(|mut code| {
                        let t = (0..a)
                            .map(|_| {
                                let r = (code % 3) as u8;
                                code /= 3;
                                r
                            })
                            .collect::<Vec<_>>();
                        if ws.iter().all(|w| balanced(w, &t)) {
                            Some(t)
                        } else {
                            None
                        }
                    })
                    .collect::<BTreeSet<_>>();
                assert_eq!(got, expected);
            }
        }
    }
    #[test]
    fn dependent_prefix_constraints_matter_and_rank_changes_reset() {
        let mut k = Kernel::new(2).unwrap();
        k.add(&[0, 1]).unwrap();
        assert_eq!(candidates(&k, &[vec![0, 1]]).1.len(), 2);
        assert!(!k.add(&[1, 0]).unwrap());
        assert_eq!(candidates(&k, &[vec![0, 1], vec![1, 0]]).1.len(), 1);
        let mut c = Cursor::new(&k);
        while c.step(&k).unwrap().is_some() {}
        assert!(k.add(&[0]).unwrap());
        assert_eq!(c.step(&k).unwrap(), Some(Some(vec![0, 0])));
        assert_eq!(c.step(&k).unwrap(), None);
    }
    #[test]
    fn overflow_is_error_and_arithmetic_is_exact() {
        assert_eq!(
            Q::integer(i128::MAX).mul(Q::integer(2)).unwrap_err(),
            "kernel_arithmetic_limit"
        );
        assert_eq!(
            Q::new(3, 7).unwrap().add(Q::new(2, 7).unwrap()).unwrap(),
            Q::new(5, 7).unwrap()
        );
        assert_eq!(
            Q::new(-2, 3).unwrap().mul(Q::new(-9, 4).unwrap()).unwrap(),
            Q::new(3, 2).unwrap()
        );
        assert!(Kernel::new(64).is_ok());
        assert!(Kernel::new(65).is_err());
    }
}
