use crate::engine::tree::{Arena, Id, Op, Result};
#[derive(Clone, Debug)]
enum Ref {
    Base(usize),
    Node(usize),
}
#[derive(Clone, Debug)]
struct Shape {
    op: Op,
    refs: Vec<Ref>,
}
pub struct Cursor {
    ops: Vec<Op>,
    xs: Vec<Vec<Id>>,
    digits: Vec<usize>,
    shapes: Vec<Shape>,
    assignments: Option<Vec<usize>>,
    base_sorts: Vec<usize>,
    done: bool,
}
fn available(sort: usize, prefix: &[Shape], has_base: bool) -> Vec<Ref> {
    let mut refs = vec![];
    if has_base {
        refs.push(Ref::Base(sort));
    }
    refs.extend(
        prefix
            .iter()
            .enumerate()
            .filter(|(_, n)| n.op.output_sort() == Some(sort))
            .map(|(i, _)| Ref::Node(i)),
    );
    refs
}
impl Cursor {
    pub fn new(ops: &[Op], level: usize, xs: &[Vec<Id>]) -> Result<Self> {
        if level == 0 || level > 63 {
            return Err("slp_level_limit".into());
        }
        let mut c = Self {
            ops: ops.to_vec(),
            xs: xs.to_vec(),
            digits: vec![0; level],
            shapes: vec![],
            assignments: None,
            base_sorts: vec![],
            done: false,
        };
        for _ in 0..level {
            c.shapes.push(
                c.choice(c.shapes.len(), 0)?
                    .ok_or("BUG:no_constant_choice")?,
            );
        }
        Ok(c)
    }
    fn width(&self, op: Op, i: usize) -> Result<usize> {
        op.input_sorts().iter().try_fold(1usize, |n, &s| {
            let count = usize::from(!self.xs[s].is_empty())
                + self.shapes[..i]
                    .iter()
                    .filter(|n| n.op.output_sort() == Some(s))
                    .count();
            n.checked_mul(count)
                .ok_or_else(|| "slp_size_overflow".into())
        })
    }
    fn count(&self, i: usize) -> Result<usize> {
        self.ops.iter().try_fold(0usize, |n, &op| {
            n.checked_add(self.width(op, i)?)
                .ok_or_else(|| "slp_size_overflow".into())
        })
    }
    fn choice(&self, i: usize, mut d: usize) -> Result<Option<Shape>> {
        for &op in &self.ops {
            let width = self.width(op, i)?;
            if d >= width {
                d -= width;
                continue;
            }
            let mut refs = vec![];
            for s in op.input_sorts() {
                let choices = available(s, &self.shapes[..i], !self.xs[s].is_empty());
                refs.push(choices[d % choices.len()].clone());
                d /= choices.len();
            }
            return Ok(Some(Shape { op, refs }));
        }
        Ok(None)
    }
    fn advance_shape(&mut self) -> Result<()> {
        for i in (0..self.digits.len()).rev() {
            self.digits[i] += 1;
            if self.digits[i] < self.count(i)? {
                self.shapes[i] = self.choice(i, self.digits[i])?.ok_or("BUG:cursor_digit")?;
                for j in i + 1..self.digits.len() {
                    self.digits[j] = 0;
                    self.shapes[j] = self.choice(j, 0)?.ok_or("BUG:cursor_suffix")?;
                }
                return Ok(());
            }
            self.digits[i] = 0;
        }
        self.done = true;
        Ok(())
    }
    pub fn step(&mut self, a: &mut Arena) -> Result<Option<Option<Id>>> {
        if self.done {
            return Ok(None);
        }
        if let Some(ds) = self.assignments.as_mut() {
            let mut nodes = vec![];
            let mut bi = 0;
            for shape in &self.shapes {
                let kids = shape
                    .refs
                    .iter()
                    .map(|r| match *r {
                        Ref::Node(j) => nodes[j],
                        Ref::Base(s) => {
                            let x = self.xs[s][ds[bi]];
                            bi += 1;
                            x
                        }
                    })
                    .collect::<Vec<_>>();
                nodes.push(a.add(shape.op, &kids)?);
            }
            let root = *nodes.last().unwrap();
            let mut more = false;
            for j in (0..ds.len()).rev() {
                ds[j] += 1;
                if ds[j] < self.xs[self.base_sorts[j]].len() {
                    more = true;
                    break;
                }
                ds[j] = 0;
            }
            if !more {
                self.assignments = None;
                self.advance_shape()?;
            }
            return Ok(Some(Some(root)));
        }
        let mut seen = vec![false; self.shapes.len()];
        let mut todo = vec![self.shapes.len() - 1];
        while let Some(i) = todo.pop() {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            for r in &self.shapes[i].refs {
                if let Ref::Node(j) = r {
                    todo.push(*j);
                }
            }
        }
        if seen.iter().all(|&v| v) {
            self.base_sorts = self
                .shapes
                .iter()
                .flat_map(|n| &n.refs)
                .filter_map(|r| if let Ref::Base(s) = r { Some(*s) } else { None })
                .collect();
            self.assignments = Some(vec![0; self.base_sorts.len()]);
        } else {
            self.advance_shape()?;
        }
        Ok(Some(None))
    }
}
