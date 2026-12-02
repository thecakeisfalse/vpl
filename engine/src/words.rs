//! Length-checked assembly of words from an enclosing context and a filler.

pub(crate) fn join(
    left: &[usize],
    middle: &[usize],
    right: &[usize],
    limit: usize,
) -> Option<Vec<usize>> {
    let len = left
        .len()
        .checked_add(middle.len())?
        .checked_add(right.len())?;

    if len > limit {
        return None;
    }

    let mut word = Vec::with_capacity(len);

    word.extend_from_slice(left);
    word.extend_from_slice(middle);
    word.extend_from_slice(right);
    Some(word)
}
