//! Length-checked assembly of words from borrowed fragments.

pub(crate) fn join(parts: &[&[usize]], limit: usize) -> Option<Vec<usize>> {
    let len = parts
        .iter()
        .try_fold(0usize, |len, part| len.checked_add(part.len()))?;

    if len > limit {
        return None;
    }

    let mut word = Vec::with_capacity(len);

    for part in parts {
        word.extend_from_slice(part);
    }

    Some(word)
}
