//! Bounded seedless acquisition over anonymous symbol IDs and paid labels.
//! Patterns are proposals only: every admitted anchor is verified by `ask`.

use crate::Error;
use std::collections::BTreeSet;

const UNARY_PATTERN_LIMIT: usize = 32;
const WRAPPER_LIMIT: usize = 32;
const ANCHOR_LIMIT: usize = 64;
const ANCHOR_WORD_LIMIT: usize = 128;
const STEPS_PER_QUERY: usize = 16;
const SYMBOL_WORK_WORD_CAP: usize = 96;

#[derive(Clone, Copy)]
enum Lane {
    ShortWords,
    Wrappers,
    SeparatorProbes,
    KnownSeparators,
    Compositions,
    Edits,
    UnaryPatterns,
    KnownWrappers,
}

impl Lane {
    const ALL: [Self; 8] = [
        Self::ShortWords,
        Self::Wrappers,
        Self::SeparatorProbes,
        Self::KnownSeparators,
        Self::Compositions,
        Self::Edits,
        Self::UnaryPatterns,
        Self::KnownWrappers,
    ];
}

/// Verified positive anchors and the calls used to find them.
#[derive(Debug)]
pub struct Coverage {
    /// Distinct calls to `ask`; the caller also owns physical/cache accounting.
    pub queries: usize,
    /// Newly verified positive words, excluding the already verified seed.
    pub positives: usize,
    /// Retained verified positives, starting with the supplied seed.
    pub anchors: Vec<Vec<usize>>,
}

#[derive(Clone)]
struct Unary {
    separator: usize,
    argument: Vec<usize>,
    base: Vec<usize>,
}

struct Candidate {
    word: Vec<usize>,
    separator: Option<usize>,
    wrapper: Option<(usize, usize)>,
}

fn join(parts: &[&[usize]], limit: usize) -> Option<Vec<usize>> {
    let size = parts
        .iter()
        .try_fold(0usize, |sum, part| sum.checked_add(part.len()))?;

    if size > limit {
        return None;
    }

    let mut word = Vec::with_capacity(size);

    for part in parts {
        word.extend_from_slice(part);
    }

    Some(word)
}

fn proposal(word: Option<Vec<usize>>) -> Option<Candidate> {
    word.map(|word| Candidate {
        word,
        separator: None,
        wrapper: None,
    })
}

fn digits(mut number: usize, alphabet: usize) -> [usize; 3] {
    let mut out = [0; 3];
    for item in &mut out {
        *item = number % alphabet;
        number /= alphabet;
    }
    out
}

fn recognize(word: &[usize], separators: &BTreeSet<usize>, unary: &mut Vec<Unary>) {
    if unary.len() >= UNARY_PATTERN_LIMIT {
        return;
    }

    for &separator in separators {
        let pieces: Vec<_> = word.split(|&a| a == separator).collect();

        if pieces.len() == 4
            && pieces[0].len() == 1
            && pieces[2].len() == 1
            && !pieces[1].is_empty()
            && !pieces[3].is_empty()
        {
            let shape = Unary {
                separator,
                argument: pieces[1].to_vec(),
                base: pieces[3].to_vec(),
            };

            if !unary.iter().any(|u| {
                u.separator == shape.separator
                    && u.argument == shape.argument
                    && u.base == shape.base
            }) {
                unary.push(shape);

                if unary.len() == UNARY_PATTERN_LIMIT {
                    break;
                }
            }
        }
    }
}

struct Patterns<'a> {
    separators: &'a BTreeSet<usize>,
    wrappers: &'a [(usize, usize)],
    unary: &'a [Unary],
}

fn candidate(
    lane: Lane,
    serial: usize,
    alphabet: usize,
    anchors: &[Vec<usize>],
    patterns: Patterns<'_>,
    limit: usize,
) -> Option<Candidate> {
    let Patterns {
        separators,
        wrappers,
        unary,
    } = patterns;
    let nonempty: Vec<_> = anchors.iter().filter(|w| !w.is_empty()).collect();
    let base = nonempty.first().copied().unwrap_or(&anchors[0]);

    let choose = |n: usize| {
        nonempty
            .get(n % nonempty.len().max(1))
            .copied()
            .unwrap_or(base)
    };

    let [a, b, c] = digits(serial, alphabet);
    let squared = alphabet.saturating_mul(alphabet);
    let cubed = squared.saturating_mul(alphabet).max(1);

    match lane {
        Lane::ShortWords => {
            if serial < alphabet {
                proposal(join(&[&[serial]], limit))
            } else if serial - alphabet < squared {
                let [x, y, _] = digits(serial - alphabet, alphabet);
                proposal(join(&[&[x, y]], limit))
            } else {
                None
            }
        }
        Lane::Wrappers => {
            let mode = serial % 3;
            let [a, b, c] = digits(serial / 3, alphabet);
            let base = choose(serial / (3 * cubed));

            let word = match mode {
                0 => join(&[&[a], base, &[b]], limit),
                1 => join(&[&[a, b], base, &[c]], limit),
                _ => join(&[&[a], base, &[b], base, &[c]], limit),
            };

            let mut out = proposal(word)?;

            if mode == 0 {
                out.wrapper = Some((a, b));
            }

            Some(out)
        }
        Lane::SeparatorProbes => {
            // Every separator/op pair receives an equal turn. A successful
            // word licenses more proposals, never a hard separator inference.
            let mode = serial % 3;
            let [s, x, _] = digits(serial / 3, alphabet);
            let other = choose(serial / (3 * squared.max(1)));

            let word = match mode {
                0 => join(&[base, &[s, x, s], base], limit),
                1 => join(&[base, &[s], other], limit),
                _ => join(&[base, &[s, x, s], other], limit),
            };

            let mut out = proposal(word)?;

            out.separator = Some(s);
            Some(out)
        }
        Lane::KnownSeparators => {
            if separators.is_empty() {
                return None;
            }

            let count = separators.len();
            let s = *separators.iter().nth(serial % count)?;
            let mode = (serial / count) % 2;
            let [x, y, z] = digits(serial / (2 * count), alphabet);
            let base = choose(serial / (2 * count * cubed));

            proposal(if mode == 0 {
                join(&[&[x, s, y, s, z]], limit)
            } else {
                join(&[&[x, s, y, s, z, s], base], limit)
            })
        }
        Lane::Compositions => {
            let base = choose(serial / 8);
            let other = choose(serial / (8 * nonempty.len().max(1)) + 1);

            proposal(match serial % 8 {
                0 => join(&[base, base], limit),
                1 => join(&[base, other], limit),
                2 => join(&[base, base, base], limit),
                3 => join(&[&[a], base, &[b], other, &[c]], limit),
                mode => {
                    let s = separators
                        .iter()
                        .nth((serial / 8) % separators.len().max(1))
                        .copied()
                        .unwrap_or(a);

                    if mode % 2 == 0 {
                        join(&[base, &[s], other], limit)
                    } else {
                        join(&[base, &[s], other, &[s], base], limit)
                    }
                }
            })
        }
        Lane::Edits => {
            // Replace or insert any anonymous atom at any position of a paid
            // positive. This covers unobserved operators/opcodes and unary
            // constructors before a recognized argument without role labels.
            let mode = serial % 3;
            let a = (serial / 3) % alphabet;
            let positions_total = anchors.iter().map(|w| w.len() + 1).sum::<usize>();
            let mut index = (serial / (3 * alphabet)) % positions_total;

            for word in anchors {
                let positions = word.len() + 1;

                if index < positions {
                    let position = index;

                    return proposal(match mode {
                        0 if position < word.len() => {
                            join(&[&word[..position], &[a], &word[position + 1..]], limit)
                        }
                        1 => join(&[&word[..position], &[a], &word[position..]], limit),
                        _ => {
                            let s = separators.iter().next().copied().unwrap_or(b);
                            join(&[&word[..position], &[a, s], &word[position..]], limit)
                        }
                    });
                }

                index -= positions;
            }

            None
        }
        Lane::UnaryPatterns => {
            if unary.is_empty() {
                return None;
            }

            let shape = &unary[serial / cubed % unary.len()];
            let s = shape.separator;

            proposal(join(
                &[
                    &[a, s],
                    &shape.argument,
                    &[s, b, s],
                    &shape.base,
                    &[s, c, s],
                    &shape.base,
                ],
                limit,
            ))
        }
        Lane::KnownWrappers => {
            if wrappers.is_empty() {
                return None;
            }

            let (left, right) = wrappers[serial % wrappers.len()];
            let base = choose(serial / wrappers.len());

            proposal(match (serial / wrappers.len()) % 3 {
                0 => join(&[&[left, left], base, &[right, right]], limit),
                1 => join(&[&[left], base, base, &[right]], limit),
                _ => join(&[&[left], base, &[right, left], base, &[right]], limit),
            })
        }
    }
}

/// Search for additional positive anchors through bounded anonymous-word proposals.
/// The seed must already be verified positive by the caller.
///
/// # Errors
/// Returns invalid seed-shape or callback failures, preserving the original cause.
pub fn acquire(
    alphabet: usize,
    seed: &[usize],
    budget: usize,
    word_limit: usize,
    mut ask: impl FnMut(&[usize]) -> Result<bool, Error>,
) -> Result<Coverage, Error> {
    if seed.len() > word_limit || seed.iter().any(|&a| a >= alphabet) {
        return Err(Error::seed_shape());
    }

    let mut result = Coverage {
        queries: 0,
        positives: 0,
        anchors: vec![seed.to_vec()],
    };

    if alphabet == 0 || budget == 0 {
        return Ok(result);
    }

    // Explicit controller-independent work and retained-memory bounds. Caller
    // additionally checks global wall, polls, symbols and paid membership caps.
    let max_steps = budget.saturating_mul(STEPS_PER_QUERY);
    let symbol_cap = max_steps.saturating_mul(word_limit.min(SYMBOL_WORK_WORD_CAP));
    let mut symbols = 0usize;
    let mut seen = BTreeSet::from([seed.to_vec()]);
    let mut separators = BTreeSet::new();
    let mut wrappers = vec![];
    let mut unary = vec![];
    let mut cursors = [0usize; Lane::ALL.len()];

    for step in 0..max_steps {
        if result.queries == budget {
            break;
        }

        let index = step % Lane::ALL.len();
        let lane = Lane::ALL[index];
        let serial = cursors[index];

        cursors[index] += 1;

        let Some(probe) = candidate(
            lane,
            serial,
            alphabet,
            &result.anchors,
            Patterns {
                separators: &separators,
                wrappers: &wrappers,
                unary: &unary,
            },
            word_limit,
        ) else {
            continue;
        };

        if probe.word.len() > symbol_cap.saturating_sub(symbols) {
            continue;
        }

        symbols += probe.word.len(); // Includes rejected duplicates: generation costs are bounded.

        if !seen.insert(probe.word.clone()) {
            continue;
        }

        result.queries += 1;

        if !ask(&probe.word)? {
            continue;
        }

        result.positives += 1;

        if let Some(s) = probe.separator {
            separators.insert(s);
        }

        if let Some(pair) = probe.wrapper
            && wrappers.len() < WRAPPER_LIMIT
            && !wrappers.contains(&pair)
        {
            wrappers.push(pair);
        }

        recognize(&probe.word, &separators, &mut unary);

        if result.anchors.len() < ANCHOR_LIMIT
            && probe.word.len() <= word_limit.min(ANCHOR_WORD_LIMIT)
        {
            result.anchors.push(probe.word);

            // A separator may be discovered after an existing unary word.
            for word in &result.anchors {
                recognize(word, &separators, &mut unary);
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
#[path = "anchor_search_test.rs"]
mod tests;
