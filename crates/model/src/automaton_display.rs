//! Graphviz state diagrams with standard pushdown transition labels.

use crate::{Result, StackAction, Vpa};
use kernel::Alphabet;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Debug, Display},
};

struct Dot<'a, S> {
    vpa: &'a Vpa,
    alphabet: &'a Alphabet<S>,
}

impl<S: Debug> Display for Dot<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "digraph VPA {{")?;
        writeln!(f, "  rankdir=LR;")?;
        writeln!(
            f,
            "  label=\"Метка: вход; снять/положить. Начальный стек: ⊥. Допуск по F.\";"
        )?;
        writeln!(f, "  labelloc=t;")?;
        writeln!(f, "  start [shape=point];")?;
        writeln!(f, "  start -> q{};", self.vpa.initial_state())?;

        let accepting: BTreeSet<_> = self.vpa.accepting_states().collect();

        for state in 0..self.vpa.state_count() {
            let shape = if accepting.contains(&state) {
                "doublecircle"
            } else {
                "circle"
            };

            writeln!(f, "  q{state} [shape={shape}];")?;
        }

        let mut edges = BTreeMap::<_, Vec<String>>::new();

        for transition in self.vpa.transitions() {
            let action = match transition.stack {
                StackAction::Internal => "ε/ε".into(),
                StackAction::Push(frame) => format!("ε/γ{frame}"),
                StackAction::Pop(frame) => format!("γ{frame}/ε"),
                StackAction::BottomReturn => "⊥/⊥".into(),
            };
            let symbol = &self.alphabet.symbols()[transition.symbol];

            edges
                .entry((transition.from, transition.to))
                .or_default()
                .push(format!("{symbol:?}; {action}"));
        }

        for ((from, to), labels) in edges {
            let label = labels.join("\n");

            write!(f, "  q{from} -> q{to} [label=\"")?;

            for character in label.chars() {
                match character {
                    '\\' => f.write_str("\\\\")?,
                    '\"' => f.write_str("\\\"")?,
                    '\n' => f.write_str("\\n")?,
                    character if character.is_control() => {
                        write!(f, "\\\\u{{{:x}}}", u32::from(character))?;
                    }
                    character => write!(f, "{character}")?,
                }
            }

            writeln!(f, "\"];")?;
        }

        writeln!(f, "}}")
    }
}

pub(crate) fn dot<S: Debug>(vpa: &Vpa, alphabet: &Alphabet<S>) -> Result<String> {
    let expected = vpa.alphabet_size();

    if expected != alphabet.len() {
        return Err(kernel::Error::AlphabetMismatch {
            expected,
            actual: alphabet.len(),
        }
        .into());
    }

    Ok(Dot { vpa, alphabet }.to_string())
}
