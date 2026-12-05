use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Symbol {
    Token(&'static str),
    Rule(&'static str),
}

pub(crate) struct Production {
    pub(crate) head: &'static str,
    pub(crate) body: &'static [Symbol],
}

pub(crate) struct Grammar {
    pub(crate) alphabet: &'static [&'static str],
    pub(crate) start: &'static str,
    pub(crate) productions: &'static [Production],
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Item {
    production: usize,
    next: usize,
    origin: usize,
}

#[derive(Default)]
struct Chart {
    items: Vec<Item>,
    seen: HashSet<Item>,
}

impl Chart {
    fn insert(&mut self, item: Item) {
        if self.seen.insert(item) {
            self.items.push(item);
        }
    }
}

impl Grammar {
    pub(crate) fn accepts(&self, word: &[usize]) -> bool {
        if word.iter().any(|&symbol| symbol >= self.alphabet.len()) {
            return false;
        }

        let mut chart: Vec<Chart> = (0..=word.len()).map(|_| Chart::default()).collect();

        for (production, rule) in self.productions.iter().enumerate() {
            if rule.head == self.start {
                chart[0].insert(Item {
                    production,
                    next: 0,
                    origin: 0,
                });
            }
        }

        for position in 0..=word.len() {
            if chart[position].items.is_empty() {
                return false;
            }

            let mut cursor = 0;

            while cursor < chart[position].items.len() {
                let item = chart[position].items[cursor];
                let rule = &self.productions[item.production];

                match rule.body.get(item.next) {
                    Some(Symbol::Token(token)) => {
                        if word
                            .get(position)
                            .is_some_and(|&symbol| self.alphabet[symbol] == *token)
                        {
                            chart[position + 1].insert(Item {
                                next: item.next + 1,
                                ..item
                            });
                        }
                    }
                    Some(Symbol::Rule(head)) => {
                        for (production, predicted) in self.productions.iter().enumerate() {
                            if predicted.head == *head {
                                chart[position].insert(Item {
                                    production,
                                    next: 0,
                                    origin: position,
                                });
                            }
                        }
                    }
                    None => {
                        let parents: Vec<_> = chart[item.origin]
                            .items
                            .iter()
                            .copied()
                            .filter(|parent| {
                                self.productions[parent.production].body.get(parent.next)
                                    == Some(&Symbol::Rule(rule.head))
                            })
                            .collect();

                        for parent in parents {
                            chart[position].insert(Item {
                                next: parent.next + 1,
                                ..parent
                            });
                        }
                    }
                }

                cursor += 1;
            }
        }

        chart[word.len()].items.iter().any(|item| {
            let rule = &self.productions[item.production];

            item.origin == 0 && rule.head == self.start && item.next == rule.body.len()
        })
    }

    pub(crate) fn validate(&self) {
        assert!(self.productions.iter().any(|rule| rule.head == self.start));

        for rule in self.productions {
            assert!(
                !rule.body.is_empty(),
                "the test recognizer requires non-nullable productions"
            );

            for symbol in rule.body {
                match symbol {
                    Symbol::Token(token) => {
                        assert!(self.alphabet.contains(token), "unknown terminal {token}")
                    }
                    Symbol::Rule(head) => assert!(
                        self.productions.iter().any(|rule| rule.head == *head),
                        "unknown nonterminal {head}"
                    ),
                }
            }
        }
    }
}
