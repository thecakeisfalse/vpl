use crate::grammar::{
    Grammar, Production,
    Symbol::{Rule, Token},
};

pub(crate) const GRAMMAR: Grammar = Grammar {
    alphabet: &["(", ")", ".", "SPACE", "ATOM"],
    start: "expression",
    productions: &[
        Production {
            head: "expression",
            body: &[Token("ATOM")],
        },
        Production {
            head: "expression",
            body: &[Token("("), Rule("items"), Token(")")],
        },
        Production {
            head: "expression",
            body: &[
                Token("("),
                Rule("expression"),
                Token("SPACE"),
                Token("."),
                Token("SPACE"),
                Rule("expression"),
                Token(")"),
            ],
        },
        Production {
            head: "items",
            body: &[Rule("expression")],
        },
        Production {
            head: "items",
            body: &[Rule("items"), Token("SPACE"), Rule("expression")],
        },
    ],
};
