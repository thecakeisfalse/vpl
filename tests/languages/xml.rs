use crate::grammar::{
    Grammar, Production,
    Symbol::{Rule, Token},
};

pub(crate) const GRAMMAR: Grammar = Grammar {
    alphabet: &[
        "START_a", "START_b", "START_c", "START_d", "START_e", "END_a", "END_b", "END_c", "END_d",
        "END_e", ">", "/>", "TEXT", "SPACE", "=", "QUOTE",
    ],
    start: "xml",
    productions: &[
        Production {
            head: "xml",
            body: &[Token("START_a"), Token("/>")],
        },
        Production {
            head: "xml",
            body: &[Token("START_a"), Token(">"), Rule("body"), Token("END_a")],
        },
        Production {
            head: "xml",
            body: &[
                Token("START_a"),
                Rule("attributes"),
                Token(">"),
                Rule("body"),
                Token("END_a"),
            ],
        },
        Production {
            head: "xml",
            body: &[Token("START_b"), Token("/>")],
        },
        Production {
            head: "xml",
            body: &[Token("START_b"), Token(">"), Rule("body"), Token("END_b")],
        },
        Production {
            head: "xml",
            body: &[
                Token("START_b"),
                Rule("attributes"),
                Token(">"),
                Rule("body"),
                Token("END_b"),
            ],
        },
        Production {
            head: "xml",
            body: &[Token("START_c"), Token("/>")],
        },
        Production {
            head: "xml",
            body: &[Token("START_c"), Token(">"), Rule("body"), Token("END_c")],
        },
        Production {
            head: "xml",
            body: &[
                Token("START_c"),
                Rule("attributes"),
                Token(">"),
                Rule("body"),
                Token("END_c"),
            ],
        },
        Production {
            head: "xml",
            body: &[Token("START_d"), Token("/>")],
        },
        Production {
            head: "xml",
            body: &[Token("START_d"), Token(">"), Rule("body"), Token("END_d")],
        },
        Production {
            head: "xml",
            body: &[
                Token("START_d"),
                Rule("attributes"),
                Token(">"),
                Rule("body"),
                Token("END_d"),
            ],
        },
        Production {
            head: "xml",
            body: &[Token("START_e"), Token("/>")],
        },
        Production {
            head: "xml",
            body: &[Token("START_e"), Token(">"), Rule("body"), Token("END_e")],
        },
        Production {
            head: "xml",
            body: &[
                Token("START_e"),
                Rule("attributes"),
                Token(">"),
                Rule("body"),
                Token("END_e"),
            ],
        },
        Production {
            head: "body",
            body: &[Rule("xml")],
        },
        Production {
            head: "body",
            body: &[Token("TEXT")],
        },
        Production {
            head: "attributes",
            body: &[Token("SPACE"), Rule("attribute")],
        },
        Production {
            head: "attributes",
            body: &[Token("SPACE"), Rule("attribute"), Rule("attributes")],
        },
        Production {
            head: "attribute",
            body: &[
                Token("TEXT"),
                Token("="),
                Token("QUOTE"),
                Token("TEXT"),
                Token("QUOTE"),
            ],
        },
    ],
};
