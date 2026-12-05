use crate::grammar::{
    Grammar, Production,
    Symbol::{Rule, Token},
};

pub(crate) const GRAMMAR: Grammar = Grammar {
    alphabet: &[
        "L", "SPACE", "=", "n", "if", "true", "false", "then", "else", ";", "while", "do", "skip",
        "==", "&", "~", "(", "+", ")",
    ],
    start: "statement",
    productions: &[
        Production {
            head: "statement",
            body: &[
                Token("L"),
                Token("SPACE"),
                Token("="),
                Token("SPACE"),
                Rule("number"),
            ],
        },
        Production {
            head: "statement",
            body: &[
                Token("if"),
                Token("SPACE"),
                Rule("boolean"),
                Token("SPACE"),
                Token("then"),
                Token("SPACE"),
                Rule("statement"),
                Token("SPACE"),
                Token("else"),
                Token("SPACE"),
                Rule("statement"),
            ],
        },
        Production {
            head: "statement",
            body: &[
                Rule("statement"),
                Token("SPACE"),
                Token(";"),
                Token("SPACE"),
                Rule("statement"),
            ],
        },
        Production {
            head: "statement",
            body: &[
                Token("while"),
                Token("SPACE"),
                Rule("boolean"),
                Token("SPACE"),
                Token("do"),
                Token("SPACE"),
                Rule("statement"),
            ],
        },
        Production {
            head: "statement",
            body: &[Token("skip")],
        },
        Production {
            head: "boolean",
            body: &[Token("true")],
        },
        Production {
            head: "boolean",
            body: &[Token("false")],
        },
        Production {
            head: "boolean",
            body: &[
                Rule("number"),
                Token("SPACE"),
                Token("=="),
                Token("SPACE"),
                Rule("number"),
            ],
        },
        Production {
            head: "boolean",
            body: &[
                Rule("boolean"),
                Token("SPACE"),
                Token("&"),
                Token("SPACE"),
                Rule("boolean"),
            ],
        },
        Production {
            head: "boolean",
            body: &[Token("~"), Rule("boolean")],
        },
        Production {
            head: "number",
            body: &[Token("L")],
        },
        Production {
            head: "number",
            body: &[Token("n")],
        },
        Production {
            head: "number",
            body: &[
                Token("("),
                Rule("number"),
                Token("+"),
                Rule("number"),
                Token(")"),
            ],
        },
    ],
};
