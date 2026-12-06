use crate::grammar::{
    Grammar, Production,
    Symbol::{Rule, Token},
};

pub(crate) const GRAMMAR: Grammar = Grammar {
    alphabet: &[
        "{", "}", "[", "]", ":", ",", "STRING", "NUMBER", "true", "false", "null",
    ],
    start: "value",
    productions: &[
        Production {
            head: "value",
            body: &[Rule("object")],
        },
        Production {
            head: "value",
            body: &[Rule("array")],
        },
        Production {
            head: "value",
            body: &[Token("STRING")],
        },
        Production {
            head: "value",
            body: &[Token("NUMBER")],
        },
        Production {
            head: "value",
            body: &[Token("true")],
        },
        Production {
            head: "value",
            body: &[Token("false")],
        },
        Production {
            head: "value",
            body: &[Token("null")],
        },
        Production {
            head: "array",
            body: &[Token("["), Token("]")],
        },
        Production {
            head: "array",
            body: &[Token("["), Rule("elements"), Token("]")],
        },
        Production {
            head: "elements",
            body: &[Rule("value")],
        },
        Production {
            head: "elements",
            body: &[Rule("elements"), Token(","), Rule("value")],
        },
        Production {
            head: "object",
            body: &[Token("{"), Token("}")],
        },
        Production {
            head: "object",
            body: &[Token("{"), Rule("members"), Token("}")],
        },
        Production {
            head: "members",
            body: &[Rule("member")],
        },
        Production {
            head: "members",
            body: &[Rule("members"), Token(","), Rule("member")],
        },
        Production {
            head: "member",
            body: &[Token("STRING"), Token(":"), Rule("value")],
        },
    ],
};
