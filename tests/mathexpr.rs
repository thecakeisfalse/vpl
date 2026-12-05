use crate::grammar::{
    Grammar, Production,
    Symbol::{Rule, Token},
};

pub(crate) const GRAMMAR: Grammar = Grammar {
    alphabet: &[
        "(", ")", ",", "SPACE", "+", "-", "*", "/", "VAR", "INTEGER", "FLOAT", "pi", "phi", "e",
        "abs", "acos", "asin", "atan2", "atan", "ceil", "cosh", "cos", "degrees", "exp", "fabs",
        "floor", "fmod", "frexp", "hypot", "ldexp", "log10", "log", "modf", "pow", "radians",
        "sinh", "sin", "sqrt", "tanh", "tan",
    ],
    start: "expression",
    productions: &[
        Production {
            head: "expression",
            body: &[Rule("atom")],
        },
        Production {
            head: "expression",
            body: &[
                Rule("expression"),
                Token("SPACE"),
                Rule("operator"),
                Token("SPACE"),
                Rule("expression"),
            ],
        },
        Production {
            head: "atom",
            body: &[Token("VAR")],
        },
        Production {
            head: "atom",
            body: &[Token("INTEGER")],
        },
        Production {
            head: "atom",
            body: &[Token("FLOAT")],
        },
        Production {
            head: "atom",
            body: &[Token("pi")],
        },
        Production {
            head: "atom",
            body: &[Token("phi")],
        },
        Production {
            head: "atom",
            body: &[Token("e")],
        },
        Production {
            head: "atom",
            body: &[Token("("), Rule("expression"), Token(")")],
        },
        Production {
            head: "atom",
            body: &[Rule("function"), Token("("), Rule("arguments"), Token(")")],
        },
        Production {
            head: "arguments",
            body: &[Rule("expression")],
        },
        Production {
            head: "arguments",
            body: &[
                Rule("expression"),
                Token(","),
                Token("SPACE"),
                Rule("arguments"),
            ],
        },
        Production {
            head: "operator",
            body: &[Token("+")],
        },
        Production {
            head: "operator",
            body: &[Token("-")],
        },
        Production {
            head: "operator",
            body: &[Token("*")],
        },
        Production {
            head: "operator",
            body: &[Token("/")],
        },
        Production {
            head: "function",
            body: &[Token("abs")],
        },
        Production {
            head: "function",
            body: &[Token("acos")],
        },
        Production {
            head: "function",
            body: &[Token("asin")],
        },
        Production {
            head: "function",
            body: &[Token("atan2")],
        },
        Production {
            head: "function",
            body: &[Token("atan")],
        },
        Production {
            head: "function",
            body: &[Token("ceil")],
        },
        Production {
            head: "function",
            body: &[Token("cosh")],
        },
        Production {
            head: "function",
            body: &[Token("cos")],
        },
        Production {
            head: "function",
            body: &[Token("degrees")],
        },
        Production {
            head: "function",
            body: &[Token("exp")],
        },
        Production {
            head: "function",
            body: &[Token("fabs")],
        },
        Production {
            head: "function",
            body: &[Token("floor")],
        },
        Production {
            head: "function",
            body: &[Token("fmod")],
        },
        Production {
            head: "function",
            body: &[Token("frexp")],
        },
        Production {
            head: "function",
            body: &[Token("hypot")],
        },
        Production {
            head: "function",
            body: &[Token("ldexp")],
        },
        Production {
            head: "function",
            body: &[Token("log10")],
        },
        Production {
            head: "function",
            body: &[Token("log")],
        },
        Production {
            head: "function",
            body: &[Token("modf")],
        },
        Production {
            head: "function",
            body: &[Token("pow")],
        },
        Production {
            head: "function",
            body: &[Token("radians")],
        },
        Production {
            head: "function",
            body: &[Token("sinh")],
        },
        Production {
            head: "function",
            body: &[Token("sin")],
        },
        Production {
            head: "function",
            body: &[Token("sqrt")],
        },
        Production {
            head: "function",
            body: &[Token("tanh")],
        },
        Production {
            head: "function",
            body: &[Token("tan")],
        },
    ],
};
