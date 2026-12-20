#let statement(kind, key, title, body, italic: false) = {
  let number = counter(key)
  number.step()

  block(above: 0.8em, below: 0.8em, breakable: true)[
    #set par(first-line-indent: (all: false))
    #context strong[
      #kind #number.display("1")#if title != none [ (#title)].
    ]
    #if italic { emph(body) } else { body }
    #parbreak()
  ]
}

#let definition(title: none, body) = statement(
  "Определение",
  "report-definition",
  title,
  body,
)

#let lemma(title: none, body) = statement(
  "Лемма",
  "report-lemma",
  title,
  body,
  italic: true,
)

#let theorem(title: none, body) = statement(
  "Теорема",
  "report-theorem",
  title,
  body,
)

#let corollary(title: none, body) = statement(
  "Следствие",
  "report-corollary",
  title,
  body,
  italic: true,
)

#let proof(body) = block(above: 0.4em, below: 0.8em, breakable: true)[
  #set par(first-line-indent: (all: false))
  #emph[Доказательство.] #body #h(1fr) $square$
  #parbreak()
]

#let remark(body) = block(above: 0.5em, below: 0.5em, breakable: true)[
  #set par(first-line-indent: (all: false))
  #strong[Замечание.] #body
  #parbreak()
]
