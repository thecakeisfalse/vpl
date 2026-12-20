#let H(title, outlined: true) = heading(
  numbering: none,
  outlined: outlined,
  title,
)

#let ni(body) = par(first-line-indent: 0em, body)

#let ruled-title(topic) = {
  let lines = 5
  let spacing = 26pt
  let size = 14pt
  align(center)[
    #box(width: 95%, height: (lines + 1) * spacing, clip: true)[
      #for i in range(lines) {
        place(dy: spacing * (i + 1))[
          #line(length: 100%, stroke: 1.2pt)
        ]
      }
      #place(dy: 3pt)[
        #set text(size: size)
        #set par(leading: spacing - size * 1.2)
        #align(center)[#block(width: 100%)[
          #title([_"#topic"_])
        ]]
      ]
    ]
  ]
}

#let signature-fields(label, group: false) = {
  table(
    columns: (-0.5cm, auto),
    stroke: none,
    align: bottom,
    [], label,
  )

  v(-23pt)
  table(
    columns: (1.3cm, 2cm, 1fr, 4cm, 4cm),
    stroke: none,
    align: bottom,
    [],
    if group { [#line(length: 100%, stroke: 0.5pt)] } else { [] },
    [],
    [#line(length: 100%, stroke: 0.5pt)],
    [#line(length: 100%, stroke: 0.5pt)],
  )

  v(-15pt)
  grid(
    columns: (1.7cm, 3.5cm, 1fr, 4cm, 3cm),
    gutter: 0pt,
    align: bottom,
    [],
    if group { [#text(size: 8pt)[(Группа)]] } else { [] },
    [],
    [#text(size: 8pt)[(Подпись, дата)]],
    [#text(size: 8pt)[(И.О. Фамилия)]],
  )
}

#let title-page(topic) = {
  grid(
    columns: (17%, 83%),
    align: (left, center + horizon),
    [
      #image("assets/Emblem.svg", height: 36mm)
    ],
    [
      #set text(weight: "bold")
      #set par(leading: 0.5em)
      Министерство науки и высшего образования Российской Федерации \
      Федеральное государственное автономное образовательное \
      учреждение высшего образования \
      "Московский государственный технический университет \
      имени Н.~Э.~Баумана \
      (национальный исследовательский университет)" \
      (МГТУ им. Н.~Э.~Баумана)
    ],
  )

  v(-3.2mm)
  line(length: 100%, stroke: 0.9mm)
  v(-3.2mm)

  line(length: 100%, stroke: 0.2mm)
  v(1.8mm)

  table(
    columns: (auto, auto),
    stroke: none,
    gutter: -10pt,
    column-gutter: -10pt,
    [ФАКУЛЬТЕТ],
    [#h(25%) "Информатика и системы управления"]
      + [#v(-11pt) #line(length: 100%, stroke: 0.4pt)],
  )
  v(-10pt)
  table(
    columns: (auto, auto),
    stroke: none,
    column-gutter: -10pt,
    [КАФЕДРА],
    [#h(10%) "Теоретическая информатика и компьютерные технологии"]
      + [#v(-11pt) #line(length: 100%, stroke: 0.4pt)],
  )

  v(3em)

  align(center)[
    #title([РАСЧЕТНО-ПОЯСНИТЕЛЬНАЯ ЗАПИСКА\ _К КУРСОВОЙ РАБОТЕ_\ _НА ТЕМУ:_])
  ]

  v(-10pt)
  ruled-title(topic)

  v(1fr)

  signature-fields([Студент], group: true)
  v(1em)
  signature-fields([Руководитель])

  v(1fr)

  align(center)[
    #text(style: "italic")[#datetime.today().year() г.]
  ]
}

#let find-raw(body) = {
  if body == none { return none }
  if body.func() == raw { return body }
  if body.has("children") {
    for child in body.children {
      let found = find-raw(child)
      if found != none { return found }
    }
  }
  if body.has("child") { return find-raw(body.child) }
  if body.has("body") { return find-raw(body.body) }
  none
}

#let content-text(body) = {
  if type(body) == str { return body }
  if body.has("text") { return body.text }
  if body.has("children") { return body.children.map(content-text).join() }
  if body.has("body") { return content-text(body.body) }
  if body.func() == [ ].func() { return " " }
  ""
}

#let numbered-code(code) = {
  let lines = code.text.split("\n")
  let digits = str(lines.len()).len()
  block(
    width: 100%,
    stroke: 0.5pt + luma(180),
    inset: 8pt,
    {
      set par(leading: 0.5em)
      for (i, line) in lines.enumerate() {
        let number = str(i + 1)
        let padded-number = " " * (digits - number.len()) + number
        box(width: 2em, align(right)[
          #text(fill: luma(150), size: 10pt)[#padded-number]
        ])
        h(1.5em)
        raw(line, lang: code.lang)
        linebreak()
      }
    },
  )
}

#let style-listing(it) = {
  let caption-text = if it.caption != none {
    content-text(it.caption.body)
  } else { "" }
  let caption-words = caption-text.trim().split(" ")
  let is-pseudo = (
    caption-words.len() > 0 and lower(caption-words.first()) == "pseudo"
  )

  if it.caption != none {
    let chars = it.supplement.text.clusters()
    let supplement = upper(chars.first()) + chars.slice(1).join()
    let body = if is-pseudo { caption-words.slice(1).join(" ") } else {
      it.caption.body
    }
    align(left, par(first-line-indent: 0pt)[
      #supplement #it.counter.display(it.numbering).~#body
    ])
    v(-0.6em)
  }

  align(left, {
    set text(size: 12pt)
    set par(leading: 0.5em, first-line-indent: 0pt)

    if is-pseudo {
      block(
        width: auto,
        stroke: 0.5pt + luma(180),
        inset: 8pt,
        it.body,
      )
    } else {
      context {
        let code = find-raw(it.body)
        if code == none {
          block(width: 100%, it.body)
        } else {
          numbered-code(code)
        }
      }
    }
  })
}

#let listing(body, caption: none) = figure(
  kind: "listing",
  caption: caption,
  body,
)

#let bmstu(
  topic: "Здесь пишем тему",
  content,
) = {
  set text(size: 12pt, font: "Times New Roman Cyr", lang: "ru")
  set page(
    margin: (left: 3cm, right: 2cm, top: 2cm, bottom: 2cm),
  )

  title-page(topic)

  pagebreak()

  set text(13pt, font: "Times New Roman Cyr", hyphenate: true)
  set par(
    first-line-indent: (amount: 1.25cm, all: true),
    leading: 1.02em,
    spacing: 1.02em,
    justify: true,
  )

  set page(numbering: "1")
  set heading(numbering: "1.1")

  let heading-styles = (
    (level: 1, spacing: 0em, size: 1.2em),
    (level: 2, spacing: 0em, size: 1.2em),
    (level: 3, spacing: 0.5em, size: 1.03em),
  )

  show: body => heading-styles.fold(body, (body, style) => {
    show heading.where(level: style.level): it => {
      set text(size: style.size)
      it
      v(style.spacing)
    }
    body
  })

  show heading.where(level: 1): it => {
    for kind in ("listing", image, table) {
      counter(figure.where(kind: kind)).update(0)
    }
    pagebreak(weak: true)
    v(1em)
    if it.numbering == none {
      align(center, text(weight: "regular", upper(it.body)))
    } else {
      par(first-line-indent: 0pt)[#text(weight: "bold")[
        #counter(heading).display(it.numbering) #it.body
      ]]
    }
  }

  let figure-styles = (
    (kind: image, supplement: "рисунок", separator: [ --- ], position: bottom),
    (kind: table, supplement: "таблица", separator: [.~], position: top),
    (kind: "listing", supplement: "листинг", separator: none, position: none),
  )

  show: body => figure-styles.fold(body, (body, style) => {
    show figure.where(kind: style.kind): set figure(
      numbering: num => context {
        numbering("1.1", counter(heading).get().first(), num)
      },
      supplement: style.supplement,
    )

    if style.position != none and style.separator != none {
      show figure.where(kind: style.kind): set figure.caption(
        position: style.position,
        separator: style.separator,
      )
    }

    if style.kind == table {
      show figure.where(kind: table): it => block(width: 100%, {
        align(left, par(first-line-indent: 0pt)[#it.caption])
        align(center, it.body)
      })
      body
    } else {
      body
    }
  })

  set raw(theme: "assets/grayscale.tmTheme")

  show ref: it => {
    if it.element != none and it.element.func() == math.equation {
      link(it.element.location(), numbering(
        it.element.numbering,
        ..counter(math.equation).at(it.element.location()),
      ))
    } else {
      it
    }
  }

  show figure.caption: it => {
    let chars = it.supplement.text.clusters()
    let capitalized = upper(chars.first()) + chars.slice(1).join()
    [#capitalized #it.counter.display(it.numbering)#it.separator#it.body]
  }

  show figure.where(kind: "listing"): style-listing

  H(outlined: false)[Содержание]
  {
    set par(first-line-indent: 0pt, leading: 1em, spacing: 1em)
    set outline.entry(fill: repeat[.#h(3pt)])

    show outline.entry: it => {
      let element = it.element

      if element.func() != heading { return it }
      if element.level != 1 or element.numbering != none {
        return text(size: 1em, it)
      }

      context {
        let page-number = counter(page).at(element.location()).first()

        text(size: 1em, grid(
          columns: (auto, 1fr, auto),
          column-gutter: 4pt,
          link(element.location(), upper(element.body)),
          align(bottom, repeat[.#h(3pt)]),
          link(element.location(), str(page-number)),
        ))
      }
    }

    outline(
      title: none,
      indent: 0pt,
      depth: 3,
    )
  }

  set bibliography(style: "assets/gost-numeric-biblatex.csl")
  show bibliography: it => {
    show underline: set underline(stroke: 0.5pt, offset: 2pt)
    it
  }

  content
}

#let equation(body) = math.equation(numbering: "(1)", block: true, body)

#let nothing = $diameter$;
