#import "conf.typ": H, bmstu, equation, listing, ni
#import "@preview/fletcher:0.6.0" as fletcher: diagram, node, edge
#import "@preview/algorithmic:1.0.7"
#import algorithmic: algorithm, style-algorithm
#show: style-algorithm

#import "@preview/cetz:0.5.3"
#import "@preview/cetz-plot:0.1.4": chart

#let stroke-of(kind) = (
  if kind == "black" { 1pt } else { 0.8pt + rgb("#6b7280") }
)

#let uf(position, label, size, height, kind: "base") = node(
  position,
  [#set text(font: "New Computer Modern")
    #align(center)[#label \ #text(0.7em)[#size]]],
  width: 12mm,
  height: height * 1.2,
  stroke: stroke-of(kind),
)

#let lf(position, label, width, kind: "base") = node(
  position,
  text(0.72em)[#label],
  width: width,
  height: 8mm,
  stroke: stroke-of(kind),
)

#show: bmstu.with(
  topic: "Индуктивный вывод VPA в стиле L*",
)

#H[Введение]

#H[Заключение]

#bibliography(
  title: "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ",
  "biblio.bib",
)
