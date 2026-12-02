# VPL

Rust-библиотека индуктивного вывода visibly pushdown языков из конечного
упорядоченного алфавита и функции `In(word) -> bool`. Перенесён **весь стабильный
learner R01**: обучение, вывод ролей, деревья и GF(2)-гипотеза, Z3 admission,
поиск контрпримеров, optional seeds, recovery и учёт ресурсов.

Корень содержит Cargo workspace; единственный crate — `vpl/`.
Cargo-зависимостей нет. Внешний Z3 вызывается через CLI. Полный learner сейчас
поддерживает Unix; отдельные математические компоненты не требуют Z3.

## Запуск

```sh
devenv shell
check
cargo run --release --example learn_balanced
```

Окружение включает Rust, Cargo, rustfmt, Clippy, rust-analyzer, Z3 и Typst.
`devenv test` запускает fmt, Clippy, тесты и проверку доступности Z3/Typst.
`devenv up` предназначен для сервисов; сервисов в этом проекте нет.
Nix inputs закреплены в `devenv.yaml`/`devenv.lock`; package set совпадает с R01.
В среде с уже доступными Rust и Z3 можно запускать Cargo напрямую.
Python для сборки, library, CLI и Rust-тестов не требуется.

## Библиотечный API

```rust,no_run
use vpl::{learn, Alphabet, LearningConfig};

let alphabet = Alphabet::new(['a', 'b'])?;
let mut membership = |word: &[char]| word.iter().all(|&symbol| symbol == 'a');
let config = LearningConfig { mq: 10_000, ..LearningConfig::default() };
let result = learn(&alphabet, &mut membership, &[], &config)?;

if let Some(model) = result.model() {
    let word = alphabet.encode(&['a', 'a'])?;
    println!("prediction: {}", model.accepts(&word)?);
}
println!("stop: {}, MQ: {}", result.stop_reason(), result.stats().mq);
# Ok::<(), vpl::Error>(())
```

Символами могут быть `char`, строки или enum. Алгоритму не передаются роли
Call/Return/Internal. `learn` преобразует атомы в компактные индексы;
`learn_indices` позволяет передать индексный oracle напрямую.
Токенизация исходного текста находится за границей библиотеки.

Третий аргумент `learn` — optional seeds, закодированные тем же `Alphabet`.
Пустой список включает обычный seedless режим. Seeds — предложения:
их положительные метки заново проверяются через настоящий `In` в общем MQ-бюджете.
`In` должен быть чистым, стабильным и тотальным. Его вызов не прерывается
принудительно; wall-clock ограничения проверяются между вызовами и этапами.

Модель — **аппроксимация**. Она проверяется по всему фактически оплаченному
transcript; ни наличие модели, ни отсутствие найденного CE не означают Equivalent.
При невозможности выдать модель результат сохраняет stop reason, transcript,
seed report и рабочие counters. Ошибка внутренней валидации видна через
`model_validation_error()`, исходные диагностики при этом сохраняются.
`elapsed_micros()` измеряет исходный learning run, `validation_micros()` —
отдельную заключительную проверку без новых MQ.

Численные ограничения R01 сохранены: непустой алфавит до 64 атомов, GF(2)-rank
до 63, проверенная рациональная арифметика `i128`. Default policy соответствует
recovery binding R01 с 100 000 MQ и wall budget 540 s; caps настраиваются через
`LearningConfig`. Rank — размерность представления, не число состояний минимального VPA.

Имеющиеся experimental controls сохранены и выключены по умолчанию. При явном
включении adaptive acquisition нужно проверять `acquisition_cleanup_pending()`
и явно завершать bounded cleanup через `finish_acquisition`; скрытых MQ или
cleanup в `Drop` нет. Это сохранение исходного дополнительного режима,
а не новая эвристика или рекомендация менять выбранный R01 default.

Порядок символов значим: encoded words должны использовать один и тот же
упорядоченный алфавит. Проверка размера не устанавливает равенство самих символов.

## Структура и происхождение

- `vpl/src/learning.rs`: проверяемая публичная граница learner и модели.
- `vpl/src/engine/`: полная внутренняя реализация R01, обычные Rust-модули.
- `vpl/src/{alphabet,visibility,gf2,rational,error}.rs`: отдельные математические компоненты.
- `vpl/examples/learn_balanced.rs`: полный библиотечный запуск из Σ + In, без seeds.
- `vpl/src/bin/vpl.rs`: совместимый транспорт для сравнительных проверок.

Сборка и выполнение не читают старый `vpa`, исследовательские отчёты или корпуса.
Ни `build.rs`, ни подмены текста, ни `OUT_DIR`-генерации Rust-исходников нет.
Стабильный engine материализован из R01 один раз. Исходная реализация и
исследовательские отчёты сохранены в проекте `vpa`.

Для совместимого MQ-протокола доступны:

```sh
cargo run --release --bin vpl -- learn 3 100000 z3
cargo run --release --bin vpl -- learn 3 recovery-100000 z3 --seeds seeds.json
```

Этот транспорт пишет `Q\t[indices]` и ждёт `0`/`1` на stdin. Для обычного
использования удобнее библиотечный вызов, где membership — Rust closure.
Режим `predict` сохраняет исходный числовой wire codec уже полученной модели.

## Проверки и границы

Тесты включают исходные synthetic R01 проверки, публичный API, budgets/seed
validation, replay реального transcript и управление solver process group.
Process tests используют небольшой std-only Rust helper вместо Python по
абсолютному Nix-пути. Единственный небольшой Unix FFI для очистки собственной
solver process group изолирован в `engine/process_group.rs`; unsafe запрещён
в остальном workspace с локальным разрешением только в этой функции.

`vpl/tests/reference/r01_kernel.rs` — неизменённый тестовый снимок старого
count kernel. Differential tests сверяют ранги и полный порядок кандидатов;
малые случаи дополнительно проверяются полным перебором. Для GF(2) проверяются
все матрицы размерностей 0…3 и граница 63.

Счётные constraints необходимы при well-matched positives, но не сертификат
правильных ролей: all-internal всегда удовлетворяет им. Зависимые положительные
слова всё ещё нужны для prefix constraints. Публичный `RoleCandidates` владеет
снимком ядра; после новых независимых уравнений нужен новый курсор. Внутренний
R01 engine сохраняет свою исходную автоматическую логику сброса курсоров.

Сравнения old/new learner проверяют перенос поведения, а не новый quality gain.
Исторические sampled recall/precision/F1 R01 не заменяют проверки новых bytes
и не являются гарантией точного обучения всех VPL.
