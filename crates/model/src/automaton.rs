//! Expand the checked linear hypothesis into an ordinary deterministic VPA.

use crate::{Error, ExportError, Model, ModelOperation as Op, Result as ModelResult};
use kernel::{Kernel, Role, Word};
use std::{
    collections::{BTreeMap, VecDeque},
    result::Result,
};

const DEFAULT_STATE_LIMIT: usize = 4096;
const DEFAULT_TRANSITION_LIMIT: usize = 65_536;

/// Bounds on a complete export; exceeding them never returns a partial VPA.
#[derive(Clone, Copy, Debug)]
pub struct ExportLimits {
    /// Maximum number of control states.
    pub states: usize,
    /// Maximum number of explicit transitions.
    pub transitions: usize,
}

impl Default for ExportLimits {
    fn default() -> Self {
        Self {
            states: DEFAULT_STATE_LIMIT,
            transitions: DEFAULT_TRANSITION_LIMIT,
        }
    }
}

/// What a transition does to the stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackAction {
    /// Leave the stack unchanged.
    Internal,
    /// Push this stack-symbol index.
    Push(usize),
    /// Match and pop this stack-symbol index.
    Pop(usize),
    /// Read a return at bottom, preserving the bottom marker.
    BottomReturn,
}

/// An ordinary control-state transition labelled by one alphabet symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    /// Source control state.
    pub from: usize,
    /// Input symbol index.
    pub symbol: usize,
    /// Target control state.
    pub to: usize,
    /// Stack operation and its label.
    pub stack: StackAction,
}

/// A pushed frame remembers the caller and the call symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackSymbol {
    /// Caller control state.
    pub caller: usize,
    /// Input call symbol.
    pub call: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum StackCondition {
    Any,
    Bottom,
    Symbol(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TransitionKey {
    from: usize,
    symbol: usize,
    stack: StackCondition,
}

/// Ordinary deterministic VPA, accepting by final state after the whole word.
/// Missing transitions reject. The bottom marker is implicit and never popped.
#[derive(Clone, Debug)]
pub struct Vpa {
    roles: Vec<Role>,
    accepting: Vec<bool>,
    stack: Vec<StackSymbol>,
    transitions: BTreeMap<TransitionKey, Transition>,
}

impl Vpa {
    /// The initial state is q0.
    pub fn initial_state(&self) -> usize {
        0
    }

    /// Number of concrete control states, distinct from the linear rank.
    pub fn state_count(&self) -> usize {
        self.accepting.len()
    }

    /// Number of symbols in the original ordered alphabet.
    pub fn alphabet_size(&self) -> usize {
        self.roles.len()
    }

    /// Inferred partition in the original alphabet order.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }

    /// Accepting control states; the residual stack need not be empty.
    pub fn accepting_states(&self) -> impl Iterator<Item = usize> + '_ {
        self.accepting
            .iter()
            .enumerate()
            .filter_map(|(state, &accept)| accept.then_some(state))
    }

    /// Pushed stack symbols; the separate bottom marker is not included.
    pub fn stack_symbols(&self) -> &[StackSymbol] {
        &self.stack
    }

    /// Explicit transitions in deterministic source/symbol/stack order.
    pub fn transitions(&self) -> impl Iterator<Item = &Transition> {
        self.transitions.values()
    }

    /// Evaluate an encoded word using only concrete states and stack symbols.
    pub fn accepts(&self, word: &Word) -> ModelResult<bool> {
        word.check_alphabet(self.alphabet_size())?;
        self.accepts_indices(word.as_indices())
    }

    /// Validate raw symbol indices and simulate the exported automaton.
    pub fn accepts_indices(&self, word: &[usize]) -> ModelResult<bool> {
        if let Some(position) = word
            .iter()
            .position(|&symbol| symbol >= self.alphabet_size())
        {
            return Err(kernel::Error::UnknownSymbol { position }.into());
        }

        let mut state = self.initial_state();
        let mut stack = Vec::new();

        for &symbol in word {
            let stack_condition = match self.roles[symbol] {
                Role::Internal | Role::Call => StackCondition::Any,
                Role::Return => stack
                    .last()
                    .copied()
                    .map_or(StackCondition::Bottom, StackCondition::Symbol),
            };
            let key = TransitionKey {
                from: state,
                symbol,
                stack: stack_condition,
            };

            let Some(transition) = self.transitions.get(&key) else {
                return Ok(false);
            };

            match transition.stack {
                StackAction::Internal | StackAction::BottomReturn => (),
                StackAction::Push(frame) => stack.push(frame),
                StackAction::Pop(_) => {
                    stack.pop();
                }
            }

            state = transition.to;
        }

        Ok(self.accepting[state])
    }
}

impl Vpa {
    /// Expand the supplied hypothesis into an equivalent ordinary deterministic VPA.
    /// The explicit state space can be exponential; limits bound the complete export.
    pub fn from_model<K: Kernel>(model: &Model<'_, K>, limits: ExportLimits) -> ModelResult<Self> {
        expand(model, limits).map_err(Error::Export)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Control {
    module: usize,
    prefix: u64,
    functional: u64,
}

enum Pending {
    State(usize),
    Frame(usize),
}

struct Expansion<'a, 'k, K: Kernel> {
    model: &'a Model<'k, K>,
    limits: ExportLimits,
    vpa: Vpa,
    controls: Vec<Control>,
    index: BTreeMap<Control, usize>,
    pending: VecDeque<Pending>,
    states_by_module: Vec<Vec<usize>>,
    frames_by_call: Vec<Vec<usize>>,
    calls: Vec<usize>,
    returns: Vec<usize>,
    internals: Vec<usize>,
}

fn expand<K: Kernel>(model: &Model<'_, K>, limits: ExportLimits) -> Result<Vpa, ExportError> {
    let symbols = |role| {
        model
            .roles()
            .iter()
            .enumerate()
            .filter_map(move |(i, &r)| (r == role).then_some(i))
            .collect()
    };

    let mut expansion = Expansion {
        model,
        limits,
        vpa: Vpa {
            roles: model.roles().to_vec(),
            accepting: vec![],
            stack: vec![],
            transitions: BTreeMap::new(),
        },
        controls: vec![],
        index: BTreeMap::new(),
        pending: VecDeque::new(),
        states_by_module: vec![vec![]; model.alphabet_size() + 1],
        frames_by_call: vec![vec![]; model.alphabet_size()],
        calls: symbols(Role::Call),
        returns: symbols(Role::Return),
        internals: symbols(Role::Internal),
    };

    expansion.intern(Control {
        module: 0,
        prefix: model.apply(Op::Empty { module: 0 }, 0, 0),
        functional: model.final_vector(),
    })?;

    if model.final_vector() == 0 {
        return Ok(expansion.vpa);
    }

    while let Some(pending) = expansion.pending.pop_front() {
        match pending {
            Pending::State(state) => expansion.state(state)?,
            Pending::Frame(frame) => expansion.frame(frame)?,
        }
    }

    Ok(expansion.vpa)
}

impl<K: Kernel> Expansion<'_, '_, K> {
    fn intern(&mut self, control: Control) -> Result<usize, ExportError> {
        if let Some(&state) = self.index.get(&control) {
            return Ok(state);
        }
        if self.controls.len() >= self.limits.states {
            return Err(ExportError::StateLimit {
                limit: self.limits.states,
            });
        }

        let state = self.controls.len();
        let output = self.model.apply(
            Op::Finish {
                module: control.module,
            },
            control.prefix,
            0,
        );

        self.controls.push(control);
        self.index.insert(control, state);
        self.vpa
            .accepting
            .push(self.model.automaton().scalar_product(
                2 * control.module + 1,
                output,
                control.functional,
            ));
        self.pending.push_back(Pending::State(state));
        Ok(state)
    }

    fn edge(
        &mut self,
        from: usize,
        symbol: usize,
        control: Control,
        stack: StackAction,
    ) -> Result<(), ExportError> {
        if control.prefix == 0 {
            return Ok(());
        }
        if self.vpa.transitions.len() >= self.limits.transitions {
            return Err(ExportError::TransitionLimit {
                limit: self.limits.transitions,
            });
        }

        let to = self.intern(control)?;

        let stack_condition = match stack {
            StackAction::Internal | StackAction::Push(_) => StackCondition::Any,
            StackAction::BottomReturn => StackCondition::Bottom,
            StackAction::Pop(frame) => StackCondition::Symbol(frame),
        };
        let key = TransitionKey {
            from,
            symbol,
            stack: stack_condition,
        };

        self.vpa.transitions.insert(
            key,
            Transition {
                from,
                symbol,
                to,
                stack,
            },
        );
        Ok(())
    }

    fn state(&mut self, state: usize) -> Result<(), ExportError> {
        let q = self.controls[state];

        if q.prefix == 0 {
            return Ok(());
        }

        for i in 0..self.internals.len() {
            let symbol = self.internals[i];
            let prefix = self.model.apply(
                Op::Internal {
                    module: q.module,
                    symbol,
                },
                q.prefix,
                0,
            );

            self.edge(
                state,
                symbol,
                Control { prefix, ..q },
                StackAction::Internal,
            )?;
        }

        for i in 0..self.calls.len() {
            let call = self.calls[i];
            let module = call + 1;
            let prefix = self.model.apply(Op::Empty { module }, 0, 0);
            let mut functional = 0;

            if prefix == 0 {
                continue;
            }

            for bit in 0..self.model.dimensions()[2 * module + 1] {
                let image = self.model.apply(
                    Op::PendingCall {
                        module: q.module,
                        call,
                    },
                    q.prefix,
                    1 << bit,
                );

                if self
                    .model
                    .automaton()
                    .scalar_product(2 * q.module + 1, image, q.functional)
                {
                    functional |= 1 << bit;
                }
            }

            let frame = self.vpa.stack.len();

            self.edge(
                state,
                call,
                Control {
                    module,
                    prefix,
                    functional,
                },
                StackAction::Push(frame),
            )?;
            self.vpa.stack.push(StackSymbol {
                caller: state,
                call,
            });
            self.pending.push_back(Pending::Frame(frame));
        }

        for i in 0..self.returns.len() {
            let symbol = self.returns[i];

            if q.module == 0 {
                let prefix = self.model.apply(Op::BottomReturn { symbol }, q.prefix, 0);

                self.edge(
                    state,
                    symbol,
                    Control { prefix, ..q },
                    StackAction::BottomReturn,
                )?;
            } else {
                let call = q.module - 1;
                let count = self.frames_by_call[call].len();

                for j in 0..count {
                    self.return_edge(state, self.frames_by_call[call][j], symbol)?;
                }
            }
        }

        self.states_by_module[q.module].push(state);
        Ok(())
    }

    fn frame(&mut self, frame: usize) -> Result<(), ExportError> {
        let call = self.vpa.stack[frame].call;
        let module = call + 1;

        for i in 0..self.returns.len() {
            let symbol = self.returns[i];
            let count = self.states_by_module[module].len();

            for j in 0..count {
                self.return_edge(self.states_by_module[module][j], frame, symbol)?;
            }
        }

        self.frames_by_call[call].push(frame);
        Ok(())
    }

    fn return_edge(
        &mut self,
        state: usize,
        frame: usize,
        symbol: usize,
    ) -> Result<(), ExportError> {
        let stack = self.vpa.stack[frame];
        let caller = self.controls[stack.caller];
        let body = self.controls[state];
        let prefix = self.model.apply(
            Op::MatchedCall {
                module: caller.module,
                call: stack.call,
                return_symbol: symbol,
            },
            caller.prefix,
            body.prefix,
        );

        self.edge(
            state,
            symbol,
            Control { prefix, ..caller },
            StackAction::Pop(frame),
        )
    }
}

#[cfg(test)]
#[path = "automaton_test.rs"]
mod tests;
