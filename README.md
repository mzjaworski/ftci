# FTCI

FloaT Code Interpreter (FTCI) is a C++20 library with Python bindings for
running linear genetic programs on PyTorch tensors. Floating point values
encode instruction selectors and operands, including register indices.
Supply input and parameter tensors separately from the program.

## Features

- **Instruction composition.** Pass results between instructions through
  registers. The logic programming use case chains three rules to find
  cousins from parent relationships.
  [Python](examples/python/use_cases/logic_programming.py) ·
  [C++](examples/cpp/use_cases/logic_programming.cpp)

- **Gradient training.** PyTorch autograd can propagate gradients through
  every built-in instruction to the input and working tensors it reads.
  Use a PyTorch optimizer to update parameters connected to the loss.
  The example trains a three-layer ReLU network to predict absolute values.
  [Python](examples/python/use_cases/network_training.py) ·
  [C++](examples/cpp/use_cases/network_training.cpp)

- **Custom instructions.** Extend the instruction set with tensor operations
  you define in C++ or Python. The half adder use case registers a NAND
  instruction and calls it five times to compute the sum bit and carry bit.
  [Python](examples/python/use_cases/combinational_logic.py) ·
  [C++](examples/cpp/use_cases/combinational_logic.cpp)

- **Reusable programs.** Test new parameter values on the same program and
  inputs. The walkthrough changes `2x + 1` to `3x - 1` by passing new parameters.
  [Reuse a program](#reuse-a-program)

- **Sequence operations.** Choose what past samples contribute to each output.
  Windowed dense layers read a trailing window, dilated causal convolutions
  use spaced samples, and windowed RNNs carry state within each window.
  [Built-in instructions](#built-in-instructions)

- **Execution statistics.** Read the instruction count and the access counts
  reported for input registers, output registers, and parameters.
  A two-step demo shows how to read the counters.
  [Python](examples/python/execution_statistics.py) ·
  [C++](examples/cpp/execution_statistics.cpp)

- **Correctness.** Use direct PyTorch calculations as a reference when
  checking a program's outputs or parameter gradients. The tests show how to
  make both comparisons and verify that completed register writes survive
  when a program ends mid-instruction.
  [Run the tests](#run-the-tests)

- **API reference.** Look up instruction operands, parameter layouts, and
  interpreter behavior in the C++ reference or directly in Python with
  `help()`.
  [C++ reference](#generate-the-c-reference) ·
  [Python walkthrough](#run-a-program-in-python)

## Build from source on Linux

Use CMake 3.29 or newer, Make, and a C++20 toolchain with `std::format`.
The build needs PyTorch plus Python development headers and libraries.
CUDA builds of PyTorch require a compatible CUDA toolkit.
[PyTorch installation guide](https://pytorch.org/get-started/locally/)

Tested with Python 3.11.11, PyTorch 2.8.0+cu126, CMake 4.2.1, GCC 15.2.1,
and CUDA Toolkit 12.9.

Activate the Python environment and configure GitHub SSH access before cloning.

```sh
git clone --recurse-submodules git@github.com:mzjaworski/ftci.git
cd ftci
cmake . -DBUILD_PYBIND11=ON
make -j 6
```

For an existing checkout, run `git submodule update --init --recursive` before
building. The build puts `libftci.so` and `py_ftci` in the repository root and
the C++ examples in `ftci/bin/`. Set `-DBUILD_PYBIND11=OFF` to build the C++
library and examples with the same PyTorch installation.

Check the Python build.

```sh
PYTHONPATH=. python examples/python/instructions/dense.py
```

The last line is `output tensor([10., 16., 22.])`.

## Run a program in Python

Run these snippets in order in a Python shell at the repository root. Here,
`dense` computes `2x + 1` for three samples.

```python
import torch

from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=0, or_count=1)
dense = instruction.dense(
    max_in_reg_1=1,   # max input registers to read
    max_in_reg_2=0,   # max working registers to read
    max_out_reg_1=1,  # max output registers to write
    max_out_reg_2=0,  # max working registers to write
    activation_function="none",
)
context.add_instruction(dense)

opcodes = [
    0.0,                 # select the first registered instruction
    1.0, 0.0, 1.0, 0.0,  # read one input register and write one output register
    0.0, 0.0, 0.0,       # parameter row, output destination, and input source
]
inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([[2.0, 1.0]])

state = context.interpret(opcodes, input=inputs, data=parameters)
print(state._or[0].get_data())  # tensor([3., 5., 7.])
```

The first dimension of each tensor selects a register. Here, `inputs[0]`
holds three samples and `parameters[0]` holds one weight and bias. Read
the first output tensor with `state._or[0].get_data()`.

Use `help(interpreter.context.interpret)` for the Python overloads and
`help(instruction.dense)` for the operand and parameter layout.

Each step starts with an instruction index, assigned in registration order
from zero. When mixing instructions, pad shorter operand lists with zeros
up to the largest `opcode_budget()` in the context before the next step.

Built-in instructions add to output registers and replace values in working
registers. Running `opcodes * 2` gives `[6, 10, 14]`. If the list ends before
a step has all its operands, `interpret()` stops before executing that step.
For example, `opcodes + opcodes[:-1]` leaves `[3, 5, 7]` in the output.

### Reuse a program

Pass a new parameter tensor to compute `3x - 1` with the same opcodes.

```python
new_parameters = torch.tensor([[3.0, -1.0]])
state = context.interpret(opcodes, input=inputs, data=new_parameters)
print(state._or[0].get_data())  # tensor([2., 5., 8.])
```

### Register a custom instruction

Subclass `instruction.instruction`, set the operand count, and override
`execute()`. Register an instance with `add_instruction()`. The single
operand here is the scale factor.

```python
class scale_input(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=1)

    def execute(self, state, operands):
        values = state._ir[0].get_data()
        state._or[0].set_data(values * operands[0])


custom_context = interpreter.context(gpr_count=0, or_count=1)
custom_context.add_instruction(scale_input())
state = custom_context.interpret([0.0, 3.0], input=inputs)
print(state._or[0].get_data())  # tensor([3., 6., 9.])
```

In C++, derive from `mz::ftci::instruction::instruction` and register a
`std::shared_ptr` with `context::add_instruction()`. Include `<ftci/ftci.hpp>`
with `include/` on the compiler's include path.
[Public C++ header](include/ftci/ftci.hpp)

## Built in instructions

| Name | Behavior |
| --- | --- |
| `dense` | Applies an affine map and a configurable activation to each sample. |
| `range_dense` | Applies a dense transform to register ranges selected by count and start. |
| `step_dense` | Selects the parameter row by the number of instructions already executed. |
| `window_dense` | Applies an affine map and activation to each trailing window. |
| `step_window_dense` | Uses trailing windows and selects parameters by execution count. |
| `split_window_dense` | Uses a windowed affine map, separate activations for working and output values, and parameters selected by execution count. |
| `causal_conv1d` | Applies a causal 1D convolution with configurable dilation. |
| `window_rnn` | Runs an RNN from zero hidden state in each trailing window and uses its final output. |

`window_rnn` uses detached copies of the supplied weights and biases.
Backpropagation reaches its source tensors and the internal recurrent
layer's parameters.

## Run the examples

Browse standalone examples, instruction demos, and use cases.
[Python examples](examples/python) · [C++ examples](examples/cpp)

The program evolution example ranks two-step programs by mean absolute error,
keeps the best, and samples variants that change one operation. Run either
version from the repository root with an optional seed, which defaults to `7`.
[Python](examples/python/use_cases/program_evolution.py) ·
[C++](examples/cpp/use_cases/program_evolution.cpp)

```sh
PYTHONPATH=. python examples/python/use_cases/program_evolution.py 7
./ftci/bin/program_evolution 7
```

With seed `7`, the best error drops from `3` to `0`, reaching `2x + 1` in
generation four.

## Run the tests

After building the Python extension, run the tests from the repository root.

```sh
python -m unittest discover -s tests -v
```

- **Numerical agreement.** Compare dense and causal convolution outputs and
  two-layer network gradients with PyTorch. Check windowed RNN outputs
  against hand-calculated counts.
- **Interpreter behavior.** Check output accumulation, working register
  replacement, and the state returned when operands are missing.

## Generate the C++ reference

With Doxygen installed, run this from the repository root.

```sh
doxygen Doxyfile
```

Open `build/docs/index.html` in a browser. The reference covers
`include/ftci` and uses MathJax from its CDN to render equations.

## Licenses

The original FTCI code is licensed under the GNU Affero General Public License
v3.0 (`AGPL-3.0-only`).
[LICENSE.txt](LICENSE.txt)

Each submodule contains its own license text.

| Submodule | License |
| --- | --- |
| `libs/pytorch_bindings` | BSD 3-Clause |
| `libs/cmake_utilities` | MIT |
| `libs/pybind11` | BSD 3-Clause |
