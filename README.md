# FTCI

FloaT Code Interpreter (FTCI) is a C++20 library with Python bindings for
running linear genetic programs on PyTorch tensors. Run different instruction
sequences with the same inputs and weights, or reuse a sequence with new tensors.

[Features](#features) · [Quick start](#quick-start) ·
[Python walkthrough](#write-a-program-in-python) · [Examples](#examples) ·
[C++ reference](#generate-the-c-reference)

## Features

- **Programmable computation.** Pass results between instructions to build
  networks or chain rules. The logic programming example combines three rules
  to find cousins from a table of parents and children.
  [Python](examples/python/logic_programming.py) ·
  [C++](examples/cpp/logic_programming.cpp)

- **Gradient training.** Backpropagate a PyTorch loss through any built-in
  instruction to the input tensors and intermediate results it reads.
  The training example uses a PyTorch optimizer to fit a three-layer ReLU
  network to the absolute value function.
  [Python](examples/python/network_training.py) ·
  [C++](examples/cpp/network_training.cpp)

- **Custom instructions.** Register your own tensor operations in C++ or
  Python and call them alongside built-in instructions. The combinational
  logic example reuses one registered NAND operation to build a half adder.
  [Python](examples/python/combinational_logic.py) ·
  [C++](examples/cpp/combinational_logic.cpp) ·
  [Register a custom instruction](#register-a-custom-instruction)

- **Sequence operations.** Choose what past samples contribute to each output.
  Windowed dense layers read a trailing window, dilated causal convolutions
  use spaced samples, and windowed RNNs carry state within each window.
  [Built-in instructions](#built-in-instructions)

## Quick start

### Build from source on Linux

The build requires CMake 3.29 or newer, Make, a C++20 toolchain with
`std::format`, PyTorch, and Python development headers and libraries.
CUDA builds of PyTorch also require a compatible CUDA toolkit.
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
building. The build writes `libftci.so` and `py_ftci` to the repository root
and C++ examples to `ftci/bin/`. Set `-DBUILD_PYBIND11=OFF` to build without
Python bindings.

### Run the dense example

From the repository root, run either version.

```sh
# python
PYTHONPATH=. python examples/python/instructions/dense.py
# c++
./ftci/bin/dense
```

Both versions print `[10, 16, 22]` as the final output.

## Write a program in Python

Work through the snippets in one Python shell at the repository root. Start
with a `dense` step that computes `2x + 1`.

```python
import torch

from py_ftci import instruction, interpreter

# spawn interpreter with zero _gpr registers and one _or register
context = interpreter.context(gpr_count=0, or_count=1)

# register dense instruction
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([[
    2.0,  # weight that doubles each sample
    1.0   # bias added to each result
]])

# specify program code
opcodes = [
    0.0,       # select dense
    1.0, 0.0,  # read 1 register from _ir and 0 from _gpr
    1.0, 0.0,  # write to 1 register in _or and 0 in _gpr
    0.0,       # use _dst[0]
    0.0,       # add to _or[0]
    0.0,       # read _ir[0]
               # interpreted as dense[_dst[0], _or[0], _ir[0]]
]

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)
print(state._or[0].get_data())  # tensor([3., 5., 7.])
```

The interpreter loads the rows of `inputs` into `_ir` and the rows of
`parameters` into `_dst`.

Each step starts with an instruction index, assigned in registration order
from zero. When mixing instructions, pad shorter operand lists with zeros
up to the largest `opcode_budget()` in the context before the next step.

Built-in instructions add to output registers and replace values in working
registers. Here, `opcodes * 2` gives `[6, 10, 14]`. If the final step is
missing operands, `interpret()` returns the state left by the completed steps.

Use `help(interpreter.context.interpret)` for the Python overloads and
`help(instruction.dense)` for the operand and parameter layout.

### Reuse a program

Pass a new parameter tensor to compute `3x - 1` with the same opcodes.

```python
new_parameters = torch.tensor([[3.0, -1.0]])
state = context.interpret(opcodes, input=inputs, data=new_parameters)
print(state._or[0].get_data())  # tensor([2., 5., 8.])
```

### Register a custom instruction

Subclass `instruction.instruction`, set `opcode_budget` to the number of
operands, and implement `execute()`.

```python
class scale_input(instruction.instruction):
    def __init__(self):
        # read one scale factor from the bytecode
        super().__init__(opcode_budget=1)

    def execute(self, state, operands):
        values = state._ir[0].get_data()
        state._or[0].set_data(values * operands[0])


# spawn interpreter with zero _gpr registers and one _or register
custom_context = interpreter.context(gpr_count=0, or_count=1)

# register scale_input instruction
custom_context.add_instruction(scale_input())

# specify program code
custom_opcodes = [
    0.0,  # select scale_input
    3.0,  # scale _ir[0] and write the result to _or[0]
          # interpreted as scale_input[factor(3)]
]

# run program and fetch machine state after execution
state = custom_context.interpret(custom_opcodes, input=inputs)
print(state._or[0].get_data())  # tensor([3., 6., 9.])
```

In C++, derive from `mz::ftci::instruction::instruction` and register a
`std::shared_ptr` with `context::add_instruction()`. Include `<ftci/ftci.hpp>`
with `include/` on the compiler's include path.
[Public C++ header](include/ftci/ftci.hpp)

## Built in instructions

| Name | Behavior | Examples |
| --- | --- | --- |
| `dense` | Applies an affine map and a configurable activation to each sample. | [Python](examples/python/instructions/dense.py) · [C++](examples/cpp/instructions/dense.cpp) |
| `range_dense` | Applies a dense transform to register ranges selected by count and start. | [Python](examples/python/instructions/range_dense.py) · [C++](examples/cpp/instructions/range_dense.cpp) |
| `step_dense` | Selects the parameter row by the number of instructions already executed. | [Python](examples/python/instructions/step_dense.py) · [C++](examples/cpp/instructions/step_dense.cpp) |
| `window_dense` | Applies an affine map and activation to each trailing window. | [Python](examples/python/instructions/window_dense.py) · [C++](examples/cpp/instructions/window_dense.cpp) |
| `step_window_dense` | Uses trailing windows and selects parameters by execution count. | [Python](examples/python/instructions/step_window_dense.py) · [C++](examples/cpp/instructions/step_window_dense.cpp) |
| `split_window_dense` | Uses a windowed affine map, separate activations for working and output values, and parameters selected by execution count. | [Python](examples/python/instructions/split_window_dense.py) · [C++](examples/cpp/instructions/split_window_dense.cpp) |
| `causal_conv1d` | Applies a causal 1D convolution with configurable dilation. | [Python](examples/python/instructions/causal_conv1d.py) · [C++](examples/cpp/instructions/causal_conv1d.cpp) |
| `window_rnn` | Runs an RNN from zero hidden state in each trailing window and uses its final output. | [Python](examples/python/instructions/window_rnn.py) · [C++](examples/cpp/instructions/window_rnn.cpp) |

## Examples

Browse the example directories for complete programs and individual
instruction demos.
[Python examples](examples/python) · [C++ examples](examples/cpp)

### Program evolution

Rank two-step programs by mean absolute error, keep the best, and try variants
that change one operation. Pass an optional seed as the first argument to either
version. The default seed `7` finds `2x + 1` with zero error in generation four.
[Python](examples/python/program_evolution.py) ·
[C++](examples/cpp/program_evolution.cpp)

### Skip connection

Add a layer's input to its output by writing both paths to the same output
register.
[Python](examples/python/skip_connection.py) ·
[C++](examples/cpp/skip_connection.cpp)

### Execution counters

Run two dense steps and read the counters from the returned state. Use them
to compare runs by instruction count, input register reads, output register
writes, and reported parameter accesses.
[Python](examples/python/execution_statistics.py) ·
[C++](examples/cpp/execution_statistics.cpp)

## Run the tests

After building the Python extension, run the tests from the repository root.

```sh
python -m unittest discover -s tests -v
```

- **Numerical agreement.** Compare dense and causal convolution outputs and
  two-layer dense network gradients with direct PyTorch implementations.
  Check windowed RNN outputs against hand-calculated counts.
- **Interpreter behavior.** Verify that writes to output registers add
  together, writes to working registers replace their previous values, and an
  incomplete final instruction leaves earlier writes intact.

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
