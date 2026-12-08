# FTCI

FloaT Code Interpreter (FTCI) is a C++20 library with Python bindings for
executing linear genetic programs on PyTorch tensors. Programs are encoded as
sequences of floating point values that select instructions and the registers
they read and write. Working registers carry intermediate results between
instructions. Parameters such as weights and biases are supplied separately
from the program.

## Features

- **Rule composition.** Chain rules through working registers to derive new
  relations. The logic programming example finds cousins from parent facts.
  [Python](examples/python/use_cases/logic_programming.py) ·
  [C++](examples/cpp/use_cases/logic_programming.cpp)
- **Sequence operations.** Process tensor sequences with dense maps over
  trailing windows, dilated causal convolutions, and windowed recurrent networks.
  [Built-in instructions](#built-in-instructions)
- **Custom instructions.** Register new tensor operations in C++ or Python.
  The half adder example uses a custom NAND instruction to compute a sum bit
  and a carry bit for every pair of inputs.
  [Python](examples/python/use_cases/combinational_logic.py) ·
  [C++](examples/cpp/use_cases/combinational_logic.cpp)
- **Gradient training.** Fit a program's weights and biases with PyTorch
  autograd and an optimizer. The example trains a three-layer ReLU network to
  predict absolute values and reports the training loss.
  [Python](examples/python/use_cases/network_training.py) ·
  [C++](examples/cpp/use_cases/network_training.cpp)

## Build from source on Linux

The build requires CMake 3.29 or newer, Make, and a C++20 toolchain with
`std::format` support. Git needs SSH access to GitHub to fetch the submodules.

Install PyTorch in the Python environment you use for the build. That
environment must provide Python development headers and libraries. If you use
a CUDA build of PyTorch, CMake also needs a compatible CUDA toolkit.
[PyTorch installation guide](https://pytorch.org/get-started/locally/)

Tested with Python 3.11.11, PyTorch 2.8.0+cu126, CMake 4.2.1, GCC 15.2.1,
and CUDA Toolkit 12.9.

### Configure and compile

Clone the repository with its submodules.

```sh
git clone --recurse-submodules git@github.com:mzjaworski/ftci.git
cd ftci
```

For an existing checkout, run `git submodule update --init --recursive` from the
repository root.

Activate the Python environment with PyTorch and build from the repository root.

```sh
cmake . -DBUILD_PYBIND11=ON
make -j 6
```

The build produces `libftci.so` and the `py_ftci` Python extension in the
repository root. To build without the Python extension, configure with
`-DBUILD_PYBIND11=OFF`.

### Check the build

With the Python extension built, run the dense instruction example from the
repository root.

```sh
PYTHONPATH=. python examples/python/instructions/dense.py
```

The example passes an intermediate result between two instructions and ends
with `output tensor([10., 16., 22.])`. Add the repository root to `PYTHONPATH`
when running the scripts from another directory.

## Run a program in Python

Start a Python shell from the repository root and run the snippets in order.
The context defines the available instructions and the number of working and
output registers. Here, `dense` applies `2x + 1` to three input values.

```python
import torch

from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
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

Each row of `inputs` becomes an input register, and each row of `parameters`
becomes a data store register. The instruction reads three values from
`inputs[0]` and uses the weight `2` and bias `1` from `parameters[0]`.
`interpret()` returns the program state. In the last line, `state._or[0]`
selects the first output register and `get_data()` reads its tensor.

Each step starts with an instruction selector followed by its operands.
Selectors follow the registration order, starting at zero. When instructions
use different numbers of operands, pad each shorter list with zeros up to the
largest `opcode_budget()` before the next selector. `dense` adds its result to
the output register, so running `opcodes * 2` gives `[6, 10, 14]`.

If the program ends partway through an instruction's operands, `interpret()`
returns the state from the completed instructions. Running
`opcodes + opcodes[:-1]` leaves `[3, 5, 7]` in the first output register because
only the first instruction runs.

### Register a custom instruction

Define a Python instruction by subclassing `instruction.instruction` and
passing its operand count to the base constructor. Implement `execute()` to
read the current state and operands, then register an instance with
`add_instruction()`. Here, the single operand is the scale factor, and the
program reuses `inputs` from the first example.

```python
class scale_input(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=1)

    def execute(self, state, operands):
        values = state._ir[0].get_data()
        state._or[0].set_data(values * operands[0])


custom_context = interpreter.context(gpr_count=1, or_count=1)
custom_context.add_instruction(scale_input())
state = custom_context.interpret([0.0, 3.0], input=inputs)
print(state._or[0].get_data())  # tensor([3., 6., 9.])
```

In C++, derive from `mz::ftci::instruction::instruction`, pass the operand count
to the base constructor, and override `execute()`. Register the instruction as
a `std::shared_ptr` with `mz::ftci::interpreter::context::add_instruction()`.
Use `#include <ftci/ftci.hpp>` with the repository's `include/` directory on
the compiler's include path. [Public C++ header](include/ftci/ftci.hpp)

## Built in instructions

| Name | Behavior |
| --- | --- |
| `dense` | Applies an affine map to each sample, followed by a configurable activation (`tanh` by default). The operands select each register and the parameter row. |
| `range_dense` | Selects consecutive registers by start and count. |
| `step_dense` | Selects the parameter row by the number of instructions already executed. |
| `window_dense` | Applies an affine map to each trailing window of input samples, followed by an activation. |
| `step_window_dense` | Applies the same windowed transform and selects parameters by execution count. |
| `split_window_dense` | Selects the parameter row by execution count and applies separate activations to working and output values. |
| `causal_conv1d` | Applies a causal 1D convolution with configurable dilation. |
| `window_rnn` | Starts the RNN from a zero hidden state for each history window and uses the last output of that window. |

These instructions add their results to output registers. Writes to working
registers replace their contents.

## Run the examples

Both languages include one example per built-in instruction and matching
programs for the use cases above. An in-source build places the C++ executables
in `ftci/bin/`. [Python instructions](examples/python/instructions) ·
[C++ instructions](examples/cpp/instructions)

The program evolution example ranks candidate programs against a shared target
and changes one operation in each variant. Both versions accept an optional
seed and default to `7`. Run them from the repository root.
[Python](examples/python/use_cases/program_evolution.py) ·
[C++](examples/cpp/use_cases/program_evolution.cpp)

```sh
PYTHONPATH=. python examples/python/use_cases/program_evolution.py 7
./ftci/bin/program_evolution 7
```

With seed `7`, the lowest error drops from `3` to `0` over four generations.
The exact match doubles the input and adds one.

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
