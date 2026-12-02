# FTCI

FloaT Code Interpreter (FTCI) is a C++20 library with Python bindings for running
linear genetic programs encoded as sequences of floats. It uses PyTorch tensors
for inputs, working registers, outputs, and parameters. Built-in instructions
include linear transformations, causal 1D convolutions, and recurrent operations.

## Build from source on Linux

You need Git with SSH access to GitHub for the submodules, CMake 3.29 or newer,
Make, and a C++20 toolchain with `std::format` support. Use a Python environment
with development headers and libraries. Install PyTorch in that environment
using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).
If you use a CUDA-enabled PyTorch build, make its compatible CUDA toolkit
available to CMake.

Clone the repository and initialize its submodules.

```sh
git clone --recurse-submodules git@github.com:mzjaworski/ftci.git
cd ftci
```

For an existing checkout, run `git submodule update --init --recursive` from the
repository root.

Activate your Python environment and run these commands from the repository root.

```sh
cmake . -DBUILD_PYBIND11=ON
make -j 6
```

The build produces `libftci.so` and the `py_ftci` Python extension in the
repository root. Start a Python shell there to run the example below. Add the
repository root to `PYTHONPATH` when running scripts from other directories.
To build without the Python extension, configure with `-DBUILD_PYBIND11=OFF`.

## Run a program in Python

Create an interpreter context, register an instruction, and pass the program
and its tensors to `interpret()`. This example uses `LINEARACCOUT` to apply
`2x + 1` to three input values.

```python
import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
linear = instruction.LINEARACCOUT(
    max_in_reg_1=1,   # max input registers to read
    max_in_reg_2=0,   # max general purpose registers to read
    max_out_reg_1=1,  # max output registers to write
    max_out_reg_2=0,  # max general purpose registers to write
    activation_function="none",
)
context.add_instruction(linear)

opcodes = [
    0.0,                 # select the first registered instruction
    1.0, 0.0, 1.0, 0.0,  # register counts in the same order as the limits above
    0.0, 0.0, 0.0,       # data store, output, and input register indices
]
inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([[2.0, 1.0]])

state = context.interpret(opcodes, input=inputs, data=parameters)
print(state._or[0].get_data())  # tensor([3., 5., 7.])
```

Each row of `inputs` is an input register. Here, `inputs[0]` holds three samples.
Each row of `parameters` is a data store register. For this instruction,
`parameters[0]` holds the weight followed by the bias. The result is a PyTorch
tensor in output register `0`, read from the returned state with `get_data()`.

Each instruction in a program has a selector followed by its operands. When
combining instructions, pad shorter operand lists with zeros up to the largest
`opcode_budget()` in the context. `LINEARACCOUT` adds to the selected output
register, so running `opcodes * 2` as the program gives `tensor([6., 10., 14.])`.

### Register a custom instruction

In Python, subclass `instruction.instruction`, give it an operand count, and
implement `execute()`. Register the instance with `add_instruction()` just as
you would `LINEARACCOUT`. This example reuses `inputs` from above and
takes the scale factor directly from the program.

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
to the base constructor, and override `execute()`. Register a `std::shared_ptr`
to your instruction with `mz::ftci::interpreter::context::add_instruction()`.
Add the repository's `include/` directory to your include path and use
`#include <ftci/ftci.hpp>`.

## Examples

The examples in `examples/python/` and `examples/cpp/` use the same small tensors.

- `chain_linear` passes an intermediate result between two linear instructions.
- `custom_op` runs a custom instruction followed by a linear instruction.
- `fit_linear` prints the loss as it fits a weight and bias with backpropagation.
- `rank_programs` tries different offsets and ranks them by prediction error.

After building the Python extension, run a script from the repository root.

```sh
PYTHONPATH=. python examples/python/chain_linear.py
```

The C++ examples build by default. After building from the repository root, run
an executable from `ftci/bin/`.

```sh
./ftci/bin/chain_linear
```

## Licenses

The original project code is licensed under the GNU General Public License v3.0.
See [LICENSE.txt](LICENSE.txt) for the full text.

Third-party licenses are available in the corresponding submodules.

| Submodule | License |
| --- | --- |
| `libs/pytorch_bindings` | BSD 3-Clause |
| `libs/cmake_utilities` | MIT |
| `libs/pybind11` | BSD 3-Clause |
