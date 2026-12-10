#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same dense step twice and see what the interpreter counts.
# the returned state contains counters as well as output tensors.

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

# each step uses one weight and one bias. the same two values are read
# twice, so the parameter counter reports 4.
stats = state.stats
counter = interpreter.type
print(f"instructions executed {stats[counter.instructions_executed]:g}")
print(f"input register reads {stats[counter.input_register_access]:g}")
print(f"output register writes {stats[counter.output_register_access]:g}")
print(f"parameter values read {stats[counter.external_memory_access]:g}")
