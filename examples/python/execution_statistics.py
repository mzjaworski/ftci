#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same dense instruction twice and inspect the counters for the run.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([[2.0, 1.0]])  # weight and bias for 2x + 1

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read
    max_in_reg_2=0,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=0,             # max working registers to write
    activation_function="none",  # use the affine result directly
))

# each row selects the dense instruction, gives the read and write counts,
# then selects the parameter row, output register, and input register.
opcodes = [
    0.0,  1.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0,
    0.0,  1.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0,
]

state = context.interpret(opcodes, input=inputs, data=parameters)

# each step reads one input register, writes one output register, and uses
# two parameter values. the counters add these accesses across both steps.
stats = state.stats
counter = interpreter.type
print(f"instructions executed {stats[counter.instructions_executed]:g}")
print(f"input register reads {stats[counter.input_register_access]:g}")
print(f"output register writes {stats[counter.output_register_access]:g}")
print(f"parameter values read {stats[counter.external_memory_access]:g}")
