#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# subtract the previous sample from the current one to measure its change.
# keep signed changes in the output and use relu to keep only increases
# in the working register.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[1.0, 3.0, 2.0, 4.0]])

# both destinations use the same weights and bias.
parameters = torch.tensor([[
    -1.0, 1.0,  # weights for the output register
    -1.0, 1.0,  # weights for the working register
    0.0, 0.0,   # bias for each register
]])

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.split_window_dense(
    max_in_reg_1=1,                  # max input registers to read
    max_in_reg_2=0,                  # max working registers to read
    max_out_reg_1=1,                 # max output registers to write
    max_out_reg_2=1,                 # max working registers to write
    max_window=2,                    # max samples per window
    dropout=0.0,                     # probability of dropping a sample before windowing
    gpr_activation_function="relu",  # keep positive changes in the working register
    or_activation_function="none",   # keep signed changes in the output register
))

# the working destination comes before the output destination in the operands.
opcodes = [
    0.0,
    1.0, 0.0,  # read the input
    1.0, 1.0,  # write to both register groups
    2.0,       # use the current and previous samples
    0.0,       # send increases to working register 0
    0.0,       # send signed changes to output register 0
    0.0,       # input register 0
]

state = context.interpret(opcodes, input=inputs, data=parameters)
print("working register", state._gpr[0].get_data())
print("output", state._or[0].get_data())
