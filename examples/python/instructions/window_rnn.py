#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# count the ones in a window ending at each sample. at the last position,
# a window of one sample sees only 0. a window of five sees both ones.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with one _gpr and one _or register
context = interpreter.context(gpr_count=1, or_count=1)

# register window_rnn instruction
context.add_instruction(instruction.window_rnn(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    max_history=5,               # max samples per window
    max_layers=1,                # max recurrent layers
    max_batch_size=5,            # max windows processed together
    dropout=0.0,                 # dropout probability between recurrent layers
    activation_function="relu",  # relu activation function
))

# define program inputs and parameters
inputs = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]])

parameters = torch.tensor([[
    1.0,  # input weight for the current bit
    1.0,  # recurrent weight for the previous count
    0.0,  # input bias
    0.0,  # recurrent bias
]])

with torch.no_grad():
    for history in (1.0, 5.0):
        
        # specify program code for this window length
        opcodes = [
            0.0,           # select window_rnn
            1.0, 0.0,      # read 1 register from _ir and 0 from _gpr
            1.0, 0.0,      # write to 1 register in _or and 0 in _gpr
            history, 1.0,  # run a single recurrent layer over each window
            0.0,           # use _dst[0]
            0.0,           # add to _or[0]
            0.0,           # read _ir[0]
                           # interpreted as window_rnn[window(history), layers(1), _dst[0], _or[0], _ir[0]]
        ]

        # run program and fetch machine state after execution
        state = context.interpret(opcodes, input=inputs, data=parameters)
        
        print(f"history window {history:g}")
        print(state._or[0].get_data())
