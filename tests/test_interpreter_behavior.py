#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

import unittest

import torch

from py_ftci import instruction, interpreter


class interpreter_behavior(unittest.TestCase):
    def setUp(self):
        self.inputs = torch.tensor([[1.0, 2.0, 4.0]])
        # each row holds two weights followed by two biases, one per destination.
        self.parameters = torch.tensor([
            [2.0, 2.0, 1.0, 1.0],    # both destinations receive 2x + 1
            [-1.0, -1.0, 3.0, 3.0],  # both destinations receive -x + 3
        ])

        self.context = interpreter.context(gpr_count=1, or_count=1)
        self.context.add_instruction(instruction.dense(
            max_in_reg_1=1,
            max_in_reg_2=0,
            max_out_reg_1=1,
            max_out_reg_2=1,
            activation_function="none",
        ))

        # both steps read the same input and write to the same two registers.
        self.opcodes = [
            0.0,            # select dense
            1.0, 0.0,       # read one input register
            1.0, 1.0,       # write one output and one working register
            0.0,            # use parameter row 0
            0.0, 0.0, 0.0,  # working destination, output destination, input source

            0.0,
            1.0, 0.0,
            1.0, 1.0,
            1.0,            # use parameter row 1
            0.0, 0.0, 0.0,
        ]

    def test_output_writes_accumulate(self):
        state = self.context.interpret(self.opcodes, input=self.inputs, data=self.parameters)
        # [3, 5, 9] from the first step plus [2, 1, -1] from the second.
        torch.testing.assert_close(state._or[0].get_data(), torch.tensor([5.0, 6.0, 8.0]))

    def test_working_register_writes_replace(self):
        state = self.context.interpret(self.opcodes, input=self.inputs, data=self.parameters)
        # the working register holds the result of the second step.
        torch.testing.assert_close(state._gpr[0].get_data(), torch.tensor([2.0, 1.0, -1.0]))

    def test_missing_operand_preserves_completed_writes(self):
        # remove the input register index from the second instruction.
        state = self.context.interpret(self.opcodes[:-1], input=self.inputs, data=self.parameters)
        first_result = torch.tensor([3.0, 5.0, 9.0])
        torch.testing.assert_close(state._or[0].get_data(), first_result)
        torch.testing.assert_close(state._gpr[0].get_data(), first_result)
        self.assertEqual(state.stats[interpreter.type.instructions_executed], 1)
