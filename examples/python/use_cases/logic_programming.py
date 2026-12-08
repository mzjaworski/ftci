#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# use a table of parent facts to find ava's grandchildren.

import torch

from py_ftci import instruction, interpreter


class grandparent_rule(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=1)

    def execute(self, state, operands):
        parent = state._ir[operands[0]].get_data()

        # multiplying the table by itself counts paths with two parent links.
        # a positive count means the person at that row is a grandparent
        # of the person at that column.
        state._or[0].set_data((parent @ parent) > 0)


people = ["Ava", "Ben", "Cara", "Dan"]

# rows and columns both follow the order in people. a 1 means the person
# at that row is a parent of the person at that column.
parent = torch.tensor([
    [0.0, 1.0, 0.0, 0.0],  # ava is ben's parent
    [0.0, 0.0, 1.0, 1.0],  # ben is a parent of cara and dan
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
])

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(grandparent_rule())

opcodes = [
    0.0,  # select the grandparent rule
    0.0,  # input register holding the parent facts
]

# add a leading dimension so ftci puts the whole table into register 0.
state = context.interpret(opcodes, input=parent.unsqueeze(0))
grandparent = state._or[0].get_data()

# ava is person 0. print the names for the entries equal to 1 in her row.
query = 0
print(f"grandchildren of {people[query]}")
for person, is_grandchild in zip(people, grandparent[query]):
    if is_grandchild.item():
        print(person)
