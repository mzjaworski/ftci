#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# find dan's cousins from a table of parent facts.
# the rules pass intermediate results through two working registers.

import torch

from py_ftci import instruction, interpreter


class sibling_rule(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=2)

    def execute(self, state, operands):
        parent = state._ir[operands[0]].get_data()

        # two people are siblings if they share a parent. clear the diagonal
        # so no one counts as their own sibling.
        shared_parents = parent.t() @ parent
        shared_parents.fill_diagonal_(0)
        state._gpr[operands[1]].set_data(shared_parents > 0)


class parent_sibling_rule(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=2)

    def execute(self, state, operands):
        parent = state._ir[0].get_data()
        siblings = state._gpr[operands[0]].get_data()

        # transpose the table to go from child to parent, then follow
        # the sibling links found by the first rule.
        state._gpr[operands[1]].set_data((parent.t() @ siblings) > 0)


class cousin_rule(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=2)

    def execute(self, state, operands):
        parent = state._ir[0].get_data()
        parents_siblings = state._gpr[operands[0]].get_data()

        # the children of a person's parents' siblings are their cousins.
        state._or[operands[1]].set_data((parents_siblings @ parent) > 0)


people = ["Ava", "Ben", "Cara", "Dan", "Eli", "Flo"]

# the people list gives the order of both rows and columns.
# a 1 at row a and column b means a is b's parent.
parent = torch.tensor([
    [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # ava is the parent of ben and cara
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # ben is dan's parent
    [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],  # cara is the parent of eli and flo
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
])

context = interpreter.context(gpr_count=2, or_count=1)
context.add_instruction(sibling_rule())
context.add_instruction(parent_sibling_rule())
context.add_instruction(cousin_rule())

# each row gives the rule number, the register it reads, and where it writes.
# the last two rules also read the parent facts from input register 0.
opcodes = [
    0.0, 0.0, 0.0,  # input 0 to working 0, find siblings
    1.0, 0.0, 1.0,  # working 0 to working 1, find parents' siblings
    2.0, 1.0, 0.0,  # working 1 to output 0, find cousins
]

# add a leading dimension so ftci puts the whole table into register 0.
state = context.interpret(opcodes, input=parent.unsqueeze(0))
cousins = state._or[0].get_data()

# a 1 in dan's row marks one of his cousins.
dan = 3
print(f"cousins of {people[dan]}")
for person, is_cousin in zip(people, cousins[dan]):
    if is_cousin.item():
        print(person)
