#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# find dan's cousins from a table of parents and children. the program
# finds siblings first, then the siblings of each person's parents,
# then the children of those siblings.

import torch

from py_ftci import instruction, interpreter


# each rule takes two register numbers. the first is for reading and the
# second is for writing. opcode_budget tells the interpreter to pass both.
class sibling_rule(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=2)

    def execute(self, state, operands):
        parent = state._ir[operands[0]].get_data()

        # two children share a parent if both of their columns have a 1 in the
        # same row. the matrix product counts those matches. clear the diagonal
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

        # a row in the parent table lists a parent's children. transposing it
        # gives each child's parents, so we can look up their siblings.
        state._gpr[operands[1]].set_data((parent.t() @ siblings) > 0)


class cousin_rule(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=2)

    def execute(self, state, operands):
        parent = state._ir[0].get_data()
        parents_siblings = state._gpr[operands[0]].get_data()

        # multiply by the parent table to find the children of those siblings.
        state._or[operands[1]].set_data((parents_siblings @ parent) > 0)


# spawn interpreter with two _gpr registers and one _or register
context = interpreter.context(gpr_count=2, or_count=1)

# register the three rules in program order
context.add_instruction(sibling_rule())
context.add_instruction(parent_sibling_rule())
context.add_instruction(cousin_rule())

# define the people and parent relationships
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

# specify program code
# the last two rules always read the parent table from _ir[0].
opcodes = [
    0.0,  # select sibling_rule
    0.0,  # read the parent table from _ir[0]
    0.0,  # save the sibling table to _gpr[0]
          # interpreted as sibling_rule[_ir[0], _gpr[0]]

    1.0,  # select parent_sibling_rule
    0.0,  # read the sibling table from _gpr[0]
    1.0,  # save the parents' siblings to _gpr[1]
          # interpreted as parent_sibling_rule[_gpr[0], _gpr[1]]

    2.0,  # select cousin_rule
    1.0,  # read the parents' siblings from _gpr[1]
    0.0,  # write the cousin table to _or[0]
          # interpreted as cousin_rule[_gpr[1], _or[0]]
]

# run program and fetch machine state after execution
# add a register dimension so the whole table goes into input register 0.
state = context.interpret(opcodes, input=parent.unsqueeze(0))
cousins = state._or[0].get_data()

# read dan's row of the final table. its two 1s mark eli and flo,
# the children of his parent's sibling.
dan = 3
print(f"cousins of {people[dan]}")
for person, is_cousin in zip(people, cousins[dan]):
    if is_cousin.item():
        print(person)
