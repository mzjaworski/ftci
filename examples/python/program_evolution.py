#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# find two operations that turn [1, 2, 3] into [3, 5, 7]. run four
# candidate programs, keep the closest match, and try small changes to it.

import argparse

import torch

from py_ftci import instruction, interpreter


def sample_programs(programs, count, generator):
    order = torch.randperm(len(programs), generator=generator)[:count].tolist()
    return [programs[index] for index in order]


parser = argparse.ArgumentParser(description="Evolve a pool of programs.")
parser.add_argument(
    "seed", nargs="?", type=int, default=7, help="random seed (default: 7)"
)
seed = parser.parse_args().seed
if not 0 <= seed <= 4_294_967_295:
    parser.error("seed must be between 0 and 4294967295")

# spawn interpreter with one _gpr and one _or register
context = interpreter.context(gpr_count=1, or_count=1)

# register range_dense instruction
context.add_instruction(instruction.range_dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=1,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=1,             # max working registers to write (_gpr)
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([[1.0, 2.0, 3.0]])
target = torch.tensor([3.0, 5.0, 7.0])

# each candidate chooses two rows from the same table.
operation_names = ["double", "add 1", "subtract 1", "negate"]
parameters = torch.tensor([
                  # [weight, bias]
    [2.0, 0.0],   # double
    [1.0, 1.0],   # add 1
    [1.0, -1.0],  # subtract 1
    [-1.0, 0.0],  # negate
])

population_size = 4
generation_count = 4
operation_count = len(operation_names)
generator = torch.Generator(device="cpu").manual_seed(seed)

# sample the first four programs from every possible pair of operations.
# run with the same seed to make the same choices each time.
programs = [
    [first, second]
    for first in range(operation_count)
    for second in range(operation_count)
]
population = sample_programs(programs, population_size, generator)

for generation in range(1, generation_count + 1):
    ranked = []
    for candidate in population:
        first, second = candidate

        # specify program code for this candidate
        opcodes = [
            0.0,           # select range_dense
            1.0, 0.0,      # read 1 register starting at _ir[0]
            0.0, 0.0,      # read 0 from _gpr, so the start index is unused
            0.0, 0.0,      # write to 0 in _or, so the start index is unused
            1.0, 0.0,      # write to 1 register starting at _gpr[0]
            float(first),  # use _dst[first]
                           # interpreted as range_dense[_ir[0], _, _, _gpr[0], _dst[first]]

            0.0,            # select range_dense
            0.0, 0.0,       # read 0 from _ir, so the start index is unused
            1.0, 0.0,       # read 1 register starting at _gpr[0]
            1.0, 0.0,       # write to 1 register starting at _or[0]
            0.0, 0.0,       # write to 0 in _gpr, so the start index is unused
            float(second),  # use _dst[second]
                            # interpreted as range_dense[_, _gpr[0], _or[0], _, _dst[second]]
        ]

        # run program and fetch machine state after execution
        state = context.interpret(opcodes, input=inputs, data=parameters)
        prediction = state._or[0].get_data()

        # the score is the average distance from the three targets.
        # zero means the program matches every target.
        error = (prediction - target).abs().mean().item()
        ranked.append((error, candidate))

    ranked.sort()
    print(f"generation {generation}")
    for error, (first, second) in ranked:
        description = f"{operation_names[first]}, then {operation_names[second]}"
        print(f"  {description} (mean absolute error {error:g})")

    if generation == generation_count:
        break

    # keep the best program so the next round starts with a known result.
    # fill the other three spots with programs that change one operation.
    _, parent = ranked[0]
    mutations = []
    for position, current_operation in enumerate(parent):
        for operation in range(operation_count):
            if operation == current_operation:
                continue

            child = parent.copy()
            child[position] = operation
            mutations.append(child)

    population = [parent, *sample_programs(mutations, population_size - 1, generator)]
