#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# find a program that doubles each input and adds one.
# start with four candidates and use the best one to build each new generation.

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

inputs = torch.tensor([[1.0, 2.0, 3.0]])
target = torch.tensor([3.0, 5.0, 7.0])

# a program selects two rows from this table. each row holds a weight and bias.
operation_names = ["double", "add 1", "subtract 1", "negate"]
parameters = torch.tensor([
    [2.0, 0.0],   # double
    [1.0, 1.0],   # add 1
    [1.0, -1.0],  # subtract 1
    [-1.0, 0.0],  # negate
])

# one working register carries the first operation's result to the second.
context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.range_linear(
    max_in_reg_1=1,
    max_in_reg_2=1,
    max_out_reg_1=1,
    max_out_reg_2=1,
    activation_function="none",
))

population_size = 4
generation_count = 4
operation_count = len(operation_names)
generator = torch.Generator(device="cpu").manual_seed(seed)

# choose four different programs from all pairs of operations.
# the seed controls both this draw and the choice of variants later on.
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

        # each instruction starts with its number and ends with a parameter row.
        # in between, each pair gives a register count and a starting index.
        # the read line lists input registers first, then working registers.
        # the write line lists output registers first, then working registers.
        opcodes = [
            # first operation
            0.0,
            1.0, 0.0,  0.0, 0.0,  # read the input
            0.0, 0.0,  1.0, 0.0,  # save the result in the working register
            float(first),

            # second operation
            0.0,
            0.0, 0.0,  1.0, 0.0,  # read the working register
            1.0, 0.0,  0.0, 0.0,  # write the result to the output register
            float(second),
        ]

        # score the program by averaging its absolute errors on the three inputs.
        state = context.interpret(opcodes, input=inputs, data=parameters)
        prediction = state._or[0].get_data()
        error = (prediction - target).abs().mean().item()
        ranked.append((error, candidate))

    # show the closest matches first.
    ranked.sort()
    print(f"generation {generation}")
    for error, (first, second) in ranked:
        description = f"{operation_names[first]}, then {operation_names[second]}"
        print(f"  {description} (mean absolute error {error:g})")

    if generation == generation_count:
        break

    # carry the best program forward. fill the other slots by sampling
    # variants that replace one of its two operations.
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
