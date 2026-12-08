//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// apply two affine maps to each sample.
// a working register passes the first result to the second instruction.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});

    // each row holds a weight followed by a bias.
    // row 0 doubles each value and adds one. row 1 triples it and adds one.
    const auto parameters = torch::tensor({
        {2.0f, 1.0f},
        {3.0f, 1.0f},
    });

    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read
        1,      // max working registers to read
        1,      // max output registers to write
        1,      // max working registers to write
        "none"  // use the affine result directly
    ));

    // each instruction starts with its number. read counts list input then working
    // registers, and write counts list output then working registers. after the
    // parameter row, both register lists put working registers first.
    const std::vector<float> opcodes = {
        // first transform
        0.0f,
        1.0f, 0.0f,  // read from the input
        0.0f, 1.0f,  // write to a working register
        0.0f,        // use parameter row 0
        0.0f, 0.0f,
        0.0f, 0.0f,

        // second transform
        0.0f,
        0.0f, 1.0f,  // read from the working register
        1.0f, 0.0f,  // write to an output register
        1.0f,        // use parameter row 1
        0.0f, 0.0f,
        0.0f, 0.0f,
    };

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
