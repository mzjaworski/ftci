//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add the values in two consecutive input registers, starting at register 1.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({
        {10.0f, 20.0f, 30.0f},
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f},
    });

    // the row holds a weight of one for each selected input, then a zero bias.
    const auto parameters = torch::tensor({{1.0f, 1.0f, 0.0f}});

    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_dense>(
        2,      // max input registers to read
        0,      // max working registers to read
        1,      // max output registers to write
        0,      // max working registers to write
        "none"  // use the affine result directly
    ));

    // each instruction starts with its number and ends with a parameter row.
    // in between, each pair gives a register count and a starting index.
    // the read line lists input registers first, then working registers.
    // the write line lists output registers first, then working registers.
    const std::vector<float> opcodes = {
        0.0f,
        2.0f, 1.0f,  0.0f, 0.0f,  // read input registers 1 and 2
        1.0f, 0.0f,  0.0f, 0.0f,  // write to output register 0
        0.0f,                     // use parameter row 0
    };

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
