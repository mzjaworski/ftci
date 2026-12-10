//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add [1, 2, 3] and [4, 5, 6] element by element to get [5, 7, 9].
// each input row becomes a register. the program reads rows 1 and 2.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with zero _gpr registers and one _or register
    mz::ftci::interpreter::context context(0, 1);

    // register range_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_dense>(
        2,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({
        {10.0f, 20.0f, 30.0f},
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f},
    });

    const auto parameters = torch::tensor({{
        1.0f,  // weight for _ir[1]
        1.0f,  // weight for _ir[2]
        0.0f   // bias for _or[0]
    }});

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select range_dense
        2.0f, 1.0f,  // read 2 registers starting at _ir[1]
        0.0f, 0.0f,  // read 0 from _gpr, so the start index is unused
        1.0f, 0.0f,  // write to 1 register starting at _or[0]
        0.0f, 0.0f,  // write to 0 in _gpr, so the start index is unused
        0.0f,        // use _dst[0]
                     // interpreted as range_dense[_ir[1], _ir[2], _, _or[0], _, _dst[0]]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
