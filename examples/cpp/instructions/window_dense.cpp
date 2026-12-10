//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// multiply each sample by 2 and add the previous sample. at the second
// position, the window is [1, 2], so the result is 1 + 2 * 2 = 5.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with zero _gpr registers and one _or register
    mz::ftci::interpreter::context context(0, 1);

    // register window_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::window_dense>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        2,      // max samples per window
        0.0,    // dropout probability
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f}});

    const auto parameters = torch::tensor({{
        1.0f,  // weight for the previous sample
        2.0f,  // weight for the current sample
        0.0f   // bias
    }});

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select window_dense
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        2.0f,        // use the current and previous samples
        0.0f,        // use _dst[0]
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as window_dense[window(2), _dst[0], _or[0], _ir[0]]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
