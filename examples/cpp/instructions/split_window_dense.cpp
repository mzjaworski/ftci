//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// measure how much each sample changed from the one before it. when the
// input falls from 3 to 2, the output gets -1. the working register gets
// 0 because relu turns negative changes into zeros.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with one _gpr and one _or register
    mz::ftci::interpreter::context context(1, 1);

    // register split_window_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::split_window_dense>(
        1,       // max input registers to read (_ir)
        0,       // max working registers to read (_gpr)
        1,       // max output registers to write (_or)
        1,       // max working registers to write (_gpr)
        2,       // max samples per window
        0.0,     // dropout probability
        "relu",  // relu activation function for _gpr
        "none"   // no activation function for _or
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{1.0f, 3.0f, 2.0f, 4.0f}});

    const auto parameters = torch::tensor({{
        -1.0f,  // previous sample's weight for _or[0]
        1.0f,   // current sample's weight for _or[0]
        -1.0f,  // previous sample's weight for _gpr[0]
        1.0f,   // current sample's weight for _gpr[0]
        0.0f,   // bias for _or[0]
        0.0f,   // bias for _gpr[0]
    }});

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select split_window_dense
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 1.0f,  // write to 1 register in _or and 1 in _gpr
        2.0f,        // use the current and previous samples
        0.0f,        // write the change after relu to _gpr[0]
        0.0f,        // add the signed change to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as split_window_dense[window(2), _gpr[0], _or[0], _ir[0]]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
