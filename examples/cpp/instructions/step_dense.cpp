//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// run the same dense step twice to compute 2x + 1 and 3x + 2.
// for input 1, the steps give 3 and 5, and the output holds their sum, 8.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with zero _gpr registers and one _or register
    mz::ftci::interpreter::context context(0, 1);

    // register step_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::step_dense>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read and write (_gpr)
        1,      // max output registers to write (_or)
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});

    // the number of completed instructions selects the parameter row.
    const auto parameters = torch::tensor({
                       // {weight, bias}
        {2.0f, 1.0f},  // _dst[0] gives [3, 5, 7]
        {3.0f, 2.0f},  // _dst[1] gives [5, 8, 11]
    });

    // specify the step to run twice
    const std::vector<float> step = {
        0.0f,              // select step_dense
        1.0f, 0.0f, 1.0f,  // use 1 _ir register, 0 _gpr registers, and 1 _or register
        0.0f,              // add to _or[0]
        0.0f,              // read _ir[0]
                           // interpreted as step_dense[_or[0], _ir[0]]
    };

    std::vector<float> opcodes = step;
    opcodes.insert(opcodes.end(), step.begin(), step.end());

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
