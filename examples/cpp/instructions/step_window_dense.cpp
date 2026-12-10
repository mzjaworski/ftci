//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// take two samples at a time. for the window [1, 2], the first step adds
// them to get 3. the second computes 2 - 1 to get 1. adding the two
// results gives 4, twice the current sample.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with zero _gpr registers and one _or register
    mz::ftci::interpreter::context context(0, 1);

    // register step_window_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::step_window_dense>(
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

    // the number of completed instructions selects the parameter row.
    const auto parameters = torch::tensor({
                              // {previous sample weight, current sample weight, bias}
        {1.0f, 1.0f, 0.0f},   // _dst[0] adds the samples
        {-1.0f, 1.0f, 0.0f},  // _dst[1] gives current minus previous
    });

    // specify the step to run twice
    const std::vector<float> step = {
        0.0f,        // select step_window_dense
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        2.0f,        // use the current and previous samples
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as step_window_dense[window(2), _or[0], _ir[0]]
    };

    std::vector<float> opcodes = step;
    opcodes.insert(opcodes.end(), step.begin(), step.end());

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
