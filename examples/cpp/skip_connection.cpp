//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add a layer's input to its result. for input -2, the layer gives 0
// after relu. adding the original input gives -2.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with zero _gpr registers and one _or register
    mz::ftci::interpreter::context context(0, 1);

    // register one dense instruction per path to give each its own activation
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        "relu"  // relu activation function
    ));
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{-2.0f, 0.0f, 2.0f}});

    const auto parameters = torch::tensor({
                        // {weight, bias}
        {2.0f, -1.0f},  // _dst[0] computes 2x - 1 before relu
        {1.0f, 0.0f},   // _dst[1] copies x for the skip path
    });

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select dense with relu
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        0.0f,        // use _dst[0]
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as dense[_dst[0], _or[0], _ir[0]]

        1.0f,        // select dense for the skip path
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        1.0f,        // use _dst[1]
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as dense[_dst[1], _or[0], _ir[0]]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);

    // the two paths add up to relu(2x - 1) + x for each input sample.
    std::cout << "output\n" << state->_or[0].get_data() << '\n';  // [-2, 0, 5]
}
