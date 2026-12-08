//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add the original input to the output of a relu layer.
// both paths read the same input and add their results to one output register.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{-2.0f, 0.0f, 2.0f}});

    // each row holds a weight followed by a bias.
    const auto parameters = torch::tensor({
        {2.0f, -1.0f},  // layer computes 2x - 1 before relu
        {1.0f, 0.0f},   // skip path returns x unchanged
    });

    // register one instruction for the relu layer and one for the skip path.
    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read
        0,      // max working registers to read
        1,      // max output registers to write
        0,      // max working registers to write
        "relu"  // keep only positive layer outputs
    ));
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1, 0, 1, 0,
        "none"  // preserve the original input
    ));

    // each row starts with the instruction index. the next two numbers count
    // reads from input and working registers. the following two count writes
    // to output and working registers.
    // the last three numbers select the parameter row, output register, and
    // input register. both steps read input register 0 and add to output register 0.
    const std::vector<float> opcodes = {
        0.0f,  1.0f, 0.0f, 1.0f, 0.0f,  0.0f, 0.0f, 0.0f,  // relu layer uses parameter row 0
        1.0f,  1.0f, 0.0f, 1.0f, 0.0f,  1.0f, 0.0f, 0.0f,  // skip path uses parameter row 1
    };

    const auto state = context.interpret(opcodes, inputs, parameters);

    // the two paths add up to relu(2x - 1) + x for each input sample.
    std::cout << "output\n" << state->_or[0].get_data() << '\n';  // [-2, 0, 5]
}
