//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// sum each sample and the two before it, using zeros before the signal starts.
// changing the last input sample changes only the last sum.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // store three kernel weights from oldest to newest, then a zero bias.
    // weights of one give the running sum.
    const auto parameters = torch::tensor({{1.0f, 1.0f, 1.0f, 0.0f}});

    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::causal_conv1d>(
        1,      // max input registers to read
        0,      // max working registers to read
        1,      // max output registers to write
        0,      // max working registers to write
        3,      // max number of kernel taps
        1,      // max spacing between kernel taps
        "none"  // use the convolution result directly
    ));

    // kernel width and dilation set how many samples to use and their spacing.
    const std::vector<float> opcodes = {
        0.0f,
        1.0f, 0.0f,  // read the input
        1.0f, 0.0f,  // write to an output register
        3.0f, 1.0f,  // take three adjacent samples
        0.0f,        // use parameter row 0
        0.0f,        // output register 0
        0.0f,        // input register 0
    };

    for (float last_sample : {5.0f, 50.0f}) {
        const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f, last_sample}});
        const auto state = context.interpret(opcodes, inputs, parameters);
        std::cout << "last sample " << last_sample << '\n';
        std::cout << state->_or[0].get_data() << '\n';
    }
}
