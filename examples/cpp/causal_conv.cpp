//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// sum each sample and the two before it, using zeros before the signal starts.
// the third sum is 1 + 2 + 3 = 6.
// change the last sample from 5 to 50. only the last sum depends on it.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::causal_conv1d>(
        1, 0, 1, 0,  // input reads, working reads, output writes, and working writes
        3, 1,        // maximum kernel size and dilation
        "none"
    ));

    const std::vector<float> opcodes = {
        0.0f,        // run instruction 0, the convolution
        1.0f, 0.0f,  // read one input register and zero working registers
        1.0f, 0.0f,  // write one output register and zero working registers
        3.0f, 1.0f,  // take three samples, one position apart
        0.0f,        // use row 0 for the weights and bias
        0.0f,        // write the sums to output register 0
        0.0f,        // read the signal from input register 0
    };
    // use three weights of 1 and a bias of 0 to get a running sum.
    const auto parameters = torch::tensor({{1.0f, 1.0f, 1.0f, 0.0f}});

    for (float last_sample : {5.0f, 50.0f}) {
        const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f, last_sample}});
        const auto state = context.interpret(opcodes, inputs, parameters);
        std::cout << "last sample " << last_sample << '\n';
        std::cout << state->_or[0].get_data() << '\n';
    }
}
