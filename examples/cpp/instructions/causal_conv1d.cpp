//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add each sample to the two before it. at the start, missing samples
// count as zeros, so the first sum is 0 + 0 + 1. compare two runs that
// change only the last sample. the earlier sums stay the same.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with one _gpr and one _or register
    mz::ftci::interpreter::context context(1, 1);

    // register causal_conv1d instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::causal_conv1d>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        3,      // max kernel_width
        1,      // max dilation
        "none"  // no activation function
    ));

    // define the filter weights and bias
    const auto parameters = torch::tensor({{
        1.0f,  // weight for the sample two positions back
        1.0f,  // weight for the previous sample
        1.0f,  // weight for the current sample
        0.0f   // bias added to each sum
    }});

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select causal_conv1d
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        3.0f, 1.0f,  // combine the current sample with the two preceding samples
        0.0f,        // use _dst[0]
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as causal_conv1d[kernel_width(3), dilation(1), _dst[0], _or[0], _ir[0]]
    };

    for (float last_sample : {5.0f, 50.0f}) {
        // define the input with this final sample
        const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f, last_sample}});

        // run program and fetch machine state after execution
        const auto state = context.interpret(opcodes, inputs, parameters);

        std::cout << "last sample " << last_sample << '\n';
        std::cout << state->_or[0].get_data() << '\n';
    }
}
