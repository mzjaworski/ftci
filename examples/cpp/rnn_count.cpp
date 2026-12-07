//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// count how many ones have appeared so far in [0, 1, 0, 1, 0].
// the three zeros should give counts of 0, 1, and 2, depending on what came before.
// compare seeing only the current sample with seeing up to five samples.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::window_rnn>(
        1, 0, 1, 0,  // input reads, working reads, output writes, and working writes
        5, 1, 5,     // five samples of history, one layer, five windows per batch
        "relu"
    ));

    const auto inputs = torch::tensor({{0.0f, 1.0f, 0.0f, 1.0f, 0.0f}});
    // add the current sample to the previous count using weights of 1.
    // the last two values are biases, both set to 0.
    const auto parameters = torch::tensor({{1.0f, 1.0f, 0.0f, 0.0f}});

    torch::NoGradGuard no_grad;
    for (float history : {1.0f, 5.0f}) {
        const std::vector<float> opcodes = {
            0.0f,        // run instruction 0, the recurrent step
            1.0f, 0.0f,  // read one input register and zero working registers
            1.0f, 0.0f,  // write one output register and zero working registers
            history,     // how many samples to consider, including the current one
            1.0f,        // use one recurrent layer
            0.0f,        // use row 0 for the weights and biases
            0.0f,        // write the counts to output register 0
            0.0f,        // read the sequence from input register 0
        };
        const auto state = context.interpret(opcodes, inputs, parameters);
        std::cout << "history window " << history << '\n';
        std::cout << state->_or[0].get_data() << '\n';
    }
}
