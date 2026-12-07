//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// multiply [2, 3, 5, 7] by [1, 0, 1, 0] to get [2, 0, 5, 0].
// a gate value of 1 keeps the sample. a gate value of 0 sets it to zero.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <span>
#include <vector>

class gate_signal : public mz::ftci::instruction::instruction {
    public:
        gate_signal() : instruction(2) {}  // two input register numbers

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            const auto signal = state->_ir[operands[0]].get_data();
            const auto gate = state->_ir[operands[1]].get_data();
            state->_or[0].set_data(signal * gate);
        }
};

int main() {
    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<gate_signal>());
    const std::vector<float> opcodes = {
        0.0f,  // run instruction 0, the gate
        0.0f,  // read the signal from input register 0
        1.0f,  // read the gate values from input register 1
    };
    const auto inputs = torch::tensor({
        {2.0f, 3.0f, 5.0f, 7.0f},
        {1.0f, 0.0f, 1.0f, 0.0f},
    });

    const auto state = context.interpret(opcodes, inputs);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
