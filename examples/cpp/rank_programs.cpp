//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// which number can we add to [1, 2, 3] to get [3, 4, 5]?
// try 0, 3, and 2 and compare each result with that target.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <span>
#include <utility>
#include <vector>

class add_offset : public mz::ftci::instruction::instruction {
    public:
        add_offset() : instruction(1) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                    const std::span<const float>& operands) override {
            const auto values = state->_ir[0].get_data();
            state->_or[0].set_data(values + operands[0]);
        }
};

int main() {
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<add_offset>());
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto target = torch::tensor({3.0f, 4.0f, 5.0f});

    std::vector<std::pair<float, float>> scores;
    for (float offset : {0.0f, 3.0f, 2.0f}) {
        // 0 calls add_offset. the second number is how much to add.
        const std::vector<float> opcodes = {0.0f, offset};
        // passing the inputs starts each candidate with a fresh set of registers.
        const auto state = context.interpret(opcodes, inputs);
        const auto prediction = state->_or[0].get_data();
        // average how far each result is from its target. zero means an exact match.
        const float error = (prediction - target).abs().mean().item<float>();
        scores.emplace_back(error, offset);
    }

    // each pair starts with its error, so sorting puts the closest answer first.
    std::sort(scores.begin(), scores.end());
    for (const auto& [error, offset] : scores) {
        std::cout << "add " << offset << ", mean absolute error " << error << '\n';
    }
}
