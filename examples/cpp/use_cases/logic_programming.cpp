//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// use a table of parent facts to find ava's grandchildren.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

class grandparent_rule : public mz::ftci::instruction::instruction {
    public:
        grandparent_rule() : instruction(1) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            const auto parent = state->_ir[operands[0]].get_data();

            // multiplying the table by itself counts paths with two parent links.
            // a positive count means the person at that row is a grandparent
            // of the person at that column.
            state->_or[0].set_data(torch::matmul(parent, parent) > 0);
        }
};

int main() {
    const std::array people = {"Ava", "Ben", "Cara", "Dan"};

    // rows and columns both follow the order in people. a 1 means the person
    // at that row is a parent of the person at that column.
    const auto parent = torch::tensor({
        {0.0f, 1.0f, 0.0f, 0.0f},  // ava is ben's parent
        {0.0f, 0.0f, 1.0f, 1.0f},  // ben is a parent of cara and dan
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    });

    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<grandparent_rule>());

    const std::vector<float> opcodes = {
        0.0f,  // select the grandparent rule
        0.0f,  // input register holding the parent facts
    };

    // add a leading dimension so ftci puts the whole table into register 0.
    const auto state = context.interpret(opcodes, parent.unsqueeze(0));
    const auto grandparent = state->_or[0].get_data();

    // ava is person 0. print the names for the entries equal to 1 in her row.
    constexpr int query = 0;
    std::cout << "grandchildren of " << people[query] << '\n';
    for (std::size_t child = 0; child < people.size(); ++child) {
        if (grandparent[query][child].item<bool>()) {
            std::cout << people[child] << '\n';
        }
    }
}
