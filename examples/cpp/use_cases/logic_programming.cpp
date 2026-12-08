//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// find dan's cousins from a table of parent facts.
// the rules pass intermediate results through two working registers.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

class sibling_rule : public mz::ftci::instruction::instruction {
    public:
        sibling_rule() : instruction(2) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            const auto parent = state->_ir[operands[0]].get_data();

            // two people are siblings if they share a parent. clear the diagonal
            // so no one counts as their own sibling.
            auto shared_parents = torch::matmul(parent.t(), parent);
            shared_parents.fill_diagonal_(0);
            state->_gpr[operands[1]].set_data(shared_parents > 0);
        }
};

class parent_sibling_rule : public mz::ftci::instruction::instruction {
    public:
        parent_sibling_rule() : instruction(2) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            const auto parent = state->_ir[0].get_data();
            const auto siblings = state->_gpr[operands[0]].get_data();

            // transpose the table to go from child to parent, then follow
            // the sibling links found by the first rule.
            state->_gpr[operands[1]].set_data(torch::matmul(parent.t(), siblings) > 0);
        }
};

class cousin_rule : public mz::ftci::instruction::instruction {
    public:
        cousin_rule() : instruction(2) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            const auto parent = state->_ir[0].get_data();
            const auto parents_siblings = state->_gpr[operands[0]].get_data();

            // the children of a person's parents' siblings are their cousins.
            state->_or[operands[1]].set_data(torch::matmul(parents_siblings, parent) > 0);
        }
};

int main() {
    const std::array people = {"Ava", "Ben", "Cara", "Dan", "Eli", "Flo"};

    // the people list gives the order of both rows and columns.
    // a 1 at row a and column b means a is b's parent.
    const auto parent = torch::tensor({
        {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f},  // ava is the parent of ben and cara
        {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},  // ben is dan's parent
        {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f},  // cara is the parent of eli and flo
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    });

    mz::ftci::interpreter::context context(2, 1);
    context.add_instruction(std::make_shared<sibling_rule>());
    context.add_instruction(std::make_shared<parent_sibling_rule>());
    context.add_instruction(std::make_shared<cousin_rule>());

    // each row gives the rule number, the register it reads, and where it writes.
    // the last two rules also read the parent facts from input register 0.
    const std::vector<float> opcodes = {
        0.0f, 0.0f, 0.0f,  // input 0 to working 0, find siblings
        1.0f, 0.0f, 1.0f,  // working 0 to working 1, find parents' siblings
        2.0f, 1.0f, 0.0f,  // working 1 to output 0, find cousins
    };

    // add a leading dimension so ftci puts the whole table into register 0.
    const auto state = context.interpret(opcodes, parent.unsqueeze(0));
    const auto cousins = state->_or[0].get_data();

    // a 1 in dan's row marks one of his cousins.
    constexpr int dan = 3;
    std::cout << "cousins of " << people[dan] << '\n';
    for (std::size_t person = 0; person < people.size(); ++person) {
        if (cousins[dan][person].item<bool>()) {
            std::cout << people[person] << '\n';
        }
    }
}
