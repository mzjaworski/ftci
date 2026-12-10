//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// find dan's cousins from a table of parents and children. the program
// finds siblings first, then the siblings of each person's parents,
// then the children of those siblings.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

// each rule takes two register numbers. the first is for reading and the
// second is for writing. opcode_budget tells the interpreter to pass both.
class sibling_rule : public mz::ftci::instruction::instruction {
    public:
        sibling_rule() : instruction(2) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            const auto parent = state->_ir[operands[0]].get_data();

            // two children share a parent if both of their columns have a 1 in the
            // same row. the matrix product counts those matches. clear the diagonal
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

            // a row in the parent table lists a parent's children. transposing it
            // gives each child's parents, so we can look up their siblings.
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

            // multiply by the parent table to find the children of those siblings.
            state->_or[operands[1]].set_data(torch::matmul(parents_siblings, parent) > 0);
        }
};

int main() {
    // spawn interpreter with two _gpr registers and one _or register
    mz::ftci::interpreter::context context(2, 1);

    // register the three rules in program order
    context.add_instruction(std::make_shared<sibling_rule>());
    context.add_instruction(std::make_shared<parent_sibling_rule>());
    context.add_instruction(std::make_shared<cousin_rule>());

    // define the people and parent relationships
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

    // specify program code
    // the last two rules always read the parent table from _ir[0].
    const std::vector<float> opcodes = {
        0.0f,  // select sibling_rule
        0.0f,  // read the parent table from _ir[0]
        0.0f,  // save the sibling table to _gpr[0]
               // interpreted as sibling_rule[_ir[0], _gpr[0]]

        1.0f,  // select parent_sibling_rule
        0.0f,  // read the sibling table from _gpr[0]
        1.0f,  // save the parents' siblings to _gpr[1]
               // interpreted as parent_sibling_rule[_gpr[0], _gpr[1]]

        2.0f,  // select cousin_rule
        1.0f,  // read the parents' siblings from _gpr[1]
        0.0f,  // write the cousin table to _or[0]
               // interpreted as cousin_rule[_gpr[1], _or[0]]
    };

    // run program and fetch machine state after execution
    // add a register dimension so the whole table goes into input register 0.
    const auto state = context.interpret(opcodes, parent.unsqueeze(0));
    const auto cousins = state->_or[0].get_data();

    // read dan's row of the final table. its two 1s mark eli and flo,
    // the children of his parent's sibling.
    constexpr int dan = 3;
    std::cout << "cousins of " << people[dan] << '\n';
    for (std::size_t person = 0; person < people.size(); ++person) {
        if (cousins[dan][person].item<bool>()) {
            std::cout << people[person] << '\n';
        }
    }
}
