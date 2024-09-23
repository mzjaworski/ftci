#ifndef ARITHMETIC_HPP
#define ARITHMETIC_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::arithmetic {

    struct ADD: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct SUB: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct MUL: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
