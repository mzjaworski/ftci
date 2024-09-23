#ifndef LOGIC_HPP
#define LOGIC_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::logic {

    struct LXOR: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct BXOR: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
