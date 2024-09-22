#ifndef LOGIC_HPP
#define LOGIC_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::logic {

    class LXOR: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    class BXOR: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
