#ifndef EXP2_HPP
#define EXP2_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct EXP2: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
