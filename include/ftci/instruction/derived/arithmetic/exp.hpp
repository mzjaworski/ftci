#ifndef EXP_HPP
#define EXP_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct EXP: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
