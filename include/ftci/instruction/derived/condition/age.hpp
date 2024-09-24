#ifndef AGE_HPP
#define AGE_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct AGE: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };
}

#endif
