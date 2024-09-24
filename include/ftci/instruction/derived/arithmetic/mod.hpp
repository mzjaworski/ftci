#ifndef MOD_HPP
#define MOD_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct MOD: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
