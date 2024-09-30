#ifndef SLT_HPP
#define SLT_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SLT: public instruction { // Some Less Than
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
