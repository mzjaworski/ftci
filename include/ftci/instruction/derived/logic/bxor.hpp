#ifndef BXOR_HPP
#define BXOR_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct BXOR: public instruction { // binary xor
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
