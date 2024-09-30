#ifndef LXOR_HPP
#define LXOR_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LXOR: public instruction { // logical xor
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
